#!/usr/bin/env python3
"""Non-invasive profiling, SM80 patch loader, and Perlmutter Host-RAM guard for MAGI-2-preview.

Drop-in replacement for ``inference/pipeline/entry.py``: accepts the exact same
CLI arguments without modifying any file inside ``MAGI-2-preview/``.

Features:
1. SM80 (Ampere A100) patch hook: imports ``apply_sm80_patches`` from
   ``MAGI2_SM80_PATCH`` (default ``$PSCRATCH/f1/scripts/sm80_patch.py``)
   and invokes it BEFORE instantiating ``Magi2Pipeline`` (disable with
   ``MAGI2_DISABLE_SM80_PATCH=1``).
2. Perlmutter 256 GB Host-RAM guard (``MAGI2_LOW_HOST_RAM=1``, enabled by default):
   Perlmutter ``hbm80g`` nodes have 251 GiB (257,100 MB) host RAM, whereas stock
   MAGI-2 assumes 1+ TB DGX host RAM and peaks at ~376 GB during 4-rank parallel
   loading and ~298 GB steady-state (4x47 GB preview + 4x13.5 GB refiner + 56 GB
   Qwen3.5-27B on Node 0). With this guard enabled:
   - Staggers ``load_magi2_model`` across ``LOCAL_RANK`` 0..3 (~94 GB peak/node).
   - For single-sample runs: keeps preview on GPU (0 GB CPU backup), defers
     ``load_magi2_refiner`` until Stage 3, offloads preview to CPU ONLY on rank 0
     during ``text_enc=roundtrip`` (~103 GB peak CPU on Node 0), releases Qwen3.5-27B
     after text encoding, releases preview GPU weights before loading refiner
     staggered onto GPU -> Peak Host RAM on Node 0 <= ~115 GB (100% OOM-proof).
3. 4-Stage Wall-Clock Timing + NVTX Ranges + Peak GPU Memory + Host RSS:
   - Startup: ``T_model_load`` (preview_load_s, refiner_load_s, evaluator_init_s)
   - Stage 1: ``T_text_enc`` (around get_text_embedding / get_null_feature / ref image)
   - Stage 2: ``T_base_dit`` (total + per-step forward/scheduler breakdown + GPU mem)
   - Stage 3: ``T_refiner`` (total + per-step cond/uncond breakdown + GPU mem)
   - Stage 4: ``T_vae_mux`` (turbo_vae video decode + audio decode + save + ffmpeg mux)
   - Flushes ``profile_rank0.json`` incrementally after every stage and every 10th step.
4. Optional Nsight Systems (``nsys``) ``cudaProfilerApi`` capture hook:
   - ``MAGI2_NSYS_CAPTURE=1``, ``MAGI2_NSYS_STAGE`` (``base_dit``|``refiner``|``both``),
     ``MAGI2_NSYS_STEPS`` (default ``3,4`` for base_dit), ``MAGI2_NSYS_REFINER_STEPS``
     (default ``2,3``), ``MAGI2_NSYS_RANKS`` (default ``0``).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

DEFAULT_SCRIPTS_DIR = os.path.join(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")), "scripts")
DEFAULT_REPO_DIR = os.path.join(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")), "MAGI-2-preview")


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", str(_rank())))


def _local_world_size() -> int:
    return int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count() or 1)))


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _gpu_mem_gb() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_gb": 0.0, "reserved_gb": 0.0, "peak_alloc_gb": 0.0, "peak_reserved_gb": 0.0}
    g = 1024 ** 3
    return {
        "alloc_gb": round(torch.cuda.memory_allocated() / g, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / g, 3),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / g, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / g, 3),
    }


def _host_mem_gb() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["proc_rss_gb"] = round(int(line.split()[1]) / (1024 ** 2), 3)
                elif line.startswith("VmHWM:"):
                    out["proc_hwm_gb"] = round(int(line.split()[1]) / (1024 ** 2), 3)
    except OSError:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    out["node_avail_gb"] = round(int(line.split()[1]) / (1024 ** 2), 3)
                elif line.startswith("MemTotal:"):
                    out["node_total_gb"] = round(int(line.split()[1]) / (1024 ** 2), 3)
    except OSError:
        pass
    return out


def _nvtx_push(msg: str) -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.nvtx.range_push(msg)
        except Exception:
            pass


def _nvtx_pop() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.nvtx.range_pop()
        except Exception:
            pass


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_set(raw: str, default: set[int]) -> set[int]:
    if not raw.strip():
        return default
    return {int(tok.strip()) for tok in raw.split(",") if tok.strip()}


def _parse_step_window(raw: str, default: tuple[int, int]) -> tuple[int, int]:
    if not raw.strip():
        return default
    parts = [int(p.strip()) for p in raw.split(",") if p.strip()]
    return (parts[0], parts[0]) if len(parts) == 1 else (parts[0], parts[1])


class _DeferredRefinerSentinel:
    """Truthy placeholder so Magi2InferenceEngine enables refiner until lazy load in Stage 3."""

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self


class _NsysCaptureController:
    def __init__(self) -> None:
        self.enabled = _env_bool("MAGI2_NSYS_CAPTURE", False)
        self.stage = os.environ.get("MAGI2_NSYS_STAGE", "base_dit").strip().lower()
        self.base_window = _parse_step_window(
            os.environ.get("MAGI2_NSYS_BASE_STEPS", os.environ.get("MAGI2_NSYS_STEPS", "3,4")),
            (3, 4),
        )
        self.refiner_window = _parse_step_window(
            os.environ.get("MAGI2_NSYS_REFINER_STEPS", "2,3"),
            (2, 3),
        )
        self.ranks = _parse_int_set(os.environ.get("MAGI2_NSYS_RANKS", "0"), {0})
        self._active = False

    def _window_for(self, stage: str) -> Optional[tuple[int, int]]:
        if not self.enabled or _rank() not in self.ranks:
            return None
        if self.stage not in (stage, "both"):
            return None
        return self.base_window if stage == "base_dit" else self.refiner_window

    def maybe_start(self, stage: str, step_idx: int) -> None:
        win = self._window_for(stage)
        if win is None or self._active:
            return
        if step_idx == win[0]:
            _sync()
            try:
                torch.cuda.cudart().cudaProfilerStart()
                self._active = True
                print(
                    f"[profile][rank {_rank()}] cudaProfilerStart({stage} steps {step_idx}..{win[1]})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[profile][rank {_rank()}] cudaProfilerStart failed: {exc}", flush=True)

    def maybe_stop(self, stage: str, step_idx: int) -> None:
        win = self._window_for(stage)
        if win is None or not self._active:
            return
        if step_idx >= win[1]:
            _sync()
            try:
                torch.cuda.cudart().cudaProfilerStop()
                self._active = False
                print(
                    f"[profile][rank {_rank()}] cudaProfilerStop({stage} step {step_idx})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[profile][rank {_rank()}] cudaProfilerStop failed: {exc}", flush=True)


class _ProfileRecorder:
    def __init__(self) -> None:
        self.t_proc_start = time.perf_counter()
        self.nsys = _NsysCaptureController()
        self.low_host_ram = _env_bool("MAGI2_LOW_HOST_RAM", True)
        self.num_samples_planned: Optional[int] = None
        self.pipeline_config: Any = None
        self.output_path: Optional[Path] = None
        self.sm80_patch_info: dict[str, Any] = {"loaded": False, "path": None, "hook": None}
        self.data: dict[str, Any] = {
            "meta": {},
            "startup": {},
            "samples": [],
        }
        self._cur_sample: Optional[dict[str, Any]] = None
        self._base_step_idx = 0
        self._base_fwd_t0 = 0.0
        self._base_fwd_s = 0.0
        self._refiner_call_idx = 0
        self._refiner_calls_per_step = 2
        self._refiner_cur_step: dict[str, Any] = {}
        self._text_enc_accum_s = 0.0
        self._global_peak_alloc_gb = 0.0
        self._global_peak_reserved_gb = 0.0

    def is_single_sample_low_ram(self) -> bool:
        return self.low_host_ram and (self.num_samples_planned in (None, 1))

    def init_meta(self, args: Any, config: Any) -> None:
        self.pipeline_config = config
        gpu_name = (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else "cpu"
        )
        out_dir = Path(getattr(args, "output", "output"))
        env_out = os.environ.get("MAGI2_PROFILE_OUT", "").strip()
        if env_out:
            self.output_path = Path(env_out)
        else:
            self.output_path = out_dir / f"profile_rank{_rank()}.json"

        self.data["meta"] = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "hostname": socket.gethostname(),
            "rank": _rank(),
            "local_rank": _local_rank(),
            "world_size": _world_size(),
            "local_world_size": _local_world_size(),
            "gpu_name": gpu_name,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": list(torch.cuda.nccl.version()) if torch.cuda.is_available() else [],
            "resolution": getattr(args, "resolution", None),
            "seconds": getattr(args, "seconds", None),
            "seed": getattr(args, "seed", None),
            "output_width": getattr(args, "output_width", None),
            "output_height": getattr(args, "output_height", None),
            "cp_size": getattr(config.engine_config, "cp_size", None),
            "ep_size": getattr(config.engine_config, "ep_size", None),
            "offload_modes": {
                "text_enc": os.environ.get("MAGI2_TEXT_ENC_OFFLOAD_MODE", "cpu(default)"),
                "preview": os.environ.get("MAGI2_PREVIEW_OFFLOAD_MODE", "roundtrip(default)"),
                "refiner": os.environ.get("MAGI2_REFINER_OFFLOAD_MODE", "roundtrip(default)"),
                "vae": os.environ.get("MAGI2_VAE_OFFLOAD_MODE", "gpu(default)"),
            },
            "low_host_ram_guard": self.low_host_ram,
            "sm80_patch": self.sm80_patch_info,
            "nsys_capture": {
                "enabled": self.nsys.enabled,
                "stage": self.nsys.stage,
                "base_window": list(self.nsys.base_window),
                "refiner_window": list(self.nsys.refiner_window),
                "ranks": sorted(self.nsys.ranks),
            },
        }
        self.flush()

    def update_global_peak(self, mem: dict[str, float]) -> None:
        self._global_peak_alloc_gb = max(self._global_peak_alloc_gb, mem.get("peak_alloc_gb", 0.0))
        self._global_peak_reserved_gb = max(self._global_peak_reserved_gb, mem.get("peak_reserved_gb", 0.0))

    def start_sample(self, idx: int, prompt: str, image_path: Optional[str], save_prefix: str) -> dict[str, Any]:
        sample = {
            "sample_index": idx,
            "save_path_prefix": save_prefix,
            "prompt_chars": len(prompt),
            "mode": "i2v" if image_path else "t2v",
            "T_text_enc_s": 0.0,
            "text_enc_breakdown_s": {},
            "T_base_dit_s": 0.0,
            "base_dit": {"steps": []},
            "T_refiner_s": 0.0,
            "refiner": {"steps": []},
            "T_vae_mux_s": 0.0,
            "vae_mux_breakdown_s": {},
            "T_e2e_sample_s": 0.0,
            "gpu_memory_peaks_gb": {},
            "host_memory_gb": {},
        }
        self._cur_sample = sample
        self.data["samples"].append(sample)
        self._text_enc_accum_s = 0.0
        self._base_step_idx = 0
        self._refiner_call_idx = 0
        self.flush()
        return sample

    def flush(self) -> None:
        write_all = _env_bool("MAGI2_PROFILE_ALL_RANKS", False)
        if not write_all and _rank() != 0:
            return
        if self.output_path is None:
            return
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.output_path.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
                f.write("\n")
            os.replace(tmp, self.output_path)
        except Exception as exc:
            print(f"[profile][rank {_rank()}] flush failed: {exc}", flush=True)

    def print_summary(self) -> None:
        if _rank() != 0:
            return
        st = self.data["startup"]
        print("\n" + "=" * 78, flush=True)
        print("[MAGI-2 PROFILE SUMMARY] (rank 0)", flush=True)
        print("=" * 78, flush=True)
        print(
            f"  Model load (total): {st.get('T_model_load_s', 0.0):.2f}s "
            f"(preview={st.get('preview_load_s', 0.0):.2f}s, "
            f"refiner={st.get('refiner_load_s', 0.0):.2f}s, "
            f"eval_init={st.get('evaluator_init_s', 0.0):.2f}s)",
            flush=True,
        )
        for s in self.data["samples"]:
            b = s["base_dit"]
            r = s["refiner"]
            v = s["vae_mux_breakdown_s"]
            gp = s["gpu_memory_peaks_gb"]
            print(f"  Sample #{s['sample_index']} ({s['mode']}, prompt={s['prompt_chars']} chars):", flush=True)
            print(
                f"    Stage 1  T_text_enc : {s['T_text_enc_s']:8.2f}s  | "
                f"GPU peak={gp.get('text_enc', {}).get('peak_alloc_gb', 0):.2f} GB",
                flush=True,
            )
            print(
                f"    Stage 2  T_base_dit : {s['T_base_dit_s']:8.2f}s  | "
                f"steps={b.get('num_steps', 0)}, step1={b.get('step1_s', 0):.2f}s, "
                f"steady_mean={b.get('steady_mean_step_s', 0):.3f}s, median={b.get('median_step_s', 0):.3f}s | "
                f"GPU peak={gp.get('base_dit', {}).get('peak_alloc_gb', 0):.2f} GB",
                flush=True,
            )
            print(
                f"    Stage 3  T_refiner  : {s['T_refiner_s']:8.2f}s  | "
                f"steps={r.get('num_steps', 0)}, mean={r.get('mean_step_s', 0):.2f}s | "
                f"GPU peak={gp.get('refiner', {}).get('peak_alloc_gb', 0):.2f} GB",
                flush=True,
            )
            print(
                f"    Stage 4  T_vae_mux  : {s['T_vae_mux_s']:8.2f}s  | "
                f"video_vae={v.get('vae_video_decode_s', 0):.2f}s, audio_vae={v.get('audio_decode_s', 0):.2f}s, "
                f"save={v.get('video_save_s', 0):.2f}s, mux={v.get('audio_mux_s', 0):.2f}s | "
                f"GPU peak={gp.get('vae_decode', {}).get('peak_alloc_gb', 0):.2f} GB",
                flush=True,
            )
            print(
                f"    TOTAL    T_e2e      : {s['T_e2e_sample_s']:8.2f}s  | "
                f"Global GPU peak alloc={self._global_peak_alloc_gb:.2f} GB, "
                f"reserved={self._global_peak_reserved_gb:.2f} GB",
                flush=True,
            )
        print(f"  Profile JSON: {self.output_path}", flush=True)
        print("=" * 78 + "\n", flush=True)


REC = _ProfileRecorder()


def _load_sm80_patch() -> None:
    if _env_bool("MAGI2_DISABLE_SM80_PATCH", False):
        return
    patch_path = Path(
        os.environ.get("MAGI2_SM80_PATCH", os.path.join(DEFAULT_SCRIPTS_DIR, "sm80_patch.py"))
    )
    if not patch_path.is_file():
        return
    parent_dir = str(patch_path.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    spec = importlib.util.spec_from_file_location("sm80_patch", str(patch_path))
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sm80_patch"] = mod
    spec.loader.exec_module(mod)
    hook_name = None
    for candidate in ("apply_sm80_patches", "apply", "apply_patches", "patch", "install"):
        fn = getattr(mod, candidate, None)
        if callable(fn):
            fn()
            hook_name = candidate
            break
    REC.sm80_patch_info = {"loaded": True, "path": str(patch_path), "hook": hook_name or "import"}
    if _rank() == 0:
        print(f"[profile] Loaded SM80 patch: {patch_path} (via {hook_name or 'import'})", flush=True)


def _load_stage14_patch() -> None:
    if _env_bool("F1_DISABLE_STAGE14_PATCH", False):
        return
    patch_path = Path(
        os.environ.get("F1_STAGE14_PATCH", os.path.join(DEFAULT_SCRIPTS_DIR, "stage14_fast_patch.py"))
    )
    if not patch_path.is_file():
        return
    parent_dir = str(patch_path.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    spec = importlib.util.spec_from_file_location("stage14_fast_patch", str(patch_path))
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stage14_fast_patch"] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, "apply_stage14_fast_patches", None)
    if callable(fn):
        info = fn()
        REC.data["meta"]["stage14_patch"] = info


def _free_module_storage(module: torch.nn.Module) -> None:
    """Release GPU parameter/buffer storage without copying weights to CPU."""
    with torch.no_grad():
        for attr in list(vars(module).keys()):
            if "backup" in attr.lower():
                try:
                    delattr(module, attr)
                except Exception:
                    pass
        for p in module.parameters():
            try:
                t = p.to_local() if hasattr(p, "to_local") else p
                t.untyped_storage().resize_(0)
            except Exception:
                try:
                    p.data = torch.empty(0, dtype=p.dtype, device=p.device)
                except Exception:
                    pass
        for buf in module.buffers():
            try:
                t = buf.to_local() if hasattr(buf, "to_local") else buf
                t.untyped_storage().resize_(0)
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _detect_num_samples_from_args(args: Any) -> int:
    try:
        if getattr(args, "samples", None):
            with open(args.samples, "r", encoding="utf-8") as f:
                return len(json.load(f))
        if getattr(args, "prompt_file", None):
            return len(args.prompt_file)
        if getattr(args, "prompt", None):
            return len(args.prompt)
    except Exception:
        pass
    return 1


def _install_hooks() -> None:
    import inference.common.offload_utils as ou_mod
    import inference.infra.checkpoint.load_checkpoint as lc_mod
    import inference.pipeline.entry as entry_mod
    import inference.pipeline.inference_engine as ie_mod
    import inference.pipeline.pipeline as pipe_mod
    import inference.pipeline.sampler as samp_mod

    orig_parse_args = entry_mod.parse_args
    orig_init_dist = entry_mod._init_distributed
    _captured_args: dict[str, Any] = {}

    def wrapped_parse_args():
        a = orig_parse_args()
        _captured_args["args"] = a
        REC.num_samples_planned = _detect_num_samples_from_args(a)
        return a

    def wrapped_init_dist(config):
        orig_init_dist(config)
        REC.init_meta(_captured_args.get("args"), config)

    entry_mod.parse_args = wrapped_parse_args
    entry_mod._init_distributed = wrapped_init_dist

    # --- Stage 0: Model loading (with staggered local-rank Host-RAM guard) ---
    orig_load_preview = lc_mod.load_magi2_model
    orig_load_refiner = lc_mod.load_magi2_refiner

    def _run_staggered(fn, config, label: str):
        if REC.low_host_ram and _local_world_size() > 1:
            model = None
            lr = _local_rank()
            lws = _local_world_size()
            if _rank() == 0:
                print(
                    f"[profile] Low-Host-RAM guard: staggering {label} across {lws} local ranks/node",
                    flush=True,
                )
            for turn in range(lws):
                if lr == turn:
                    model = fn(config)
                if dist.is_initialized():
                    dist.barrier()
            assert model is not None
            return model
        return fn(config)

    def wrapped_load_preview(config):
        _sync()
        _nvtx_push("stage0/load_preview")
        t0 = time.perf_counter()
        model = _run_staggered(orig_load_preview, config, "load_magi2_model")
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        REC.data["startup"]["preview_load_s"] = round(dt, 3)
        REC.data["startup"]["after_preview_load_host_mem"] = _host_mem_gb()
        REC.data["startup"]["after_preview_load_gpu_mem"] = _gpu_mem_gb()
        if _rank() == 0:
            hm = REC.data["startup"]["after_preview_load_host_mem"]
            print(
                f"[profile] Preview loaded in {dt:.2f}s | host_avail={hm.get('node_avail_gb', 0):.1f} GB",
                flush=True,
            )
        REC.flush()
        return model

    def wrapped_load_refiner(config):
        if REC.is_single_sample_low_ram():
            if _rank() == 0:
                print(
                    "[profile] Low-Host-RAM guard: deferring magi2_refiner checkpoint load until Stage 3",
                    flush=True,
                )
            REC.data["startup"]["refiner_deferred"] = True
            return _DeferredRefinerSentinel()
        _sync()
        _nvtx_push("stage0/load_refiner")
        t0 = time.perf_counter()
        model = _run_staggered(orig_load_refiner, config, "load_magi2_refiner")
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        REC.data["startup"]["refiner_load_s"] = round(dt, 3)
        REC.data["startup"]["after_refiner_load_host_mem"] = _host_mem_gb()
        REC.flush()
        return model

    lc_mod.load_magi2_model = wrapped_load_preview
    lc_mod.load_magi2_refiner = wrapped_load_refiner

    orig_offload_setup = ou_mod.OffloadUtils.setup
    orig_offload_fn = ou_mod.OffloadUtils.offload
    _preview_model_id: dict[str, int] = {}

    def wrapped_offload_setup(model, mode, device):
        if isinstance(model, _DeferredRefinerSentinel):
            return
        if REC.is_single_sample_low_ram() and id(model) == _preview_model_id.get("id"):
            model.to(device)
            return
        orig_offload_setup(model, mode, device)

    def wrapped_offload_fn(model):
        if isinstance(model, _DeferredRefinerSentinel):
            return
        if REC.is_single_sample_low_ram() and id(model) == _preview_model_id.get("id"):
            from inference.infra.distributed import psm
            if not psm.is_group_first_rank("cp"):
                return
        orig_offload_fn(model)

    ou_mod.OffloadUtils.setup = staticmethod(wrapped_offload_setup)
    ou_mod.OffloadUtils.offload = staticmethod(wrapped_offload_fn)

    orig_eval_init = pipe_mod.Magi2Evaluator.__init__
    orig_pipe_load = pipe_mod.Magi2Pipeline._load_models

    def wrapped_eval_init(self, model, *args, **kwargs):
        _preview_model_id["id"] = id(model)
        _sync()
        _nvtx_push("stage0/evaluator_init")
        t0 = time.perf_counter()
        orig_eval_init(self, model, *args, **kwargs)
        if REC.is_single_sample_low_ram():
            self.inference_engine._preview_mode = ou_mod.OffloadMode.GPU
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        REC.data["startup"]["evaluator_init_s"] = round(dt, 3)
        REC.data["startup"]["after_init_host_mem"] = _host_mem_gb()
        REC.data["startup"]["after_init_gpu_mem"] = _gpu_mem_gb()
        if _rank() == 0:
            hm = REC.data["startup"]["after_init_host_mem"]
            gm = REC.data["startup"]["after_init_gpu_mem"]
            print(
                f"[profile] Evaluator init in {dt:.2f}s | host_avail={hm.get('node_avail_gb', 0):.1f} GB | "
                f"GPU alloc={gm.get('alloc_gb', 0):.2f} GB",
                flush=True,
            )
        REC.flush()

    def wrapped_pipe_load(self):
        t0 = time.perf_counter()
        orig_pipe_load(self)
        _sync()
        REC.data["startup"]["T_model_load_s"] = round(time.perf_counter() - t0, 3)
        REC.flush()

    pipe_mod.Magi2Evaluator.__init__ = wrapped_eval_init
    pipe_mod.Magi2Pipeline._load_models = wrapped_pipe_load

    # --- Sample lifecycle (Magi2Evaluator.run + resize/save/mux) ---
    orig_eval_run = pipe_mod.Magi2Evaluator.run
    orig_resize = pipe_mod.Magi2Evaluator._resize_video
    orig_save_video = pipe_mod.Magi2Evaluator._save_video
    orig_mux_audio = pipe_mod.Magi2Evaluator._mux_audio
    _sample_counter = {"n": 0}

    def wrapped_eval_run(self, prompt, image_path=None, save_path_prefix="output", **kwargs):
        idx = _sample_counter["n"]
        _sample_counter["n"] += 1
        sample = REC.start_sample(idx, prompt, image_path, save_path_prefix)
        _sync()
        _nvtx_push(f"sample_{idx:03d}")
        t0 = time.perf_counter()
        try:
            return orig_eval_run(
                self,
                prompt=prompt,
                image_path=image_path,
                save_path_prefix=save_path_prefix,
                **kwargs,
            )
        finally:
            _sync()
            dt = time.perf_counter() - t0
            _nvtx_pop()
            sample["T_e2e_sample_s"] = round(dt, 3)
            v = sample["vae_mux_breakdown_s"]
            sample["T_vae_mux_s"] = round(
                v.get("post_process_s", 0.0)
                + v.get("video_resize_s", 0.0)
                + v.get("video_save_s", 0.0)
                + v.get("audio_mux_s", 0.0),
                3,
            )
            sample["gpu_memory_peaks_gb"]["global_max"] = {
                "peak_alloc_gb": REC._global_peak_alloc_gb,
                "peak_reserved_gb": REC._global_peak_reserved_gb,
            }
            sample["host_memory_gb"]["after_sample"] = _host_mem_gb()
            REC.flush()

    @staticmethod
    def wrapped_resize(video_np, width, height, mode="bilinear"):
        _nvtx_push("stage4/video_resize")
        t0 = time.perf_counter()
        res = orig_resize(video_np, width, height, mode=mode)
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            REC._cur_sample["vae_mux_breakdown_s"]["video_resize_s"] = round(dt, 3)
        return res

    @staticmethod
    def wrapped_save_video(video_np, save_path_prefix, seconds, output_fps=None):
        _nvtx_push("stage4/video_save")
        t0 = time.perf_counter()
        orig_save_video(video_np, save_path_prefix, seconds, output_fps=output_fps)
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            REC._cur_sample["vae_mux_breakdown_s"]["video_save_s"] = round(dt, 3)

    @staticmethod
    def wrapped_mux_audio(save_path_prefix, audio_np, sample_rate):
        _nvtx_push("stage4/audio_mux")
        t0 = time.perf_counter()
        orig_mux_audio(save_path_prefix, audio_np, sample_rate)
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            REC._cur_sample["vae_mux_breakdown_s"]["audio_mux_s"] = round(dt, 3)

    pipe_mod.Magi2Evaluator.run = wrapped_eval_run
    pipe_mod.Magi2Evaluator._resize_video = wrapped_resize
    pipe_mod.Magi2Evaluator._save_video = wrapped_save_video
    pipe_mod.Magi2Evaluator._mux_audio = wrapped_mux_audio

    # --- Stage 1: Text & optional ref-image encoding ---
    orig_get_txt = ie_mod.Magi2InferenceEngine.get_text_embedding
    orig_get_null = ie_mod.Magi2InferenceEngine.get_null_feature
    orig_get_spec = ie_mod.Magi2InferenceEngine.get_special_token
    orig_enc_imgs = ie_mod.Magi2InferenceEngine._encode_images
    _in_null = {"active": False}

    def _record_text_part(name: str, dt: float) -> None:
        if REC._cur_sample is None:
            return
        REC._cur_sample["text_enc_breakdown_s"][name] = round(
            REC._cur_sample["text_enc_breakdown_s"].get(name, 0.0) + dt, 3
        )
        REC._text_enc_accum_s += dt
        REC._cur_sample["T_text_enc_s"] = round(REC._text_enc_accum_s, 3)
        mem = _gpu_mem_gb()
        REC.update_global_peak(mem)
        REC._cur_sample["gpu_memory_peaks_gb"]["text_enc"] = mem
        REC._cur_sample["host_memory_gb"]["after_text_enc"] = _host_mem_gb()
        REC.flush()

    def wrapped_enc_imgs(self, image, height, width):
        if image is None:
            return orig_enc_imgs(self, image, height, width)
        _sync()
        _nvtx_push("stage1/encode_images")
        t0 = time.perf_counter()
        res = orig_enc_imgs(self, image, height, width)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        _record_text_part("image_encode_s", dt)
        return res

    def wrapped_get_txt(self, prompt: str):
        if _in_null["active"]:
            return orig_get_txt(self, prompt)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        _nvtx_push("stage1/text_enc_prompt")
        t0 = time.perf_counter()
        res = orig_get_txt(self, prompt)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        _record_text_part("prompt_encode_s", dt)
        if _rank() == 0:
            print(f"[profile] Stage 1 prompt text_enc: {dt:.2f}s (shape={tuple(res.shape)})", flush=True)
        return res

    def wrapped_get_null(self):
        _sync()
        _nvtx_push("stage1/text_enc_null")
        t0 = time.perf_counter()
        _in_null["active"] = True
        try:
            res = orig_get_null(self)
        finally:
            _in_null["active"] = False
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        _record_text_part("null_encode_s", dt)
        if _rank() == 0:
            print(
                f"[profile] Stage 1 null text_enc: {dt:.2f}s (total T_text_enc={REC._text_enc_accum_s:.2f}s)",
                flush=True,
            )
        is_t2v = REC._cur_sample is not None and REC._cur_sample.get("mode") == "t2v"
        if REC.is_single_sample_low_ram() and is_t2v and ie_mod._text_encoder_cache is not None:
            ie_mod._text_encoder_cache = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if _rank() == 0:
                hm = _host_mem_gb()
                print(
                    f"[profile] Low-Host-RAM guard: released Qwen3.5-27B text encoder "
                    f"(host_avail={hm.get('node_avail_gb', 0):.1f} GB)",
                    flush=True,
                )
        return res

    def wrapped_get_spec(self, prompt, figure_ids, text_feature):
        _sync()
        _nvtx_push("stage1/text_enc_special_tokens")
        t0 = time.perf_counter()
        res = orig_get_spec(self, prompt, figure_ids, text_feature)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        _record_text_part("special_token_s", dt)
        if REC.is_single_sample_low_ram() and ie_mod._text_encoder_cache is not None:
            ie_mod._text_encoder_cache = None
            gc.collect()
        return res

    ie_mod.Magi2InferenceEngine._encode_images = wrapped_enc_imgs
    ie_mod.Magi2InferenceEngine.get_text_embedding = wrapped_get_txt
    ie_mod.Magi2InferenceEngine.get_null_feature = wrapped_get_null
    ie_mod.Magi2InferenceEngine.get_special_token = wrapped_get_spec

    # --- Stage 2: Base DiT denoising (100 steps @ 512x896) ---
    orig_sample = samp_mod.Magi2PreviewSampler.sample
    orig_forward = samp_mod.Magi2PreviewSampler.forward
    orig_step = samp_mod.Magi2PreviewSampler.step

    def wrapped_sample(self, sampler_input):
        REC._base_step_idx = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        _nvtx_push("stage2/base_dit")
        t0 = time.perf_counter()
        out = orig_sample(self, sampler_input)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()

        if REC._cur_sample is not None:
            steps = REC._cur_sample["base_dit"]["steps"]
            totals = [x["total_s"] for x in steps]
            steady = totals[1:] if len(totals) > 1 else totals
            mem = _gpu_mem_gb()
            REC.update_global_peak(mem)
            REC._cur_sample["T_base_dit_s"] = round(dt, 3)
            REC._cur_sample["base_dit"].update(
                {
                    "num_steps": len(steps),
                    "step1_s": round(totals[0], 4) if totals else 0.0,
                    "mean_step_s": round(statistics.mean(totals), 4) if totals else 0.0,
                    "steady_mean_step_s": round(statistics.mean(steady), 4) if steady else 0.0,
                    "median_step_s": round(statistics.median(totals), 4) if totals else 0.0,
                    "min_step_s": round(min(totals), 4) if totals else 0.0,
                    "max_step_s": round(max(totals), 4) if totals else 0.0,
                }
            )
            REC._cur_sample["gpu_memory_peaks_gb"]["base_dit"] = mem
            REC._cur_sample["host_memory_gb"]["after_base_dit"] = _host_mem_gb()
            if _rank() == 0:
                print(
                    f"[profile] Stage 2 T_base_dit={dt:.2f}s ({len(steps)} steps, "
                    f"step1={totals[0] if totals else 0:.2f}s, "
                    f"steady_mean={statistics.mean(steady) if steady else 0:.3f}s, "
                    f"GPU peak={mem['peak_alloc_gb']:.2f} GB)",
                    flush=True,
                )
            REC.flush()
        return out

    def wrapped_forward(self, model_input):
        REC._base_step_idx += 1
        idx = REC._base_step_idx
        REC.nsys.maybe_start("base_dit", idx)
        _sync()
        _nvtx_push(f"base_dit/step_{idx:03d}")
        _nvtx_push("base_dit/forward")
        t0 = time.perf_counter()
        REC._base_fwd_t0 = t0
        out = orig_forward(self, model_input)
        _sync()
        REC._base_fwd_s = time.perf_counter() - t0
        _nvtx_pop()
        return out

    def wrapped_step(
        self,
        model_output,
        latent,
        audio_latent,
        video_txt_guidance_scale,
        audio_txt_guidance_scale,
        video_scheduler,
        audio_scheduler,
        t,
        cfg_config=None,
    ):
        _nvtx_push("base_dit/scheduler_step")
        t0 = time.perf_counter()
        out = orig_step(
            self,
            model_output,
            latent,
            audio_latent,
            video_txt_guidance_scale,
            audio_txt_guidance_scale,
            video_scheduler,
            audio_scheduler,
            t,
            cfg_config=cfg_config,
        )
        _sync()
        sched_s = time.perf_counter() - t0
        _nvtx_pop()  # scheduler_step
        _nvtx_pop()  # base_dit/step_XXX

        idx = REC._base_step_idx
        REC.nsys.maybe_stop("base_dit", idx)

        total_s = time.perf_counter() - REC._base_fwd_t0
        mem = _gpu_mem_gb()
        t_val = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
        step_rec = {
            "step": idx,
            "t": round(t_val, 3),
            "forward_s": round(REC._base_fwd_s, 4),
            "sched_s": round(sched_s, 4),
            "total_s": round(total_s, 4),
            "mem_alloc_gb": mem["alloc_gb"],
            "mem_peak_gb": mem["peak_alloc_gb"],
        }
        if REC._cur_sample is not None:
            REC._cur_sample["base_dit"]["steps"].append(step_rec)
            if idx in (1, 2, 3, 5, 10) or idx % 10 == 0:
                if _rank() == 0:
                    print(
                        f"[profile] base_dit step {idx:03d} (t={t_val:6.1f}): "
                        f"total={total_s:.3f}s (fwd={REC._base_fwd_s:.3f}s) | "
                        f"GPU alloc={mem['alloc_gb']:.2f} GB peak={mem['peak_alloc_gb']:.2f} GB",
                        flush=True,
                    )
                REC.flush()
        return out

    samp_mod.Magi2PreviewSampler.sample = wrapped_sample
    samp_mod.Magi2PreviewSampler.forward = wrapped_forward
    samp_mod.Magi2PreviewSampler.step = wrapped_step

    # --- Stage 3: 1080p Refiner (5 steps @ 1088x1920) ---
    orig_refiner_eval = ie_mod.Magi2InferenceEngine.evaluate_magi2_refiner_with_latent
    orig_refiner_fwd = ie_mod.Magi2InferenceEngine._forward_magi2_refiner

    def wrapped_refiner_eval(self, *args, **kwargs):
        if REC.is_single_sample_low_ram():
            if getattr(self, "model", None) is not None:
                if _rank() == 0:
                    print(
                        "[profile] Low-Host-RAM guard: releasing preview DiT GPU weights before refiner",
                        flush=True,
                    )
                _free_module_storage(self.model)
            if isinstance(getattr(self, "magi2_refiner", None), _DeferredRefinerSentinel):
                _sync()
                _nvtx_push("stage0/lazy_load_refiner")
                tl0 = time.perf_counter()
                ref_model = _run_staggered(orig_load_refiner, REC.pipeline_config, "lazy_load_magi2_refiner")
                ref_model.eval()
                orig_offload_setup(ref_model, self._refiner_mode, self.device)
                self.magi2_refiner = ref_model
                _sync()
                tl_dt = time.perf_counter() - tl0
                _nvtx_pop()
                REC.data["startup"]["refiner_load_s"] = round(tl_dt, 3)
                REC.data["startup"]["T_model_load_s"] = round(
                    REC.data["startup"].get("T_model_load_s", 0.0) + tl_dt, 3
                )
                if _rank() == 0:
                    hm = _host_mem_gb()
                    print(
                        f"[profile] Lazy-loaded magi2_refiner in {tl_dt:.2f}s "
                        f"(host_avail={hm.get('node_avail_gb', 0):.1f} GB)",
                        flush=True,
                    )
                REC.flush()

        REC._refiner_call_idx = 0
        cfg_scale = getattr(self.config, "magi2_refiner_video_txt_guidance_scale", 2.0)
        REC._refiner_calls_per_step = 1 if (cfg_scale == 0) else 2
        REC._refiner_cur_step = {}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        _nvtx_push("stage3/refiner")
        t0 = time.perf_counter()
        out = orig_refiner_eval(self, *args, **kwargs)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()

        if REC._cur_sample is not None:
            steps = REC._cur_sample["refiner"]["steps"]
            totals = [x["total_s"] for x in steps]
            mem = _gpu_mem_gb()
            REC.update_global_peak(mem)
            REC._cur_sample["T_refiner_s"] = round(dt, 3)
            REC._cur_sample["refiner"].update(
                {
                    "num_steps": len(steps),
                    "mean_step_s": round(statistics.mean(totals), 4) if totals else 0.0,
                    "min_step_s": round(min(totals), 4) if totals else 0.0,
                    "max_step_s": round(max(totals), 4) if totals else 0.0,
                }
            )
            REC._cur_sample["gpu_memory_peaks_gb"]["refiner"] = mem
            REC._cur_sample["host_memory_gb"]["after_refiner"] = _host_mem_gb()
            if _rank() == 0:
                print(
                    f"[profile] Stage 3 T_refiner={dt:.2f}s ({len(steps)} steps, "
                    f"mean={statistics.mean(totals) if totals else 0:.2f}s, "
                    f"GPU peak={mem['peak_alloc_gb']:.2f} GB)",
                    flush=True,
                )
            REC.flush()
        return out

    def wrapped_refiner_fwd(self, *args, **kwargs):
        REC._refiner_call_idx += 1
        cps = REC._refiner_calls_per_step
        step_idx = (REC._refiner_call_idx - 1) // cps + 1
        sub_idx = (REC._refiner_call_idx - 1) % cps
        sub_tag = "uncond" if (cps == 1 or sub_idx == 1) else "cond"

        if sub_idx == 0:
            REC.nsys.maybe_start("refiner", step_idx)
            _nvtx_push(f"refiner/step_{step_idx:02d}")
            REC._refiner_cur_step = {"step": step_idx, "t_start": time.perf_counter()}

        _sync()
        _nvtx_push(f"refiner/forward_{sub_tag}")
        t0 = time.perf_counter()
        out = orig_refiner_fwd(self, *args, **kwargs)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()

        REC._refiner_cur_step[f"{sub_tag}_s"] = round(dt, 4)

        if sub_idx == cps - 1:
            _nvtx_pop()  # refiner/step_XX
            REC.nsys.maybe_stop("refiner", step_idx)
            total_s = time.perf_counter() - REC._refiner_cur_step.pop("t_start")
            mem = _gpu_mem_gb()
            REC._refiner_cur_step["total_s"] = round(total_s, 4)
            REC._refiner_cur_step["mem_alloc_gb"] = mem["alloc_gb"]
            REC._refiner_cur_step["mem_peak_gb"] = mem["peak_alloc_gb"]
            if REC._cur_sample is not None:
                REC._cur_sample["refiner"]["steps"].append(dict(REC._refiner_cur_step))
                if _rank() == 0:
                    print(
                        f"[profile] refiner step {step_idx:02d}: total={total_s:.3f}s "
                        f"(cond={REC._refiner_cur_step.get('cond_s', 0):.3f}s, "
                        f"uncond={REC._refiner_cur_step.get('uncond_s', 0):.3f}s) | "
                        f"GPU peak={mem['peak_alloc_gb']:.2f} GB",
                        flush=True,
                    )
                REC.flush()
        return out

    ie_mod.Magi2InferenceEngine.evaluate_magi2_refiner_with_latent = wrapped_refiner_eval
    ie_mod.Magi2InferenceEngine._forward_magi2_refiner = wrapped_refiner_fwd

    # --- Stage 4: TurboVAE video decode + Audio VAE decode ---
    orig_post = ie_mod.Magi2InferenceEngine.post_process
    orig_dec_vid = ie_mod.Magi2InferenceEngine.decode_video
    orig_dec_aud = ie_mod.Magi2InferenceEngine.decode_audio

    def wrapped_dec_vid(self, latent):
        _sync()
        _nvtx_push("stage4/vae_video_decode")
        t0 = time.perf_counter()
        out = orig_dec_vid(self, latent)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            REC._cur_sample["vae_mux_breakdown_s"]["vae_video_decode_s"] = round(dt, 3)
        return out

    def wrapped_dec_aud(self, audio_latent):
        _sync()
        _nvtx_push("stage4/audio_decode")
        t0 = time.perf_counter()
        out = orig_dec_aud(self, audio_latent)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            REC._cur_sample["vae_mux_breakdown_s"]["audio_decode_s"] = round(dt, 3)
        return out

    def wrapped_post(self, latent_video, latent_audio=None):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        _nvtx_push("stage4/post_process")
        t0 = time.perf_counter()
        out = orig_post(self, latent_video, latent_audio=latent_audio)
        _sync()
        dt = time.perf_counter() - t0
        _nvtx_pop()
        if REC._cur_sample is not None:
            mem = _gpu_mem_gb()
            REC.update_global_peak(mem)
            REC._cur_sample["vae_mux_breakdown_s"]["post_process_s"] = round(dt, 3)
            REC._cur_sample["gpu_memory_peaks_gb"]["vae_decode"] = mem
            REC._cur_sample["host_memory_gb"]["after_vae_decode"] = _host_mem_gb()
            REC.flush()
        return out

    ie_mod.Magi2InferenceEngine.decode_video = wrapped_dec_vid
    ie_mod.Magi2InferenceEngine.decode_audio = wrapped_dec_aud
    ie_mod.Magi2InferenceEngine.post_process = wrapped_post


def main() -> None:
    repo_dir = os.environ.get("MAGI2_REPO_DIR", DEFAULT_REPO_DIR)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    # 1. Apply SM80 (Ampere) & F1 Stage 1/4 fast patches BEFORE loading models
    _load_sm80_patch()
    _load_stage14_patch()

    # 2. Install 4-stage profiling + Host-RAM guard hooks
    _install_hooks()

    # 3. Run upstream MAGI-2 entry point verbatim
    import inference.pipeline.entry as entry_mod
    try:
        entry_mod.main()
    finally:
        REC.data["total_wall_s"] = round(time.perf_counter() - REC.t_proc_start, 3)
        REC.flush()
        REC.print_summary()


if __name__ == "__main__":
    main()
