#!/usr/bin/env python3
"""OOM-Proof Stage-Disaggregated Batched Engine for F1 on Perlmutter (8x A100-80GB).

Executes any number of prompts AND/OR experimental arms cleanly under 251 GiB Host RAM
by disaggregating the 4 stages across the batch:
  Stage 1: Load pre-encoded BF16 skip_layer=2 prompt embeddings + null_emb (~5 ms/sample;
           only loads 52 GB Qwen3.5-27B if a prompt embedding is missing, then frees it).
  Stage 2: Staggered load of 114B magi2_preview ONCE -> run ALL (arm x sample) Base DiT
           trajectories back-to-back (1 JIT compile total!), saving latents + initial noise
           (x_1, x_0) to disk -> free magi2_preview completely.
  Stage 3+4: Staggered load of 13 GB magi2_refiner ONCE -> run ALL Refiner + 8-GPU bit-exact
             TurboVAED + Stable Audio VAE + ffmpeg mux back-to-back (1 Triton compile total!),
             saving MP4s, post-refiner latents, and complete JSON timing receipts.

Supports multi-arm specs via ``--arms-json`` (e.g. W1-T4a running 100/50/35/25/50+LateCFG
inside one single job with zero redundant model reloads or JIT recompiles!).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

BASE_DIR = Path(os.environ.get("BASE_DIR", "$PSCRATCH/f1"))
REPO_DIR = Path(os.environ.get("MAGI2_REPO_DIR", str(BASE_DIR / "MAGI-2-preview")))
CKPT_ROOT = Path(os.environ.get("MAGI2_CKPT_ROOT", str(BASE_DIR / "ckpt")))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(BASE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "scripts"))


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _free_module_storage(module: torch.nn.Module) -> None:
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
                pass
        for b in module.buffers():
            try:
                t = b.to_local() if hasattr(b, "to_local") else b
                t.untyped_storage().resize_(0)
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _run_staggered(fn, *args, label: str = ""):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "4"))
    res = None
    for lr in range(local_world):
        if local_rank == lr:
            res = fn(*args)
        dist.barrier()
    return res


def _broadcast_tensor(t: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    rank = dist.get_rank()
    ndim_t = torch.zeros(1, dtype=torch.int64, device=device)
    if rank == 0:
        assert t is not None
        t = t.to(device=device, dtype=dtype).contiguous()
        ndim_t[0] = t.ndim
    dist.broadcast(ndim_t, src=0)
    ndim = int(ndim_t.item())
    shape_t = torch.zeros(ndim, dtype=torch.int64, device=device)
    if rank == 0:
        shape_t[:] = torch.tensor(list(t.shape), dtype=torch.int64, device=device)
    dist.broadcast(shape_t, src=0)
    shape = tuple(int(x) for x in shape_t.tolist())
    if rank != 0:
        t = torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(t, src=0)
    return t


def _load_or_encode_embeddings(
    entries: list[dict[str, Any]],
    emb_dir: Path,
    cache_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    skip_layer: int = 2,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
    """Load pre-encoded skip_layer=2 embeddings on rank 0 (encoding any missing ones), return CPU dict."""
    import stage14_fast_patch as s14
    from inference.pipeline.inference_engine import NEGATIVE_PROMPT

    rank = dist.get_rank()
    t0 = time.perf_counter()
    pos_embs_cpu: dict[str, torch.Tensor] = {}
    null_emb_cpu: Optional[torch.Tensor] = None

    if rank == 0:
        emb_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        null_path = s14._null_cache_path(
            cache_dir, str(CKPT_ROOT / "text_encoder"), NEGATIVE_PROMPT, dtype, skip_layer=skip_layer
        )
        missing = [e for e in entries if not (emb_dir / f"{e['sample_id']}.pt").is_file()]
        if missing or not null_path.is_file():
            print(
                f"[f1-batch][Stage 1] Encoding {len(missing)} missing prompts + null_exists={null_path.is_file()}...",
                flush=True,
            )
            from inference.model.qwen35 import Qwen35TextEncoder

            enc = Qwen35TextEncoder(
                str(CKPT_ROOT / "text_encoder"),
                device=str(device),
                precision=dtype,
                max_length=7000,
                skip_layer=skip_layer,
            )
            if not null_path.is_file():
                ne = enc.encode(NEGATIVE_PROMPT).to(dtype=dtype).detach().cpu()
                tmp = null_path.with_suffix(".tmp")
                torch.save(ne, tmp)
                os.replace(tmp, null_path)
            for e in missing:
                sid = e["sample_id"]
                pstr = json.dumps(e["prompt_json"], ensure_ascii=False)
                pe = enc.encode(pstr).to(dtype=dtype).detach().cpu()
                out_pt = emb_dir / f"{sid}.pt"
                tmp = out_pt.with_suffix(".tmp")
                torch.save(pe, tmp)
                os.replace(tmp, out_pt)
            del enc
            gc.collect()
            torch.cuda.empty_cache()

        null_emb_cpu = torch.load(null_path, map_location="cpu", weights_only=True).to(dtype=dtype)
        for e in entries:
            sid = e["sample_id"]
            pos_embs_cpu[sid] = torch.load(emb_dir / f"{sid}.pt", map_location="cpu", weights_only=True).to(dtype=dtype)

    dist.barrier()
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[f1-batch][Stage 1] Ready: {len(entries)} prompt embeddings + null_emb in {dt:.2f}s",
            flush=True,
        )
    return pos_embs_cpu, null_emb_cpu, dt


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Stage-Disaggregated Batched Engine")
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, default=BASE_DIR / "cache/text_embs_skip2")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=-1)
    parser.add_argument("--arms-json", type=str, default="", help="JSON list of arm dicts or path to .json file")
    parser.add_argument("--arm-name", type=str, default="default")
    parser.add_argument("--num-inference-steps", type=int, default=100)
    parser.add_argument("--refiner-steps", type=int, default=5)
    parser.add_argument("--cfg-drop-t", type=float, default=0.0)
    parser.add_argument("--teacache-thresh", type=float, default=0.0)
    parser.add_argument("--teacache-max-skip", type=int, default=3)
    parser.add_argument("--sparse-mode", type=str, default="none", choices=["none", "audio_preserving", "naive_video"])
    parser.add_argument("--sparse-rt", type=int, default=6)
    parser.add_argument("--sparse-rh", type=int, default=12)
    parser.add_argument("--sparse-rw", type=int, default=20)
    parser.add_argument("--refiner-radius", type=str, default="", help="Optional comma rt,rh,rw override for Refiner")
    parser.add_argument("--save-latents", action="store_true")
    parser.add_argument("--skip-refiner", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    # 1. Apply SM80 + Stage 1/4 fast patches BEFORE importing Magi2 models
    import sm80_patch
    import stage14_fast_patch as s14
    import teacache_patch

    sm80_patch.apply_sm80_patches()
    s14.apply_stage14_fast_patches()

    # Optional sparse attention patch (if installed in scripts/)
    sparse_mod = None
    try:
        import sparse_attn_patch as sparse_mod  # type: ignore
    except ImportError:
        sparse_mod = None

    from inference.common.magi2_config import Magi2Config, load_config
    from inference.common.offload_utils import OffloadMode, OffloadUtils
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model, load_magi2_refiner
    from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel, psm
    from inference.model.turbo_vaed import get_turbo_vaed
    from inference.pipeline.audio_decoder import SAAudioFeatureExtractor
    from inference.pipeline.inference_engine import (
        CFGConfig,
        EvalInput,
        Magi2InferenceEngine,
        ZeroSNRDDPMDiscretization,
        resample_audio_sinc,
    )
    from inference.pipeline.pipeline import Magi2Evaluator
    from inference.pipeline.preview_data_proxy import Magi2DataProxy, SamplerInput
    from inference.pipeline.refiner_data_proxy import Magi2RefinerDataProxy
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler, Magi2PreviewSampler

    # Parse arms list
    if args.arms_json:
        p = Path(args.arms_json)
        raw_arms = p.read_text(encoding="utf-8") if p.is_file() else args.arms_json
        arms: list[dict[str, Any]] = json.loads(raw_arms)
    else:
        arms = [
            {
                "name": args.arm_name,
                "steps": args.num_inference_steps,
                "refiner_steps": args.refiner_steps,
                "cfg_drop_t": args.cfg_drop_t,
                "teacache_thresh": args.teacache_thresh,
                "teacache_max_skip": args.teacache_max_skip,
                "sparse_mode": args.sparse_mode,
                "sparse_rt": args.sparse_rt,
                "sparse_rh": args.sparse_rh,
                "sparse_rw": args.sparse_rw,
                "refiner_radius": args.refiner_radius,
            }
        ]

    # Load prompts slice
    all_entries = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    end_idx = len(all_entries) if args.end_idx < 0 else min(args.end_idx, len(all_entries))
    entries = all_entries[args.start_idx : end_idx]

    # Build config (same as entry.py for 1080p)
    cfg_path = REPO_DIR / "configs/magi2_refiner.json"
    config = load_config(str(cfg_path))
    eval_cfg = config.evaluation_config
    if not dist.is_initialized():
        dist.init_process_group(backend=config.engine_config.distributed_backend)
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    torch.cuda.set_device(local_rank)
    initialize_model_parallel(
        cp_size=config.engine_config.cp_size,
        distributed_timeout_minutes=config.engine_config.distributed_timeout_minutes,
    )
    if config.engine_config.ep_size > 1:
        initialize_expert_parallel(config.engine_config.ep_size)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    if rank == 0:
        args.output_root.mkdir(parents=True, exist_ok=True)
        print(
            f"[f1-batch] Job={os.environ.get('SLURM_JOB_ID', 'local')} world={world_size} "
            f"prompts={len(entries)} [{args.start_idx}:{end_idx}] arms={[a['name'] for a in arms]}",
            flush=True,
        )

    # =========================================================================
    # STAGE 1: Load/Pre-encode ALL prompt embeddings (skip_layer=2) + null_emb
    # =========================================================================
    pos_embs_cpu, null_emb_cpu, t_stage1_all = _load_or_encode_embeddings(
        entries,
        emb_dir=args.emb_dir,
        cache_dir=BASE_DIR / "cache",
        device=device,
        dtype=dtype,
        skip_layer=2,
    )
    context_null_gpu = _broadcast_tensor(null_emb_cpu, device=device, dtype=dtype)

    # =========================================================================
    # STAGE 2: Load 114B Base DiT ONCE -> Run ALL (arm x sample) trajectories
    # =========================================================================
    t_load_base0 = time.perf_counter()
    base_model = _run_staggered(load_magi2_model, config, label="load_magi2_model")
    base_model.eval()
    base_model.to(device)
    _sync()
    t_load_base = time.perf_counter() - t_load_base0
    if rank == 0:
        print(
            f"[f1-batch][Stage 2] Loaded magi2_preview in {t_load_base:.2f}s "
            f"(GPU alloc={torch.cuda.memory_allocated() / 1e9:.2f} GB)",
            flush=True,
        )

    data_proxy = Magi2DataProxy(eval_cfg.data_proxy_config)
    sampler = Magi2PreviewSampler(base_model, data_proxy, str(device), dtype)
    cfg_config = CFGConfig(
        use_cfg_trick=eval_cfg.use_cfg_trick,
        cfg_trick_start_frame=eval_cfg.cfg_trick_start_frame,
        cfg_trick_value=eval_cfg.cfg_trick_value,
        use_dynamic_cfg=eval_cfg.use_dynamic_cfg,
        dynamic_cfg_start_t=eval_cfg.dynamic_cfg_start_t,
        dynamic_cfg_cutoff_value=eval_cfg.dynamic_cfg_cutoff_value,
        video_txt_guidance_scale=eval_cfg.video_txt_guidance_scale,
        audio_txt_guidance_scale=eval_cfg.audio_txt_guidance_scale,
        use_ref_for_uncond=eval_cfg.use_ref_for_uncond,
        use_skimmed_cfg_linear=eval_cfg.use_skimmed_cfg_linear,
        skimmed_cfg_scale=eval_cfg.skimmed_cfg_scale,
        cfg_rescale=eval_cfg.cfg_rescale,
    )

    preview_width, preview_height = 896, 512
    refiner_width, refiner_height = 1920, 1088
    output_width, output_height = 1920, 1080
    video_frame_length = int(round(args.seconds * float(eval_cfg.fps) * 2))
    video_latent_length = (video_frame_length - 1) // eval_cfg.vae_stride[0] + 1  # 32
    latent_h = preview_height // eval_cfg.vae_stride[1]  # 32
    latent_w = preview_width // eval_cfg.vae_stride[2]   # 56
    audio_latent_length = int(round(args.seconds * float(eval_cfg.data_proxy_config.audio_latent_fps)))  # 250

    profile_name = f"batch_profile_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    profile_path = args.output_root / profile_name
    profile_records: dict[str, Any] = {
        "meta": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "world_size": world_size,
            "prompts_json": str(args.prompts_json),
            "slice": [args.start_idx, end_idx],
            "stage1_prep_s": round(t_stage1_all, 3),
            "base_load_s": round(t_load_base, 3),
        },
        "arms": {},
    }

    # Pending items to pass into Stage 3+4: list of (arm, entry, latent_path)
    stage3_queue: list[tuple[dict[str, Any], dict[str, Any], Path]] = []

    for arm in arms:
        arm_name = arm["name"]
        arm_dir = args.output_root / arm_name
        if rank == 0:
            arm_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        steps = int(arm.get("steps", 100))
        cfg_drop_t = float(arm.get("cfg_drop_t", 0.0))
        tc_thresh = float(arm.get("teacache_thresh", 0.0))
        tc_max_skip = int(arm.get("teacache_max_skip", 3))
        sparse_mode = str(arm.get("sparse_mode", "none"))

        ctrl = teacache_patch.install_sampler_acceleration(
            cfg_drop_t=cfg_drop_t,
            teacache_thresh=tc_thresh,
            teacache_max_skip=tc_max_skip,
        )
        if sparse_mod is not None:
            sparse_mod.configure_base_sparse_attention(
                mode=sparse_mode,
                rt=int(arm.get("sparse_rt", 3)),
                rh=int(arm.get("sparse_rh", 1)),
                rw=int(arm.get("sparse_rw", 2)),
                video_shape=(video_latent_length, latent_h, latent_w),
                audio_tokens=audio_latent_length,
                full_same_t_tile=bool(arm.get("full_same_t_tile", True)),
                radial_decay=bool(arm.get("radial_decay", True)),
                naive_audio_t_radius=int(arm.get("naive_audio_t_radius", 1)),
            )
        elif sparse_mode != "none":
            raise RuntimeError(f"sparse_mode={sparse_mode} requested but sparse_attn_patch.py not found")

        arm_rec: dict[str, Any] = {"config": arm, "samples": {}}
        profile_records["arms"][arm_name] = arm_rec

        for e in entries:
            sid = e["sample_id"]
            seed = int(e["seed"])
            mp4_path = arm_dir / f"{sid}.mp4"
            lat_path = arm_dir / f"{sid}_latents.pt"
            base_lat_tmp = arm_dir / f"{sid}_base_latents.pt"

            # Resume-safe: skip Stage 2 if base latents or final mp4 already exist
            skip_s2 = False
            if rank == 0:
                if mp4_path.is_file() and (not args.save_latents or lat_path.is_file()):
                    skip_s2 = True
                elif base_lat_tmp.is_file():
                    skip_s2 = True
            skip_t = torch.tensor([1 if skip_s2 else 0], device=device, dtype=torch.int64)
            dist.broadcast(skip_t, src=0)
            if int(skip_t.item()) == 1:
                if rank == 0:
                    print(f"[f1-batch][Stage 2] Resume-skipping {arm_name}/{sid} (already cached)", flush=True)
                if not args.skip_refiner:
                    stage3_queue.append((arm, e, base_lat_tmp))
                continue

            # Broadcast pre-encoded prompt embedding & exact deterministic initial noise (x_1)
            ctx_gpu = _broadcast_tensor(
                pos_embs_cpu.get(sid) if rank == 0 else None, device=device, dtype=dtype
            )
            if rank == 0:
                g = torch.Generator(device="cpu").manual_seed(seed)
                init_v = torch.randn(
                    (1, eval_cfg.z_dim, video_latent_length, latent_h, latent_w),
                    generator=g,
                    dtype=torch.float32,
                )
                init_a = torch.randn(
                    (1, audio_latent_length, 64),
                    generator=g,
                    dtype=torch.float32,
                )
            else:
                init_v, init_a = None, None
            init_v_gpu = _broadcast_tensor(init_v, device=device, dtype=torch.float32)
            init_a_gpu = _broadcast_tensor(init_a, device=device, dtype=torch.float32)

            v_sched = FlowUniPCMultistepScheduler()
            a_sched = FlowUniPCMultistepScheduler()
            v_sched.set_timesteps(steps, device=device, shift=float(eval_cfg.shift))
            a_sched.set_timesteps(steps, device=device, shift=float(eval_cfg.shift))

            ref_audio = torch.zeros(1, 0, 64, dtype=torch.float32, device=device)
            sampler_input = SamplerInput(
                video_t_list=v_sched.timesteps,
                audio_t_list=a_sched.timesteps,
                latent=init_v_gpu,
                audio_latent=init_a_gpu,
                txt_feat=ctx_gpu,
                null_txt_feat=context_null_gpu,
                ref_audio_feat=ref_audio,
                ref_video_feat=None,
                video_scheduler=v_sched,
                audio_scheduler=a_sched,
                cfg_config=cfg_config,
                ref_image_feat=None,
                ref_image_feat_len=None,
                ref_image_special_token_embedding=None,
            )

            torch.cuda.reset_peak_memory_stats()
            dist.barrier()
            _sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                base_v, base_a = sampler.sample(sampler_input)
            _sync()
            dt_base = time.perf_counter() - t0
            peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

            if rank == 0:
                payload = {
                    "sample_id": sid,
                    "seed": seed,
                    "arm": arm_name,
                    "init_video_noise": init_v.to(torch.bfloat16) if args.save_latents else None,
                    "init_audio_noise": init_a.to(torch.bfloat16) if args.save_latents else None,
                    "video_latent": base_v.detach().cpu().to(torch.bfloat16),
                    "audio_latent": base_a.detach().cpu().to(torch.bfloat16),
                }
                tmp = base_lat_tmp.with_suffix(".tmp")
                torch.save(payload, tmp)
                os.replace(tmp, base_lat_tmp)
                arm_rec["samples"][sid] = {
                    "T_base_dit_s": round(dt_base, 3),
                    "base_peak_gb": peak_gb,
                    "sampler_stats": ctrl.stats(),
                }
                print(
                    f"[f1-batch][Stage 2] {arm_name}/{sid}: {dt_base:.2f}s ({steps} steps, peak={peak_gb:.2f} GB) "
                    f"| stats={ctrl.stats()}",
                    flush=True,
                )
                profile_path.write_text(
                    json.dumps(profile_records, indent=2) + "\n", encoding="utf-8"
                )
            dist.barrier()

            if not args.skip_refiner:
                stage3_queue.append((arm, e, base_lat_tmp))
            elif rank == 0 and args.save_latents:
                os.replace(base_lat_tmp, lat_path)

    # Free 114B Base DiT completely before Stage 3 Refiner!
    if rank == 0:
        print("[f1-batch] Releasing 114B magi2_preview weights before Stage 3 Refiner...", flush=True)
    del sampler
    _free_module_storage(base_model)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    if args.skip_refiner or not stage3_queue:
        if rank == 0:
            print("[f1-batch] Stage 2-only complete (skip_refiner=True).", flush=True)
        dist.destroy_process_group()
        return

    # =========================================================================
    # STAGE 3 + 4: Load Refiner + TurboVAED ONCE -> Run ALL queued samples
    # =========================================================================
    t_load_ref0 = time.perf_counter()
    refiner_model = _run_staggered(load_magi2_refiner, config, label="load_magi2_refiner")
    refiner_model.eval()
    refiner_model.to(device)
    turbo_vae = get_turbo_vaed(
        eval_cfg.student_config,
        eval_cfg.student_ckpt,
        str(device),
        weight_dtype=dtype,
    )
    audio_vae = SAAudioFeatureExtractor(eval_cfg.audio_model_path) if rank == 0 else None
    refiner_proxy = Magi2RefinerDataProxy(eval_cfg.magi2_refiner_data_proxy_config)
    refiner_sigmas = ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)
    _sync()
    t_load_ref = time.perf_counter() - t_load_ref0
    profile_records["meta"]["refiner_vae_load_s"] = round(t_load_ref, 3)
    if rank == 0:
        print(
            f"[f1-batch][Stage 3+4] Loaded Refiner + TurboVAED (all {world_size} GPUs) in {t_load_ref:.2f}s",
            flush=True,
        )

    # Instantiate a lightweight shim holding refiner_model + refiner_proxy + config so we can
    # call upstream Magi2InferenceEngine.evaluate_magi2_refiner_with_latent VERBATIM!
    class _RefinerShim:
        pass

    shim = _RefinerShim()
    shim.config = eval_cfg
    shim.device = str(device)
    shim.dtype = dtype
    shim.vae_stride = eval_cfg.vae_stride
    shim.patch_size = eval_cfg.patch_size
    shim.z_dim = eval_cfg.z_dim
    shim.fps = float(eval_cfg.fps)
    shim.shift = eval_cfg.shift
    shim.audio_latent_dim = 64
    shim.magi2_refiner = refiner_model
    shim.magi2_refiner_data_proxy = refiner_proxy
    shim.magi2_refiner_sigmas = refiner_sigmas
    shim._refiner_mode = OffloadMode.GPU
    shim._forward_magi2_refiner = Magi2InferenceEngine._forward_magi2_refiner.__get__(shim)
    shim.evaluate_magi2_refiner_with_latent = Magi2InferenceEngine.evaluate_magi2_refiner_with_latent.__get__(shim)

    default_window_attn_cfg = dict(refiner_proxy.window_attn_config)

    for arm, e, base_lat_path in stage3_queue:
        arm_name = arm["name"]
        sid = e["sample_id"]
        seed = int(e["seed"])
        arm_dir = args.output_root / arm_name
        mp4_path = arm_dir / f"{sid}.mp4"
        lat_path = arm_dir / f"{sid}_latents.pt"

        # Skip if already done
        done = 1 if (rank == 0 and mp4_path.is_file() and (not args.save_latents or lat_path.is_file())) else 0
        done_t = torch.tensor([done], device=device, dtype=torch.int64)
        dist.broadcast(done_t, src=0)
        if int(done_t.item()) == 1:
            continue

        # Reset Refiner window radius to default, then apply optional per-arm override
        refiner_proxy.window_attn_config.clear()
        refiner_proxy.window_attn_config.update(default_window_attn_cfg)
        ref_rad_str = str(arm.get("refiner_radius", "")).strip()
        if ref_rad_str:
            rt, rh, rw = [int(x) for x in ref_rad_str.split(",")]
            refiner_proxy.window_attn_config["block_t_radius"] = rt
            refiner_proxy.window_attn_config["block_h_radius"] = rh
            refiner_proxy.window_attn_config["block_w_radius"] = rw

        payload = torch.load(base_lat_path, map_location="cpu", weights_only=True) if rank == 0 else None
        base_v_gpu = _broadcast_tensor(
            payload["video_latent"] if rank == 0 else None, device=device, dtype=torch.float32
        )
        base_a_gpu = _broadcast_tensor(
            payload["audio_latent"] if rank == 0 else None, device=device, dtype=torch.float32
        )
        ctx_gpu = _broadcast_tensor(
            pos_embs_cpu.get(sid) if rank == 0 else None, device=device, dtype=dtype
        )

        # Keep identical refiner seed across arms for fair A/B comparison
        torch.manual_seed(seed + 100000)
        torch.cuda.manual_seed_all(seed + 100000)

        # Stage 3: Upstream verbatim Refiner
        _sync()
        t_ref0 = time.perf_counter()
        with torch.inference_mode():
            ref_v, _ = shim.evaluate_magi2_refiner_with_latent(
                context=ctx_gpu,
                context_null=context_null_gpu,
                latent_video=base_v_gpu,
                latent_audio=base_a_gpu,
                refiner_width=refiner_width,
                refiner_height=refiner_height,
                magi2_refiner_num_inference_steps=int(arm.get("refiner_steps", 5)),
            )
        _sync()
        dt_ref = time.perf_counter() - t_ref0

        # Stage 4: Bit-exact 8-GPU chunk-parallel TurboVAED + Audio VAE + ffmpeg mux
        _sync()
        t_vae0 = time.perf_counter()
        z_in = ref_v.squeeze(0).to(dtype) if rank == 0 else None
        if z_in is not None and z_in.dim() == 4:
            z_in = z_in.unsqueeze(0)
        video_np = s14.parallel_turbo_vae_decode_uint8(turbo_vae, z_in, device)
        _sync()
        dt_vae = time.perf_counter() - t_vae0

        dt_mux = 0.0
        if rank == 0:
            t_m0 = time.perf_counter()
            assert video_np is not None and audio_vae is not None
            waveform = audio_vae.decode(base_a_gpu.squeeze(0).T)
            audio_np = resample_audio_sinc(waveform.squeeze(0).T.cpu().numpy(), 441 / 512)
            resized = Magi2Evaluator._resize_video(video_np, output_width, output_height)
            prefix = str(arm_dir / sid)
            Magi2Evaluator._save_video(resized, prefix, args.seconds, output_fps=25.0)
            Magi2Evaluator._mux_audio(prefix, audio_np, sample_rate=44100)
            dt_mux = time.perf_counter() - t_m0

            if args.save_latents:
                payload["refiner_video_latent"] = ref_v.detach().cpu().to(torch.bfloat16)
                tmp = lat_path.with_suffix(".tmp")
                torch.save(payload, tmp)
                os.replace(tmp, lat_path)
            if base_lat_path.is_file():
                base_lat_path.unlink()

            srec = profile_records["arms"][arm_name]["samples"].setdefault(sid, {})
            srec["T_refiner_s"] = round(dt_ref, 3)
            srec["T_vae_parallel_s"] = round(dt_vae, 3)
            srec["T_audio_save_mux_s"] = round(dt_mux, 3)
            srec["T_total_warm_est_s"] = round(
                srec.get("T_base_dit_s", 0.0) + dt_ref + dt_vae + dt_mux + 0.39, 3
            )
            print(
                f"[f1-batch][Stage 3+4] {arm_name}/{sid}: refiner={dt_ref:.2f}s, "
                f"vae_8gpu={dt_vae:.2f}s, mux={dt_mux:.2f}s -> {mp4_path.name}",
                flush=True,
            )
            profile_path.write_text(
                json.dumps(profile_records, indent=2) + "\n", encoding="utf-8"
            )
        dist.barrier()

    if rank == 0:
        print(f"[f1-batch] ALL DONE! Profile saved to {profile_path}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
