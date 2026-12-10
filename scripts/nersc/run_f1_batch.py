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
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

BASE_DIR = Path(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")))
REPO_DIR = Path(os.environ.get("MAGI2_REPO_DIR", str(BASE_DIR / "MAGI-2-preview")))
CKPT_ROOT = Path(os.environ.get("MAGI2_CKPT_ROOT", str(BASE_DIR / "ckpt")))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(BASE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "scripts"))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _AsyncTraceWriter:
    """Single-worker background Lustre writer so 8 GPUs never block on torch.save I/O."""

    def __init__(self, max_pending: int = 2) -> None:
        self._exec = ThreadPoolExecutor(max_workers=1)
        self._pending: list[Future[None]] = []
        self._max_pending = max(1, int(max_pending))

    @staticmethod
    def _write_atomic(payload: dict[str, Any], tmp_path: Path, final_path: Path, unlink_path: Optional[Path]) -> None:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, final_path)
        if unlink_path is not None and unlink_path != final_path and unlink_path.is_file():
            try:
                unlink_path.unlink()
            except OSError:
                pass

    def submit(
        self,
        payload: dict[str, Any],
        tmp_path: Path,
        final_path: Path,
        unlink_path: Optional[Path] = None,
    ) -> None:
        # Bound in-flight host memory by draining oldest write when queue is full
        while len(self._pending) >= self._max_pending:
            self._pending.pop(0).result()
        self._pending.append(self._exec.submit(self._write_atomic, payload, tmp_path, final_path, unlink_path))

    def flush(self) -> None:
        while self._pending:
            self._pending.pop(0).result()

    def close(self) -> None:
        self.flush()
        self._exec.shutdown(wait=True)


def _compute_latent_health(v: torch.Tensor, a: torch.Tensor) -> dict[str, float]:
    """Instant (<5 ms) latent quality telemetry to catch frozen video or silent audio Teacher failures."""
    vf = v.detach().float()
    af = a.detach().float()
    v_temp_std = float((vf[:, :, 1:] - vf[:, :, :-1]).std().item()) if vf.shape[2] > 1 else 0.0
    v_spat_std = float(vf.std().item()) if vf.numel() > 0 else 0.0
    a_rms = float(af.pow(2).mean().sqrt().item()) if af.numel() > 0 else 0.0
    a_temp_std = float((af[:, 1:] - af[:, :-1]).std().item()) if af.shape[1] > 1 else 0.0
    return {
        "video_temporal_std": round(v_temp_std, 5),
        "video_spatial_std": round(v_spat_std, 5),
        "audio_rms": round(a_rms, 5),
        "audio_temporal_std": round(a_temp_std, 5),
    }


def _pad_txt_batch(txt_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length [1, L_i, D] text embeddings along dim=1 and record exact true lengths."""
    lens = [int(t.shape[1]) for t in txt_list]
    max_len = max(lens)
    padded = []
    for t in txt_list:
        if t.shape[1] < max_len:
            t = F.pad(t, (0, 0, 0, max_len - t.shape[1]), value=0.0)
        padded.append(t)
    return torch.cat(padded, dim=0), torch.tensor(lens, device=txt_list[0].device, dtype=torch.int64)


def _select_trajectory_knot_indices(t_norms: list[float], num_knots: int) -> list[int]:
    """Select sorted unique ODE step indices spanning both uniform-in-t and step-space milestones.

    Always includes step 0 (t=1.0), exact midpoint closest to t=0.5, and quarter-step milestones
    so downstream distillation can supervise 2/4/8/10-step schedules and analyze curvature without
    re-running the 50-step Teacher.
    """
    steps = len(t_norms)
    if num_knots <= 0 or steps == 0:
        return []
    chosen: set[int] = {0}
    mid_idx = min(range(steps), key=lambda k: abs(t_norms[k] - 0.5))
    chosen.add(mid_idx)
    for frac in (0.25, 0.50, 0.75):
        chosen.add(min(steps - 1, max(0, int(round(frac * steps)))))
    for j in range(1, num_knots + 1):
        target_t = 1.0 - float(j) / float(num_knots + 1)
        best_k = min(range(steps), key=lambda k: abs(t_norms[k] - target_t))
        chosen.add(best_k)
    return sorted(chosen)


def _sample_batch_packed(
    *,
    base_model: torch.nn.Module,
    data_proxy: Any,
    sampler: Any,
    init_vs: list[torch.Tensor],
    init_as: list[torch.Tensor],
    txt_feats: list[torch.Tensor],
    null_txt_feat: torch.Tensor,
    steps: int,
    shift: float,
    cfg_config: Any,
    cfg_drop_t: float,
    device: torch.device,
    num_trajectory_knots: int = 0,
    save_knot_velocities: bool = False,
    capture_rank0: bool = False,
    traj_out: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float, dict[str, Any]]:
    """Sample P>=1 prompts simultaneously via MAGI-2's native varlen SimplePackedData (B=2P CFG / B=P Late-CFG).

    Mathematically equivalent to running each prompt individually at B=2 (cu_seqlens isolates
    each sequence completely inside FA2 / flex_attention), while amortizing per-step overhead
    and lifting A100 MoE expert token batching. Also snapshots exact Teacher ODE midpoint state
    at t_norm closest to 0.50 and optional multi-knot x(t_k) + v_cfg(t_k) trajectories at zero
    extra GPU compute!
    """
    from inference.pipeline.preview_data_proxy import ModelInput
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler

    P = len(init_vs)
    latents = [v.clone() for v in init_vs]
    audio_latents = [a.clone() for a in init_as]
    v_scheds = [FlowUniPCMultistepScheduler() for _ in range(P)]
    a_scheds = [FlowUniPCMultistepScheduler() for _ in range(P)]
    for i in range(P):
        v_scheds[i].set_timesteps(steps, device=device, shift=shift)
        a_scheds[i].set_timesteps(steps, device=device, shift=shift)

    t_list = v_scheds[0].timesteps
    t_norms = t_list.float() / 1000.0
    t_norms_py = [float(x) for x in t_norms.tolist()]
    mid_step_idx = int(torch.argmin((t_norms - 0.5).abs()).item())
    mid_t_val = float(t_norms[mid_step_idx].item())
    mid_vs: list[torch.Tensor] = [torch.empty(0) for _ in range(P)]
    mid_as: list[torch.Tensor] = [torch.empty(0) for _ in range(P)]

    knot_indices = _select_trajectory_knot_indices(t_norms_py, num_trajectory_knots) if capture_rank0 else []
    knot_set = set(knot_indices)
    traj_bufs: list[dict[str, Any]] = [
        {
            "teacher_timesteps": t_list.detach().cpu().float(),
            "step_indices": [],
            "ts": [],
            "v_lats": [],
            "a_lats": [],
            "vel_step_indices": [],
            "vel_ts": [],
            "v_vels": [],
            "a_vels": [],
        }
        for _ in range(P)
    ]

    video_cfgs, audio_cfgs = sampler.precalculate_cfg(t_list, latents[0].shape[2], cfg_config)
    _, _, video_t, video_h, video_w = latents[0].shape
    audio_t = audio_latents[0].shape[1]

    # Pre-pad text batches once for the entire 50-step trajectory (saves 50 redundant F.pad calls!)
    txt_b_cfg, txt_len_cfg = _pad_txt_batch(txt_feats + [null_txt_feat] * P)
    txt_b_cond, txt_len_cond = _pad_txt_batch(txt_feats)
    aud_len_cfg = torch.full((2 * P,), audio_t, device=device, dtype=torch.int64)
    aud_len_cond = torch.full((P,), audio_t, device=device, dtype=torch.int64)
    ref_a_cfg = torch.zeros((2 * P, 0, 64), device=device, dtype=torch.float32)
    ref_a_cond = torch.zeros((P, 0, 64), device=device, dtype=torch.float32)
    ref_al_cfg = torch.zeros((2 * P,), device=device, dtype=torch.int64)
    ref_al_cond = torch.zeros((P,), device=device, dtype=torch.int64)
    ref_vl_cfg = torch.zeros((2 * P,), device=device, dtype=torch.int64)
    ref_vl_cond = torch.zeros((P,), device=device, dtype=torch.int64)

    steps_cfg_dropped = 0
    for idx, (t, video_cfg, audio_cfg) in enumerate(zip(t_list, video_cfgs, audio_cfgs)):
        if idx == mid_step_idx:
            for i in range(P):
                mid_vs[i] = latents[i].detach().clone()
                mid_as[i] = audio_latents[i].detach().clone()

        t_scalar = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
        t_norm_s = t_scalar / 1000.0
        if capture_rank0 and idx in knot_set and idx > 0:
            for i in range(P):
                traj_bufs[i]["step_indices"].append(int(idx))
                traj_bufs[i]["ts"].append(round(t_norm_s, 6))
                traj_bufs[i]["v_lats"].append(latents[i].detach().cpu().to(torch.bfloat16))
                traj_bufs[i]["a_lats"].append(audio_latents[i].detach().cpu().to(torch.bfloat16))

        drop_cfg = (cfg_drop_t > 0.0) and (t_scalar < cfg_drop_t)

        if drop_cfg:
            steps_cfg_dropped += 1
            x_v = torch.cat(latents, dim=0)
            x_a = torch.cat(audio_latents, dim=0)
            t_b = torch.full((P,), t_norm_s, device=device, dtype=torch.float32)
            ptv = t_b.view(P, 1, 1, 1, 1).expand(P, 1, video_t, video_h, video_w).clone()
            pta = t_b.view(P, 1, 1).expand(P, audio_t, 1).clone()
            mi = ModelInput(
                x_t=x_v,
                audio_x_t=x_a,
                audio_feat_len=aud_len_cond,
                txt_feat=txt_b_cond,
                txt_feat_len=txt_len_cond,
                t=t_b,
                per_token_video_t=ptv,
                per_token_audio_t=pta,
                ref_audio_feat=ref_a_cond,
                ref_audio_feat_len=ref_al_cond,
                ref_video_feat=torch.empty_like(x_v),
                ref_video_feat_len=ref_vl_cond,
                ref_image_feat=None,
                ref_image_feat_len=None,
                ref_image_special_token_embedding=None,
            )
            proc = data_proxy.process_input(mi)
            pred_v, pred_a = data_proxy.process_output(base_model(*proc))
            for i in range(P):
                v_step = pred_v[i : i + 1] if pred_v.numel() > 0 else None
                a_step = pred_a[i : i + 1] if pred_a.numel() > 0 else None
                if capture_rank0 and save_knot_velocities and idx in knot_set and v_step is not None and a_step is not None:
                    traj_bufs[i]["vel_step_indices"].append(int(idx))
                    traj_bufs[i]["vel_ts"].append(round(t_norm_s, 6))
                    traj_bufs[i]["v_vels"].append(v_step.detach().cpu().to(torch.bfloat16))
                    traj_bufs[i]["a_vels"].append(a_step.detach().cpu().to(torch.bfloat16))
                if v_step is not None:
                    latents[i] = v_scheds[i].step(v_step, t, latents[i], return_dict=False)[0]
                if a_step is not None:
                    audio_latents[i] = a_scheds[i].step(a_step, t, audio_latents[i], return_dict=False)[0]
        else:
            x_v = torch.cat(latents + latents, dim=0)
            x_a = torch.cat(audio_latents + audio_latents, dim=0)
            t_b = torch.full((2 * P,), t_norm_s, device=device, dtype=torch.float32)
            ptv = t_b.view(2 * P, 1, 1, 1, 1).expand(2 * P, 1, video_t, video_h, video_w).clone()
            pta = t_b.view(2 * P, 1, 1).expand(2 * P, audio_t, 1).clone()
            mi = ModelInput(
                x_t=x_v,
                audio_x_t=x_a,
                audio_feat_len=aud_len_cfg,
                txt_feat=txt_b_cfg,
                txt_feat_len=txt_len_cfg,
                t=t_b,
                per_token_video_t=ptv,
                per_token_audio_t=pta,
                ref_audio_feat=ref_a_cfg,
                ref_audio_feat_len=ref_al_cfg,
                ref_video_feat=torch.empty_like(x_v),
                ref_video_feat_len=ref_vl_cfg,
                ref_image_feat=None,
                ref_image_feat_len=None,
                ref_image_special_token_embedding=None,
            )
            proc = data_proxy.process_input(mi)
            pred_v, pred_a = data_proxy.process_output(base_model(*proc))
            for i in range(P):
                pv_pair = torch.cat([pred_v[i : i + 1], pred_v[P + i : P + i + 1]], dim=0)
                pa_pair = torch.cat([pred_a[i : i + 1], pred_a[P + i : P + i + 1]], dim=0)
                latents[i], audio_latents[i], v_cfg_v, v_cfg_a = sampler.step(
                    (pv_pair, pa_pair),
                    latents[i],
                    audio_latents[i],
                    video_cfg,
                    audio_cfg,
                    v_scheds[i],
                    a_scheds[i],
                    t,
                    cfg_config=cfg_config,
                )
                if capture_rank0 and save_knot_velocities and idx in knot_set and v_cfg_v is not None and v_cfg_a is not None:
                    traj_bufs[i]["vel_step_indices"].append(int(idx))
                    traj_bufs[i]["vel_ts"].append(round(t_norm_s, 6))
                    traj_bufs[i]["v_vels"].append(v_cfg_v.detach().cpu().to(torch.bfloat16))
                    traj_bufs[i]["a_vels"].append(v_cfg_a.detach().cpu().to(torch.bfloat16))

    if traj_out is not None:
        traj_out.clear()
        for i in range(P):
            tb = traj_bufs[i]
            rec: dict[str, Any] = {}
            if capture_rank0 and knot_indices:
                rec["teacher_timesteps"] = tb["teacher_timesteps"]
                if tb["v_lats"]:
                    rec["traj_step_indices"] = tb["step_indices"]
                    rec["traj_t"] = tb["ts"]
                    rec["traj_video_latents"] = torch.cat(tb["v_lats"], dim=0)
                    rec["traj_audio_latents"] = torch.cat(tb["a_lats"], dim=0)
                if save_knot_velocities and tb["v_vels"]:
                    rec["traj_vel_step_indices"] = tb["vel_step_indices"]
                    rec["traj_vel_t"] = tb["vel_ts"]
                    rec["traj_video_velocities"] = torch.cat(tb["v_vels"], dim=0)
                    rec["traj_audio_velocities"] = torch.cat(tb["a_vels"], dim=0)
            traj_out.append(rec)

    stats = {
        "total_steps": steps,
        "steps_computed": steps,
        "steps_skipped_teacache": 0,
        "steps_cfg_dropped_b1": steps_cfg_dropped,
        "cfg_drop_t": cfg_drop_t,
        "prompt_batch_size": P,
        "mid_step_idx": mid_step_idx,
        "mid_t": round(mid_t_val, 5),
        "saved_knot_count": len(knot_indices),
        "saved_knot_velocities": bool(capture_rank0 and save_knot_velocities and knot_indices),
    }
    return latents, audio_latents, mid_vs, mid_as, mid_t_val, stats


def _sample_batch_distilled_cfg_free(
    *,
    base_model: torch.nn.Module,
    data_proxy: Any,
    base_lora_ctrl: Any,
    init_vs: list[torch.Tensor],
    init_as: list[torch.Tensor],
    txt_feats: list[torch.Tensor],
    steps: int,
    shift: float,
    solver: str,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float, dict[str, Any]]:
    """True CFG=1 (B=P, NO uncond pass!) phased Student rollout for F1 distilled Base DiT."""
    from inference.pipeline.preview_data_proxy import ModelInput
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler

    P = len(init_vs)
    latents = [v.clone() for v in init_vs]
    audio_latents = [a.clone() for a in init_as]
    _, _, video_t, video_h, video_w = latents[0].shape
    audio_t = audio_latents[0].shape[1]

    use_euler = (solver == "euler") or (solver == "auto" and steps <= 16)
    if use_euler:
        t_norms_list = [1.0 - k / float(steps) for k in range(steps)]
        t_next_list = [1.0 - (k + 1) / float(steps) for k in range(steps)]
        v_scheds = a_scheds = t_sched_list = None
    else:
        v_scheds = [FlowUniPCMultistepScheduler() for _ in range(P)]
        a_scheds = [FlowUniPCMultistepScheduler() for _ in range(P)]
        for i in range(P):
            v_scheds[i].set_timesteps(steps, device=device, shift=shift)
            a_scheds[i].set_timesteps(steps, device=device, shift=shift)
        t_sched_list = v_scheds[0].timesteps
        t_norms_list = [float(t.item()) / 1000.0 for t in t_sched_list]
        t_next_list = t_norms_list[1:] + [0.0]

    mid_step_idx = min(range(steps), key=lambda k: abs(t_norms_list[k] - 0.5))
    mid_t_val = float(t_norms_list[mid_step_idx])
    mid_vs: list[torch.Tensor] = [torch.empty(0) for _ in range(P)]
    mid_as: list[torch.Tensor] = [torch.empty(0) for _ in range(P)]

    txt_b_cond, txt_len_cond = _pad_txt_batch(txt_feats)
    aud_len_cond = torch.full((P,), audio_t, device=device, dtype=torch.int64)
    ref_a_cond = torch.zeros((P, 0, 64), device=device, dtype=torch.float32)
    ref_al_cond = torch.zeros((P,), device=device, dtype=torch.int64)
    ref_vl_cond = torch.zeros((P,), device=device, dtype=torch.int64)

    high_steps = 0
    low_steps = 0
    for idx in range(steps):
        if idx == mid_step_idx:
            for i in range(P):
                mid_vs[i] = latents[i].detach().clone()
                mid_as[i] = audio_latents[i].detach().clone()

        t_norm_s = float(t_norms_list[idx])
        if base_lora_ctrl is not None:
            if t_norm_s >= 0.5:
                base_lora_ctrl.set_mode("student_high")
                high_steps += 1
            else:
                base_lora_ctrl.set_mode("student_low")
                low_steps += 1

        x_v = torch.cat(latents, dim=0)
        x_a = torch.cat(audio_latents, dim=0)
        t_b = torch.full((P,), t_norm_s, device=device, dtype=torch.float32)
        ptv = t_b.view(P, 1, 1, 1, 1).expand(P, 1, video_t, video_h, video_w).clone()
        pta = t_b.view(P, 1, 1).expand(P, audio_t, 1).clone()
        mi = ModelInput(
            x_t=x_v,
            audio_x_t=x_a,
            audio_feat_len=aud_len_cond,
            txt_feat=txt_b_cond,
            txt_feat_len=txt_len_cond,
            t=t_b,
            per_token_video_t=ptv,
            per_token_audio_t=pta,
            ref_audio_feat=ref_a_cond,
            ref_audio_feat_len=ref_al_cond,
            ref_video_feat=torch.empty_like(x_v),
            ref_video_feat_len=ref_vl_cond,
            ref_image_feat=None,
            ref_image_feat_len=None,
            ref_image_special_token_embedding=None,
        )
        proc = data_proxy.process_input(mi)
        pred_v, pred_a = data_proxy.process_output(base_model(*proc))
        if use_euler:
            dt_k = t_norm_s - float(t_next_list[idx])
            for i in range(P):
                latents[i] = latents[i] - dt_k * pred_v[i : i + 1].float()
                audio_latents[i] = audio_latents[i] - dt_k * pred_a[i : i + 1].float()
        else:
            assert v_scheds is not None and a_scheds is not None and t_sched_list is not None
            t_cur = t_sched_list[idx]
            for i in range(P):
                if pred_v.numel() > 0:
                    latents[i] = v_scheds[i].step(pred_v[i : i + 1], t_cur, latents[i], return_dict=False)[0]
                if pred_a.numel() > 0:
                    audio_latents[i] = a_scheds[i].step(pred_a[i : i + 1], t_cur, audio_latents[i], return_dict=False)[0]

    stats = {
        "total_steps": steps,
        "steps_computed": steps,
        "cfg_free": True,
        "solver": "euler" if use_euler else "unipc",
        "student_high_steps": high_steps,
        "student_low_steps": low_steps,
        "prompt_batch_size": P,
        "mid_step_idx": mid_step_idx,
        "mid_t": round(mid_t_val, 5),
    }
    return latents, audio_latents, mid_vs, mid_as, mid_t_val, stats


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
    parser.add_argument("--slice", type=str, default="", help="Optional start:end prompt slice overriding --start-idx/--end-idx")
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
    parser.add_argument(
        "--save-trajectory-knots",
        type=int,
        default=0,
        help="Capture K intermediate ODE knots along the Teacher Base trajectory + Refiner midpoint (0 = mid only; 10 = community-grade rich traces at 0s GPU overhead)",
    )
    parser.add_argument(
        "--save-knot-velocities",
        action="store_true",
        help="Also save exact CFG-guided Teacher velocities v_cfg(t_k) at every captured ODE knot (including t=1.0)",
    )
    parser.add_argument("--skip-refiner", action="store_true")
    parser.add_argument("--skip-vae", action="store_true", help="Run Refiner and save refiner_video_latent without Stage 4 VAE/MP4")
    parser.add_argument("--refiner-every-n", type=int, default=1, help="Run Refiner on every Nth sample (e.g. 4 = 25%% W1-T7 pairs)")
    parser.add_argument("--prompt-batch-size", type=int, default=1, help="Pack P prompts per forward pass (B=2P CFG) when teacache=0")
    parser.add_argument("--base-lora-pt", type=Path, default=None, help="Optional F1 distilled Base LoRA checkpoint (.pt)")
    parser.add_argument("--base-lora-rank", type=int, default=128)
    parser.add_argument("--base-router-rank", type=int, default=32)
    parser.add_argument("--base-cfg-free", action="store_true", help="Run Base DiT at CFG=1 (batch=1 cond-only; auto on with --base-lora-pt)")
    parser.add_argument("--base-solver", choices=["auto", "euler", "unipc"], default="auto")
    parser.add_argument("--refiner-lora-pt", type=Path, default=None, help="Optional F1 distilled Refiner LoRA checkpoint (.pt)")
    parser.add_argument("--refiner-cfg-free", action="store_true", help="Run Refiner at CFG=1 (1-step direct or cond-only; auto on with --refiner-lora-pt)")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    if args.base_lora_pt is not None:
        os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"
        os.environ["MAGI2_MHC_BACKEND"] = "torch"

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
                "cfg_free": bool(args.base_cfg_free or args.base_lora_pt is not None),
                "base_solver": args.base_solver,
                "refiner_cfg_free": bool(args.refiner_cfg_free or args.refiner_lora_pt is not None),
            }
        ]

    # Load prompts slice
    if args.slice:
        parts = args.slice.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --slice {args.slice!r}; expected 'start:end'")
        if parts[0].strip():
            args.start_idx = int(parts[0].strip())
        if parts[1].strip():
            args.end_idx = int(parts[1].strip())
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
    base_lora_ctrl = None
    if args.base_lora_pt is not None:
        from f1.training.shared_base_lora import SharedBaseLoRAConfig, attach_shared_base_lora

        lora_cfg = SharedBaseLoRAConfig(
            student_rank=args.base_lora_rank,
            critic_rank=args.base_lora_rank,
            router_rank=args.base_router_rank,
            enable_grad_checkpointing=False,
        )
        base_lora_ctrl = attach_shared_base_lora(base_model, cfg=lora_cfg, install_autograd_patches=True)
        load_info = base_lora_ctrl.load_adapters_distributed(args.base_lora_pt)
        base_lora_ctrl.set_mode("student_high")
        if rank == 0:
            print(f"[f1-batch][Stage 2] Attached & loaded F1 Base LoRA {args.base_lora_pt}: {load_info}", flush=True)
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
    async_writer = _AsyncTraceWriter(max_pending=2) if rank == 0 else None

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
        p_bs = max(1, int(arm.get("prompt_batch_size", args.prompt_batch_size)))
        if tc_thresh > 0.0:
            p_bs = 1  # TeaCache tracks per-sample deltas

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

        # Build list of prompts needing Stage 2 (resume-safe, including --skip-refiner & --skip-vae!)
        pending_s2: list[tuple[int, dict[str, Any]]] = []
        for idx_e, e in enumerate(entries):
            sid = e["sample_id"]
            mp4_path = arm_dir / f"{sid}.mp4"
            lat_path = arm_dir / f"{sid}_latents.pt"
            base_lat_tmp = arm_dir / f"{sid}_base_latents.pt"
            want_refiner = (not args.skip_refiner) and (idx_e % max(1, args.refiner_every_n) == 0)

            skip_s2 = False
            if rank == 0:
                if (not want_refiner) and args.save_latents and lat_path.is_file():
                    skip_s2 = True
                elif args.skip_vae and args.save_latents and lat_path.is_file():
                    skip_s2 = True
                elif mp4_path.is_file() and (not args.save_latents or lat_path.is_file()):
                    skip_s2 = True
                elif base_lat_tmp.is_file():
                    skip_s2 = True
            skip_t = torch.tensor([1 if skip_s2 else 0], device=device, dtype=torch.int64)
            dist.broadcast(skip_t, src=0)
            if int(skip_t.item()) == 1:
                if rank == 0:
                    print(f"[f1-batch][Stage 2] Resume-skipping {arm_name}/{sid} (already cached)", flush=True)
                if want_refiner and not (args.skip_vae and lat_path.is_file()):
                    stage3_queue.append((arm, e, base_lat_tmp if base_lat_tmp.is_file() else lat_path))
            else:
                pending_s2.append((idx_e, e))

        # Execute Stage 2 in chunks of p_bs (P=1 for TeaCache/default, P=2+ for B=2P packed trace gen)
        for chunk_start in range(0, len(pending_s2), p_bs):
            batch_items = pending_s2[chunk_start : chunk_start + p_bs]
            cur_P = len(batch_items)

            ctx_gpus: list[torch.Tensor] = []
            init_vs_cpu: list[Optional[torch.Tensor]] = []
            init_as_cpu: list[Optional[torch.Tensor]] = []
            init_vs_gpu: list[torch.Tensor] = []
            init_as_gpu: list[torch.Tensor] = []

            for _, e in batch_items:
                sid = e["sample_id"]
                seed = int(e["seed"])
                ctx_gpus.append(
                    _broadcast_tensor(pos_embs_cpu.get(sid) if rank == 0 else None, device=device, dtype=dtype)
                )
                if rank == 0:
                    g = torch.Generator(device="cpu").manual_seed(seed)
                    iv = torch.randn(
                        (1, eval_cfg.z_dim, video_latent_length, latent_h, latent_w),
                        generator=g,
                        dtype=torch.float32,
                    )
                    ia = torch.randn(
                        (1, audio_latent_length, 64),
                        generator=g,
                        dtype=torch.float32,
                    )
                else:
                    iv, ia = None, None
                init_vs_cpu.append(iv)
                init_as_cpu.append(ia)
                init_vs_gpu.append(_broadcast_tensor(iv, device=device, dtype=torch.float32))
                init_as_gpu.append(_broadcast_tensor(ia, device=device, dtype=torch.float32))

            torch.cuda.reset_peak_memory_stats()
            dist.barrier()
            _sync()
            t0 = time.perf_counter()

            mid_vs: list[Optional[torch.Tensor]] = [None] * cur_P
            mid_as: list[Optional[torch.Tensor]] = [None] * cur_P
            mid_t_val: Optional[float] = None
            traj_extras: list[dict[str, Any]] = [{} for _ in range(cur_P)]

            if bool(arm.get("cfg_free", args.base_cfg_free or args.base_lora_pt is not None)):
                with torch.inference_mode():
                    base_vs, base_as, m_vs, m_as, mid_t_val, step_stats = _sample_batch_distilled_cfg_free(
                        base_model=base_model,
                        data_proxy=data_proxy,
                        base_lora_ctrl=base_lora_ctrl,
                        init_vs=init_vs_gpu,
                        init_as=init_as_gpu,
                        txt_feats=ctx_gpus,
                        steps=steps,
                        shift=float(eval_cfg.shift),
                        solver=str(arm.get("base_solver", args.base_solver)),
                        device=device,
                    )
                    mid_vs = list(m_vs)
                    mid_as = list(m_as)
            elif tc_thresh > 0.0:
                # Legacy TeaCache path (P=1)
                v_sched = FlowUniPCMultistepScheduler()
                a_sched = FlowUniPCMultistepScheduler()
                v_sched.set_timesteps(steps, device=device, shift=float(eval_cfg.shift))
                a_sched.set_timesteps(steps, device=device, shift=float(eval_cfg.shift))
                ref_audio = torch.zeros(1, 0, 64, dtype=torch.float32, device=device)
                sampler_input = SamplerInput(
                    video_t_list=v_sched.timesteps,
                    audio_t_list=a_sched.timesteps,
                    latent=init_vs_gpu[0],
                    audio_latent=init_as_gpu[0],
                    txt_feat=ctx_gpus[0],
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
                with torch.inference_mode():
                    bv, ba = sampler.sample(sampler_input)
                base_vs, base_as = [bv], [ba]
                step_stats = ctrl.stats()
            else:
                # Clean packed varlen path (P=1 -> B=2, P=2 -> B=4, etc.) + exact t~0.5 midpoint + optional multi-knot ODE capture
                with torch.inference_mode():
                    base_vs, base_as, m_vs, m_as, mid_t_val, step_stats = _sample_batch_packed(
                        base_model=base_model,
                        data_proxy=data_proxy,
                        sampler=sampler,
                        init_vs=init_vs_gpu,
                        init_as=init_as_gpu,
                        txt_feats=ctx_gpus,
                        null_txt_feat=context_null_gpu,
                        steps=steps,
                        shift=float(eval_cfg.shift),
                        cfg_config=cfg_config,
                        cfg_drop_t=cfg_drop_t,
                        device=device,
                        num_trajectory_knots=int(args.save_trajectory_knots) if args.save_latents else 0,
                        save_knot_velocities=bool(args.save_knot_velocities and args.save_latents),
                        capture_rank0=(rank == 0),
                        traj_out=traj_extras,
                    )
                    mid_vs = list(m_vs)
                    mid_as = list(m_as)

            _sync()
            dt_batch = time.perf_counter() - t0
            dt_per_sample = dt_batch / float(cur_P)
            peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

            for bi, (idx_e, e) in enumerate(batch_items):
                sid = e["sample_id"]
                seed = int(e["seed"])
                lat_path = arm_dir / f"{sid}_latents.pt"
                base_lat_tmp = arm_dir / f"{sid}_base_latents.pt"
                want_refiner = (not args.skip_refiner) and (idx_e % max(1, args.refiner_every_n) == 0)

                if rank == 0:
                    health = _compute_latent_health(base_vs[bi], base_as[bi])
                    payload: dict[str, Any] = {
                        "sample_id": sid,
                        "seed": seed,
                        "arm": arm_name,
                        "init_video_noise": init_vs_cpu[bi].to(torch.bfloat16) if args.save_latents and init_vs_cpu[bi] is not None else None,
                        "init_audio_noise": init_as_cpu[bi].to(torch.bfloat16) if args.save_latents and init_as_cpu[bi] is not None else None,
                        "video_latent": base_vs[bi].detach().cpu().to(torch.bfloat16),
                        "audio_latent": base_as[bi].detach().cpu().to(torch.bfloat16),
                        "latent_health": health,
                    }
                    if args.save_latents and mid_vs[bi] is not None and mid_as[bi] is not None and mid_t_val is not None:
                        payload["mid_t"] = float(mid_t_val)
                        payload["mid_video_latent"] = mid_vs[bi].detach().cpu().to(torch.bfloat16)
                        payload["mid_audio_latent"] = mid_as[bi].detach().cpu().to(torch.bfloat16)
                    if args.save_latents and traj_extras[bi]:
                        payload["traj_schema_version"] = 2
                        payload.update(traj_extras[bi])
                        payload["metadata"] = {
                            "raw_prompt_en": str(e.get("raw_prompt_en", e.get("raw_prompt_vision", ""))),
                            "raw_prompt_vision": str(e.get("raw_prompt_vision", "")),
                            "raw_prompt_audio": str(e.get("raw_prompt_audio", "")),
                            "source_dataset": str(e.get("source_dataset", e.get("source_benchmark", ""))),
                            "source_id": str(e.get("source_id", "")),
                            "category": str(e.get("category", "")),
                            "sub_tag": str(e.get("sub_tag", "")),
                            "director_format": str(e.get("director_format", "")),
                            "quality_score": float(e.get("quality_score", 0.0) or 0.0),
                            "teacher_steps": int(steps),
                            "teacher_shift": float(eval_cfg.shift),
                            "cfg_drop_t": float(cfg_drop_t),
                            "video_cfg": float(eval_cfg.video_txt_guidance_scale),
                            "audio_cfg": float(eval_cfg.audio_txt_guidance_scale),
                            "prompt_json": e.get("prompt_json", {}),
                        }

                    final_target = lat_path if (not want_refiner and args.save_latents) else base_lat_tmp
                    tmp_target = final_target.with_suffix(".tmp")
                    assert async_writer is not None
                    async_writer.submit(payload, tmp_target, final_target)

                    arm_rec["samples"][sid] = {
                        "T_base_dit_s": round(dt_per_sample, 3),
                        "T_base_batch_wall_s": round(dt_batch, 3),
                        "prompt_batch_size": cur_P,
                        "base_peak_gb": peak_gb,
                        "latent_health": health,
                        "sampler_stats": step_stats,
                    }
                    print(
                        f"[f1-batch][Stage 2] {arm_name}/{sid}: {dt_per_sample:.2f}s/trace "
                        f"(batch={cur_P} wall={dt_batch:.2f}s, {steps} steps, peak={peak_gb:.2f} GB) "
                        f"| health={health} | stats={step_stats}",
                        flush=True,
                    )
                    profile_path.write_text(
                        json.dumps(profile_records, indent=2) + "\n", encoding="utf-8"
                    )

                if want_refiner:
                    stage3_queue.append((arm, e, base_lat_tmp))
            dist.barrier()

    # Flush all async Stage 2 disk writes before Stage 3 reads any base_lat_tmp
    if async_writer is not None:
        t_flush0 = time.perf_counter()
        async_writer.flush()
        t_flush = time.perf_counter() - t_flush0
        if rank == 0:
            print(f"[f1-batch][Stage 2] Flushed async trace writes in {t_flush:.2f}s", flush=True)
    dist.barrier()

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
        if async_writer is not None:
            async_writer.close()
        if rank == 0:
            print("[f1-batch] Stage 2-only complete (no Stage 3 items queued).", flush=True)
        dist.destroy_process_group()
        return

    # =========================================================================
    # STAGE 3 + 4: Load Refiner (+ optional TurboVAED if not --skip-vae) ONCE
    # =========================================================================
    t_load_ref0 = time.perf_counter()
    refiner_model = _run_staggered(load_magi2_refiner, config, label="load_magi2_refiner")
    refiner_model.eval()
    refiner_model.to(device)
    if args.refiner_lora_pt is not None:
        from f1.training.refiner_lora import merge_refiner_lora_into_model

        n_merged = merge_refiner_lora_into_model(refiner_model, args.refiner_lora_pt, mode="student_low")
        if rank == 0:
            print(
                f"[f1-batch][Stage 3] Merged F1 Refiner LoRA ({n_merged} layers) from {args.refiner_lora_pt}",
                flush=True,
            )
    if args.skip_vae:
        turbo_vae = None
        audio_vae = None
    else:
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
            f"[f1-batch][Stage 3{' (latents-only)' if args.skip_vae else '+4'}] "
            f"Loaded Refiner{' + TurboVAED' if not args.skip_vae else ''} in {t_load_ref:.2f}s "
            f"({len(stage3_queue)} items queued)",
            flush=True,
        )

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
        if rank == 0:
            if args.skip_vae and args.save_latents and lat_path.is_file():
                done = 1
            elif mp4_path.is_file() and (not args.save_latents or lat_path.is_file()):
                done = 1
            else:
                done = 0
        else:
            done = 0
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

        # Deterministic refiner noise seed (reproducible for W1-T7 ODE matching!)
        refiner_seed = seed + 100000
        torch.manual_seed(refiner_seed)
        torch.cuda.manual_seed_all(refiner_seed)

        # Stage 3: Distilled CFG=1 (1-step direct or N-step cond-only) OR Upstream verbatim Refiner
        _sync()
        t_ref0 = time.perf_counter()
        ref_steps = int(arm.get("refiner_steps", 5))
        use_ref_cfg_free = bool(arm.get("refiner_cfg_free", args.refiner_cfg_free or args.refiner_lora_pt is not None))
        with torch.inference_mode():
            if use_ref_cfg_free:
                ref_lat_h = (
                    (refiner_height // eval_cfg.magi2_refiner_vae_stride[1] // eval_cfg.magi2_refiner_patch_size[1])
                    * eval_cfg.magi2_refiner_patch_size[1]
                )
                ref_lat_w = (
                    (refiner_width // eval_cfg.magi2_refiner_vae_stride[2] // eval_cfg.magi2_refiner_patch_size[2])
                    * eval_cfg.magi2_refiner_patch_size[2]
                )
                x_ref = F.interpolate(
                    base_v_gpu,
                    size=(base_v_gpu.shape[2] * 2 - 1, ref_lat_h, ref_lat_w),
                    mode="trilinear",
                    align_corners=True,
                )
                if eval_cfg.magi2_refiner_noise_value != 0:
                    noise_ref = torch.randn_like(x_ref, device=x_ref.device)
                    sigma_ref = refiner_sigmas.to(x_ref.device)[eval_cfg.magi2_refiner_noise_value]
                    x_ref = x_ref * sigma_ref + noise_ref * (1.0 - sigma_ref ** 2) ** 0.5
                empty_a = torch.zeros((1, 0, 64), dtype=torch.float32, device=device)
                if ref_steps == 1:
                    v_ref, _ = shim._forward_magi2_refiner(
                        latent_video=x_ref,
                        latent_audio=empty_a,
                        txt_feat=ctx_gpu,
                        ref_audio_feat=empty_a,
                    )
                    ref_v = x_ref - v_ref.float()
                else:
                    r_sched = FlowUniPCMultistepScheduler()
                    r_shift = eval_cfg.magi2_refiner_shift if eval_cfg.magi2_refiner_shift is not None else eval_cfg.shift
                    r_sched.set_timesteps(ref_steps, device=device, shift=r_shift)
                    for t_r in r_sched.timesteps:
                        v_ref, _ = shim._forward_magi2_refiner(
                            latent_video=x_ref,
                            latent_audio=empty_a,
                            txt_feat=ctx_gpu,
                            ref_audio_feat=empty_a,
                        )
                        x_ref = r_sched.step(v_ref, t_r, x_ref, return_dict=False)[0]
                    ref_v = x_ref
            else:
                ref_mid_capture: dict[str, Any] = {}
                orig_unipc_step = FlowUniPCMultistepScheduler.step
                capture_ref_mid = bool(args.save_latents and args.save_trajectory_knots > 0 and ref_steps >= 2 and rank == 0)
                if capture_ref_mid:
                    step_ctr = {"n": 0}
                    target_mid = ref_steps // 2

                    def _wrapped_ref_step(sched_self, model_output, timestep, sample, *s_args, **s_kwargs):
                        out = orig_unipc_step(sched_self, model_output, timestep, sample, *s_args, **s_kwargs)
                        idx_cur = step_ctr["n"]
                        step_ctr["n"] += 1
                        if idx_cur == target_mid:
                            t_sc = float(timestep.reshape(-1)[0].item()) if isinstance(timestep, torch.Tensor) else float(timestep)
                            ts_arr = getattr(sched_self, "timesteps", None)
                            if ts_arr is not None and (idx_cur + 1) < len(ts_arr):
                                t_next_sc = float(ts_arr[idx_cur + 1].item()) if isinstance(ts_arr[idx_cur + 1], torch.Tensor) else float(ts_arr[idx_cur + 1])
                            else:
                                t_next_sc = 0.0
                            lat_next = out[0] if isinstance(out, tuple) else out
                            ref_mid_capture["refiner_mid_step_idx"] = int(idx_cur)
                            ref_mid_capture["refiner_mid_input_t"] = round(t_sc / 1000.0, 6)
                            ref_mid_capture["refiner_mid_t"] = round(t_next_sc / 1000.0, 6)
                            ref_mid_capture["refiner_mid_video_latent"] = lat_next.detach().cpu().to(torch.bfloat16)
                        return out

                    FlowUniPCMultistepScheduler.step = _wrapped_ref_step  # type: ignore[method-assign]
                try:
                    ref_v, _ = shim.evaluate_magi2_refiner_with_latent(
                        context=ctx_gpu,
                        context_null=context_null_gpu,
                        latent_video=base_v_gpu,
                        latent_audio=base_a_gpu,
                        refiner_width=refiner_width,
                        refiner_height=refiner_height,
                        magi2_refiner_num_inference_steps=ref_steps,
                    )
                finally:
                    if capture_ref_mid:
                        FlowUniPCMultistepScheduler.step = orig_unipc_step  # type: ignore[method-assign]
        _sync()
        dt_ref = time.perf_counter() - t_ref0

        dt_vae = 0.0
        dt_mux = 0.0
        if not args.skip_vae:
            assert turbo_vae is not None
            _sync()
            t_vae0 = time.perf_counter()
            z_in = ref_v.squeeze(0).to(dtype) if rank == 0 else None
            if z_in is not None and z_in.dim() == 4:
                z_in = z_in.unsqueeze(0)
            video_np = s14.parallel_turbo_vae_decode_uint8(turbo_vae, z_in, device)
            _sync()
            dt_vae = time.perf_counter() - t_vae0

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

        if rank == 0:
            assert payload is not None
            if args.save_latents:
                payload["refiner_seed"] = refiner_seed
                payload["refiner_radius"] = ref_rad_str or "2,2,2"
                payload["refiner_video_latent"] = ref_v.detach().cpu().to(torch.bfloat16)
                if not use_ref_cfg_free and ref_mid_capture:
                    payload.update(ref_mid_capture)
                assert async_writer is not None
                async_writer.submit(payload, lat_path.with_suffix(".tmp"), lat_path, unlink_path=base_lat_path)
            elif base_lat_path.is_file():
                base_lat_path.unlink()

            srec = profile_records["arms"][arm_name]["samples"].setdefault(sid, {})
            srec["T_refiner_s"] = round(dt_ref, 3)
            srec["T_vae_parallel_s"] = round(dt_vae, 3)
            srec["T_audio_save_mux_s"] = round(dt_mux, 3)
            srec["T_total_warm_est_s"] = round(
                srec.get("T_base_dit_s", 0.0) + dt_ref + dt_vae + dt_mux + 0.39, 3
            )
            print(
                f"[f1-batch][Stage 3{' (latents-only)' if args.skip_vae else '+4'}] {arm_name}/{sid}: "
                f"refiner={dt_ref:.2f}s, vae_8gpu={dt_vae:.2f}s, mux={dt_mux:.2f}s",
                flush=True,
            )
            profile_path.write_text(
                json.dumps(profile_records, indent=2) + "\n", encoding="utf-8"
            )
        dist.barrier()

    if async_writer is not None:
        async_writer.close()
    if rank == 0:
        print(f"[f1-batch] ALL DONE! Profile saved to {profile_path}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
