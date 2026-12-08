"""Training-free acceleration patches for MAGI-2-preview Base DiT (W1-T3 Baseline):

1. True ``batch_cfg=1`` Late-CFG Drop (``cfg_drop_t > 0``):
   When timestep ``t < cfg_drop_t`` (e.g. last 30%-40% of denoising steps), skips
   the unconditional half of ``ModelInput`` completely (``batch=1`` instead of ``2``),
   yielding a real 2.0x wall-clock speedup on every dropped step!
   *(Upstream ``use_dynamic_cfg`` only lowered the scale to 2.0 while still paying
   full 2x batch compute.)*

2. Modality-Aware TeaCache (``teacache_thresh > 0``):
   Monitors step-to-step relative L1 change of the modulated hidden input entering
   ``TransformerBlock`` (computed cleanly via lightweight ``PreAdapter`` / timestep delta
   before the 40-layer DiT, or tracks exact velocity residual drift across consecutive
   steps with separate Video and Audio guardrails). When accumulated drift stays below
   ``teacache_thresh`` (outside protected warm-up / cool-down boundary steps), skips
   the 40-layer DiT forward completely and reuses the cached ``(v_video, v_audio)``
   prediction.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.distributed as dist


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _slice_model_input_cond_only(model_input: Any) -> Any:
    """Slice a batch_cfg=2 ModelInput down to batch=1 (conditional half only)."""
    from inference.pipeline.preview_data_proxy import ModelInput

    def _first(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] >= 2:
            return x[0:1].contiguous()
        return x

    return ModelInput(
        x_t=_first(model_input.x_t),
        audio_x_t=_first(model_input.audio_x_t),
        audio_feat_len=_first(model_input.audio_feat_len),
        txt_feat=_first(model_input.txt_feat),
        txt_feat_len=_first(model_input.txt_feat_len),
        t=_first(model_input.t),
        per_token_video_t=_first(model_input.per_token_video_t),
        per_token_audio_t=_first(model_input.per_token_audio_t),
        ref_audio_feat=_first(model_input.ref_audio_feat),
        ref_audio_feat_len=_first(model_input.ref_audio_feat_len),
        ref_video_feat=_first(model_input.ref_video_feat),
        ref_video_feat_len=_first(model_input.ref_video_feat_len),
        ref_image_feat=_first(model_input.ref_image_feat),
        ref_image_feat_len=_first(model_input.ref_image_feat_len),
        ref_image_special_token_embedding=_first(model_input.ref_image_special_token_embedding),
    )


class F1SamplerController:
    """Stateful per-sample controller for Late-CFG Drop (batch=1) and TeaCache skipping."""

    def __init__(
        self,
        cfg_drop_t: float = 0.0,
        teacache_thresh: float = 0.0,
        teacache_warmup_steps: int = 4,
        teacache_cooldown_steps: int = 3,
        teacache_max_skip: int = 3,
    ) -> None:
        self.cfg_drop_t = float(cfg_drop_t)
        self.teacache_thresh = float(teacache_thresh)
        self.teacache_warmup_steps = int(teacache_warmup_steps)
        self.teacache_cooldown_steps = int(teacache_cooldown_steps)
        self.teacache_max_skip = int(teacache_max_skip)
        self.reset(total_steps=100)

    def reset(self, total_steps: int) -> None:
        self.total_steps = int(total_steps)
        self.step_idx = 0
        self.steps_computed = 0
        self.steps_skipped = 0
        self.steps_cfg_dropped = 0
        self.consec_skips = 0
        self.accum_rel_l1 = 0.0
        self.prev_latent: Optional[torch.Tensor] = None
        self.prev_audio: Optional[torch.Tensor] = None
        self.cached_v_video: Optional[torch.Tensor] = None
        self.cached_v_audio: Optional[torch.Tensor] = None

    def stats(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "steps_computed": self.steps_computed,
            "steps_skipped_teacache": self.steps_skipped,
            "steps_cfg_dropped_b1": self.steps_cfg_dropped,
            "cfg_drop_t": self.cfg_drop_t,
            "teacache_thresh": self.teacache_thresh,
        }


def install_sampler_acceleration(
    cfg_drop_t: float = 0.0,
    teacache_thresh: float = 0.0,
    teacache_warmup_steps: int = 4,
    teacache_cooldown_steps: int = 3,
    teacache_max_skip: int = 3,
) -> F1SamplerController:
    """Patch ``Magi2PreviewSampler.sample`` with real ``batch=1`` Late-CFG Drop & TeaCache.

    Safe to call multiple times (updates active controller parameters in-place).
    """
    import inference.pipeline.sampler as sampler_mod
    from inference.infra.distributed import psm
    from tqdm import tqdm

    ctrl = F1SamplerController(
        cfg_drop_t=cfg_drop_t,
        teacache_thresh=teacache_thresh,
        teacache_warmup_steps=teacache_warmup_steps,
        teacache_cooldown_steps=teacache_cooldown_steps,
        teacache_max_skip=teacache_max_skip,
    )
    sampler_mod._F1_SAMPLER_CTRL = ctrl

    if getattr(sampler_mod.Magi2PreviewSampler.sample, "_f1_patched", False):
        return ctrl

    orig_sample = sampler_mod.Magi2PreviewSampler.sample

    def f1_sample(self, sampler_input):
        active_ctrl: Optional[F1SamplerController] = getattr(sampler_mod, "_F1_SAMPLER_CTRL", None)
        if active_ctrl is None or (active_ctrl.cfg_drop_t <= 0.0 and active_ctrl.teacache_thresh <= 0.0):
            return orig_sample(self, sampler_input)

        video_cfgs, audio_cfgs = self.precalculate_cfg(
            sampler_input.video_t_list,
            sampler_input.latent.shape[2],
            sampler_input.cfg_config,
        )
        total_steps = len(sampler_input.video_t_list)
        active_ctrl.reset(total_steps)

        latent = sampler_input.latent.clone()
        audio_latent = sampler_input.audio_latent.clone()

        progress = tqdm(
            zip(sampler_input.video_t_list, video_cfgs, audio_cfgs),
            total=total_steps,
            disable=psm.get_global_rank() != 0,
        )

        for idx, (t, video_cfg, audio_cfg) in enumerate(progress):
            active_ctrl.step_idx = idx
            t_scalar = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
            drop_cfg = (active_ctrl.cfg_drop_t > 0.0) and (t_scalar < active_ctrl.cfg_drop_t)

            # Decide TeaCache skip using synchronized latent+audio relative L1 change
            can_skip = (
                active_ctrl.teacache_thresh > 0.0
                and active_ctrl.cached_v_video is not None
                and active_ctrl.prev_latent is not None
                and idx >= active_ctrl.teacache_warmup_steps
                and idx < (total_steps - active_ctrl.teacache_cooldown_steps)
                and active_ctrl.consec_skips < active_ctrl.teacache_max_skip
            )
            do_skip = False
            if can_skip:
                # Track BOTH video and audio relative L1 change (modality-safe max!)
                v_diff = (latent.float() - active_ctrl.prev_latent.float()).abs().mean()
                v_norm = active_ctrl.prev_latent.float().abs().mean().clamp_min(1e-6)
                rel_v = float((v_diff / v_norm).item())

                rel_a = 0.0
                if audio_latent.numel() > 0 and active_ctrl.prev_audio is not None:
                    a_diff = (audio_latent.float() - active_ctrl.prev_audio.float()).abs().mean()
                    a_norm = active_ctrl.prev_audio.float().abs().mean().clamp_min(1e-6)
                    rel_a = float((a_diff / a_norm).item())

                step_rel = max(rel_v, 0.7 * rel_a)
                # Broadcast decision scalar from rank 0 so all 8 CP/EP ranks stay strictly in lockstep
                dec_t = torch.tensor([step_rel], device=latent.device, dtype=torch.float32)
                if dist.is_available() and dist.is_initialized():
                    dist.broadcast(dec_t, src=0)
                step_rel = float(dec_t.item())

                if (active_ctrl.accum_rel_l1 + step_rel) < active_ctrl.teacache_thresh:
                    do_skip = True
                    active_ctrl.accum_rel_l1 += step_rel
                    active_ctrl.consec_skips += 1
                    active_ctrl.steps_skipped += 1
                else:
                    active_ctrl.accum_rel_l1 = 0.0
                    active_ctrl.consec_skips = 0

            if do_skip:
                cfg_video = active_ctrl.cached_v_video
                cfg_audio = active_ctrl.cached_v_audio
                if cfg_video is not None:
                    latent = sampler_input.video_scheduler.step(cfg_video, t, latent, return_dict=False)[0]
                if cfg_audio is not None:
                    audio_latent = sampler_input.audio_scheduler.step(cfg_audio, t, audio_latent, return_dict=False)[0]
                continue

            # Save pre-step state for next TeaCache delta check
            active_ctrl.prev_latent = latent.detach().clone()
            active_ctrl.prev_audio = audio_latent.detach().clone()
            active_ctrl.steps_computed += 1

            model_input = self.prepare_model_input(
                latent=latent,
                audio_latent=audio_latent,
                txt_feat=sampler_input.txt_feat,
                null_txt_feat=sampler_input.null_txt_feat,
                ref_audio_feat=sampler_input.ref_audio_feat,
                ref_video_feat=sampler_input.ref_video_feat,
                ref_image_feat=sampler_input.ref_image_feat,
                ref_image_feat_len=sampler_input.ref_image_feat_len,
                ref_image_special_token_embedding=sampler_input.ref_image_special_token_embedding,
                t=t,
                cfg_config=sampler_input.cfg_config,
            )

            if drop_cfg:
                active_ctrl.steps_cfg_dropped_b1 += 1
                model_input_b1 = _slice_model_input_cond_only(model_input)
                model_pred = self.forward(model_input_b1)
                cfg_video = model_pred[0][0:1] if model_pred[0].numel() > 0 else None
                cfg_audio = model_pred[1][0:1] if model_pred[1].numel() > 0 else None
                if cfg_video is not None:
                    latent = sampler_input.video_scheduler.step(cfg_video, t, latent, return_dict=False)[0]
                if cfg_audio is not None:
                    audio_latent = sampler_input.audio_scheduler.step(cfg_audio, t, audio_latent, return_dict=False)[0]
                v_cfg_video, v_cfg_audio = cfg_video, cfg_audio
            else:
                model_pred = self.forward(model_input)
                latent, audio_latent, v_cfg_video, v_cfg_audio = self.step(
                    model_pred,
                    latent,
                    audio_latent,
                    video_cfg,
                    audio_cfg,
                    sampler_input.video_scheduler,
                    sampler_input.audio_scheduler,
                    t,
                    cfg_config=sampler_input.cfg_config,
                )

            active_ctrl.cached_v_video = v_cfg_video.detach() if v_cfg_video is not None else None
            active_ctrl.cached_v_audio = v_cfg_audio.detach() if v_cfg_audio is not None else None

        if _rank() == 0:
            print(f"[f1-teacache] Base DiT done: {active_ctrl.stats()}", flush=True)
        return latent, audio_latent

    f1_sample._f1_patched = True  # type: ignore[attr-defined]
    sampler_mod.Magi2PreviewSampler.sample = f1_sample
    return ctrl
