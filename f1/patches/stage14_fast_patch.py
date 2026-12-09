"""Stage 0.5 lossless acceleration patches for F1 (MAGI-2-preview on Perlmutter A100).

Non-invasive runtime hooks (zero edits to upstream ``MAGI-2-preview/``):

1. Stage 1 (Text Encoder ``Qwen3.5-27B`` — 198.7 s -> ~2-4 s):
   - Uses pure-Triton ``flash-linear-attention`` (``fla``) GatedDeltaNet kernels
     loaded via ``PYTHONPATH`` overlay (``$PSCRATCH/f1/py_overlay_venv/...``).
   - Disk + in-memory cache for ``Magi2InferenceEngine.get_null_feature()`` keyed by
     ``(txt_model_path, skip_layer, sha256(negative_prompt))``, eliminating both the
     redundant 96.5 s null forward pass and the redundant 52 GB CPU<->GPU roundtrip.
   - Controlled via ``F1_CACHE_NULL_EMB=1`` (default ON) and ``F1_CACHE_DIR``.

2. Stage 4 (``TurboVAED`` 1080p decode — 592 s cold / 152 s warm -> ~10-25 s):
   - Eager cuDNN execution (``F1_TURBO_VAE_EAGER=1``, default ON): bypasses
     ``@magi_compile`` on ``TurboVAED.decode`` (which spent ~440 s at 0% GPU util
     tracing the 9-iteration sliding-window loop on Job 62821294).
   - Bit-exact multi-GPU temporal chunk parallelism (``F1_TURBO_VAE_PARALLEL=1``,
     default ON): ``TurboVAED._sliding_window_decode`` splits 63 latent frames into
     9 mathematically independent overlapping windows (``first_chunk_size=7, step=7``).
     Broadcasts the 46 MB latent tensor, decodes assigned windows in parallel across
     all ranks (1-2 windows/GPU on 8 GPUs, 2-3 windows/GPU on 4 GPUs), converts each
     chunk directly to uint8 RGB on GPU, and gathers chunks onto rank 0 in exact order.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def _null_cache_path(
    cache_dir: Path,
    model_path: str,
    negative_prompt: str,
    dtype: torch.dtype,
    skip_layer: int = 2,
) -> Path:
    key = f"{os.path.realpath(model_path)}|{dtype}|skip{int(skip_layer)}|{negative_prompt}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"null_text_emb_skip{int(skip_layer)}_{digest}.pt"


def _compute_window_specs(
    num_frames: int,
    first_chunk_size: int,
    step: int,
    temporal_compression_ratio: int,
) -> tuple[int, list[tuple[int, int, bool, int, int]]]:
    """Return ``(num_padding_frames, [(left, right, is_first, trim_l, trim_r), ...])``.

    Matches ``TurboVAED._sliding_window_decode`` window boundaries and overlap
    trimming identically.
    """
    num_overlap = 1 * temporal_compression_ratio
    num_padding_frames = 0
    if num_frames < first_chunk_size:
        num_padding_frames = first_chunk_size - num_frames
    elif (num_frames - first_chunk_size) % step != 0:
        num_padding_frames = step - (num_frames - first_chunk_size) % step

    padded_frames = num_frames + num_padding_frames
    specs: list[tuple[int, int, bool, int, int]] = []
    if padded_frames == first_chunk_size:
        specs.append((0, first_chunk_size, True, 0, 0))
    else:
        specs.append((0, first_chunk_size + 1, True, 0, num_overlap))
        for i in range(first_chunk_size, padded_frames, step):
            is_last = i + step == padded_frames
            left = i - 1
            right = i + step + 1 if not is_last else i + step
            trim_l = num_overlap
            trim_r = 0 if is_last else num_overlap
            specs.append((left, right, False, trim_l, trim_r))
    return num_padding_frames, specs


def _decode_chunk_to_uint8(
    turbo_vae: Any,
    z_scaled: torch.Tensor,
    left: int,
    right: int,
    is_first: bool,
    trim_l: int,
    trim_r: int,
) -> torch.Tensor:
    """Decode one independent temporal window to contiguous ``(T_out, H, W, 3)`` uint8 on GPU."""
    out = turbo_vae.decoder(z_scaled[:, :, left:right, :, :], is_first_chunk=is_first)
    if trim_l > 0 and trim_r > 0:
        out = out[:, :, trim_l:-trim_r]
    elif trim_l > 0:
        out = out[:, :, trim_l:]
    elif trim_r > 0:
        out = out[:, :, :-trim_r]
    # Exact match to upstream: decoded.float().mul(0.5).add(0.5).clamp(0, 1).permute(0,2,3,4,1).mul(255).astype(uint8)
    rgb = out.float().mul_(0.5).add_(0.5).clamp_(0.0, 1.0).mul_(255.0)
    rgb_u8 = rgb[0].permute(1, 2, 3, 0).contiguous().to(torch.uint8)
    return rgb_u8


def parallel_turbo_vae_decode_uint8(
    turbo_vae: Any,
    z: Optional[torch.Tensor],
    device: torch.device,
    process_group: Any = None,
) -> Optional[np.ndarray]:
    """Bit-exact distributed temporal-chunk decode of ``TurboVAED`` across ranks.

    Args:
        turbo_vae: Loaded ``TurboVAED`` instance on ``device`` (all participating ranks).
        z: Input latent ``(1, 48, T_lat, H_lat, W_lat)`` on rank 0 (other ranks may pass None
           or their own copy; rank 0 broadcasts shape & tensor).
        device: Local CUDA device.
        process_group: Optional ``torch.distributed`` group (defaults to WORLD).

    Returns:
        On rank 0: ``np.ndarray`` of shape ``(T_pix, H_pix, W_pix, 3)`` ``uint8``;
        on non-zero ranks: ``None``.
    """
    use_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(process_group) if use_dist else 0
    world = dist.get_world_size(process_group) if use_dist else 1

    if use_dist and world > 1:
        meta = torch.zeros(5, dtype=torch.int64, device=device)
        if rank == 0:
            assert z is not None
            z = z.to(device=device, dtype=next(turbo_vae.parameters()).dtype).contiguous()
            meta[:] = torch.tensor(list(z.shape), dtype=torch.int64, device=device)
        dist.broadcast(meta, src=0, group=process_group)
        shape = tuple(int(x) for x in meta.tolist())
        if rank != 0:
            z = torch.empty(shape, dtype=next(turbo_vae.parameters()).dtype, device=device)
        dist.broadcast(z, src=0, group=process_group)
    else:
        assert z is not None
        z = z.to(device=device, dtype=next(turbo_vae.parameters()).dtype).contiguous()

    # Apply exact upstream latent rescaling
    z_dtype = z.dtype
    scale0 = turbo_vae.scale[0].to(device=device)
    scale1 = turbo_vae.scale[1].to(device=device)
    z_scaled = (z / scale1.view(1, turbo_vae.z_dim, 1, 1, 1) + scale0.view(1, turbo_vae.z_dim, 1, 1, 1)).to(z_dtype)

    _, _, num_frames, _, _ = z_scaled.shape
    num_padding_frames, specs = _compute_window_specs(
        num_frames=num_frames,
        first_chunk_size=turbo_vae.first_chunk_size,
        step=turbo_vae.step_size,
        temporal_compression_ratio=turbo_vae.temporal_compression_ratio,
    )
    if num_padding_frames > 0:
        z_scaled = torch.cat(
            [z_scaled, z_scaled[:, :, -1:].repeat(1, 1, num_padding_frames, 1, 1)], dim=2
        )

    # Decode only chunks assigned to this rank
    local_chunks: dict[int, torch.Tensor] = {}
    with torch.inference_mode():
        for idx, (left, right, is_first, trim_l, trim_r) in enumerate(specs):
            if idx % world == rank:
                local_chunks[idx] = _decode_chunk_to_uint8(
                    turbo_vae, z_scaled, left, right, is_first, trim_l, trim_r
                )

    del z_scaled

    if not use_dist or world == 1:
        ordered = [local_chunks[i].cpu() for i in range(len(specs))]
    else:
        ordered_cpu: list[Optional[torch.Tensor]] = [None] * len(specs)
        # First broadcast chunk spatial dims from chunk 0 on rank 0
        if rank == 0:
            c0 = local_chunks[0]
            h_pix, w_pix = int(c0.shape[1]), int(c0.shape[2])
            hw = torch.tensor([h_pix, w_pix], dtype=torch.int64, device=device)
        else:
            hw = torch.zeros(2, dtype=torch.int64, device=device)
        dist.broadcast(hw, src=0, group=process_group)
        h_pix, w_pix = int(hw[0].item()), int(hw[1].item())

        for idx, (left, right, is_first, trim_l, trim_r) in enumerate(specs):
            owner = idx % world
            if owner == 0:
                if rank == 0:
                    ordered_cpu[idx] = local_chunks.pop(idx).cpu()
            else:
                # Expected temporal frames for this chunk:
                # first chunk produces (first_chunk_size - 1)*t_ratio + 1 frames (minus trim_r),
                # non-first chunks produce (right - left)*t_ratio - trim_l - trim_r frames?
                # Exchange exact 1-int frame count to be 100% immune to causal/non-causal rounding.
                if rank == owner:
                    chunk_gpu = local_chunks.pop(idx)
                    t_cnt = torch.tensor([chunk_gpu.shape[0]], dtype=torch.int64, device=device)
                    dist.send(t_cnt, dst=0, group=process_group)
                    dist.send(chunk_gpu, dst=0, group=process_group)
                    del chunk_gpu
                elif rank == 0:
                    t_cnt = torch.zeros(1, dtype=torch.int64, device=device)
                    dist.recv(t_cnt, src=owner, group=process_group)
                    recv_buf = torch.empty(
                        (int(t_cnt.item()), h_pix, w_pix, 3), dtype=torch.uint8, device=device
                    )
                    dist.recv(recv_buf, src=owner, group=process_group)
                    ordered_cpu[idx] = recv_buf.cpu()
                    del recv_buf
        dist.barrier(group=process_group)
        if rank != 0:
            return None
        ordered = [c for c in ordered_cpu if c is not None]

    full_video = torch.cat(ordered, dim=0)
    del ordered
    if num_padding_frames > 0:
        trim_pad = num_padding_frames * turbo_vae.temporal_compression_ratio
        full_video = full_video[:-trim_pad]
    return full_video.numpy()


def _ensure_qwen35_fla_fast_path() -> dict[str, Any]:
    """Ensure ``transformers.models.qwen3_5.modeling_qwen3_5`` binds Triton ``fla`` kernels."""
    status: dict[str, Any] = {"fla_available": False, "bound": False, "error": None}
    try:
        import fla
        from fla.modules import FusedRMSNormGated
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        import transformers.models.qwen3_5.modeling_qwen3_5 as qm

        status["fla_available"] = True
        status["fla_version"] = getattr(fla, "__version__", "unknown")
        if qm.chunk_gated_delta_rule is None:
            qm.chunk_gated_delta_rule = chunk_gated_delta_rule
        if qm.fused_recurrent_gated_delta_rule is None:
            qm.fused_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
        if getattr(qm, "FusedRMSNormGated", None) is None:
            qm.FusedRMSNormGated = FusedRMSNormGated
        status["bound"] = (qm.chunk_gated_delta_rule is not None)
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def apply_stage14_fast_patches() -> dict[str, Any]:
    """Install Stage 1 (fla + null_emb cache) and Stage 4 (eager + parallel TurboVAED) hooks."""
    import inference.model.turbo_vaed as tv_mod
    import inference.pipeline.inference_engine as ie_mod

    enable_fla = _env_bool("F1_ENABLE_FLA", True)
    cache_null = _env_bool("F1_CACHE_NULL_EMB", True)
    vae_eager = _env_bool("F1_TURBO_VAE_EAGER", True)
    vae_parallel = _env_bool("F1_TURBO_VAE_PARALLEL", True)
    cache_dir = Path(os.environ.get("F1_CACHE_DIR", os.path.join(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")), "cache")))

    fla_status = _ensure_qwen35_fla_fast_path() if enable_fla else {"enabled": False}

    info: dict[str, Any] = {
        "fla": fla_status,
        "cache_null_emb": cache_null,
        "turbo_vae_eager": vae_eager,
        "turbo_vae_parallel": vae_parallel,
        "cache_dir": str(cache_dir),
    }

    # --- 1. Stage 1: Disk + memory cache for static negative prompt embedding ---
    if cache_null and not getattr(ie_mod.Magi2InferenceEngine.get_null_feature, "_f1_cached", False):
        orig_get_null = ie_mod.Magi2InferenceEngine.get_null_feature

        def cached_get_null_feature(self):
            if not self.use_negative_prompt:
                return orig_get_null(self)

            mem_cached = getattr(self, "_f1_null_feature_mem", None)
            if mem_cached is not None:
                return mem_cached.to(device=self.device, dtype=self.dtype)

            skip_layer = getattr(getattr(ie_mod, "_text_encoder_cache", None), "skip_layer", 2)
            cache_file = _null_cache_path(
                cache_dir, self.txt_model_path, self.negative_prompt, self.dtype, skip_layer=skip_layer
            )
            is_src = self.text_embedding_broadcaster.is_src_rank
            if is_src and cache_file.exists():
                emb = torch.load(cache_file, map_location="cpu", weights_only=True).to(
                    device=self.device, dtype=self.dtype
                )
                out = self.text_embedding_broadcaster.broadcast(emb)
                self._f1_null_feature_mem = out.detach().cpu()
                if _rank() == 0:
                    print(
                        f"[f1-patch] Stage 1 null_emb cache HIT: {cache_file} shape={tuple(out.shape)}",
                        flush=True,
                    )
                return out

            out = orig_get_null(self)
            self._f1_null_feature_mem = out.detach().cpu()
            if is_src:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp = cache_file.with_suffix(".tmp")
                    torch.save(self._f1_null_feature_mem, tmp)
                    os.replace(tmp, cache_file)
                    if _rank() == 0:
                        print(f"[f1-patch] Stage 1 null_emb cached to {cache_file}", flush=True)
                except Exception as exc:
                    print(f"[f1-patch] WARN failed saving null_emb cache: {exc}", flush=True)
            return out

        cached_get_null_feature._f1_cached = True  # type: ignore[attr-defined]
        ie_mod.Magi2InferenceEngine.get_null_feature = cached_get_null_feature

    # --- 2. Stage 4a: Eager cuDNN TurboVAED (bypass 440s @magi_compile JIT) ---
    if vae_eager and not getattr(tv_mod.TurboVAED.decode, "_f1_eager", False):
        def eager_decode(self, z: torch.Tensor, output_offload: bool = False):
            return self._sliding_window_decode(z, output_offload=output_offload)

        eager_decode._f1_eager = True  # type: ignore[attr-defined]
        tv_mod.TurboVAED.decode = eager_decode

    # --- 3. Stage 4b: Bit-exact multi-GPU chunk-parallel TurboVAED in decode_video ---
    if vae_parallel and not getattr(ie_mod.Magi2InferenceEngine.decode_video, "_f1_parallel", False):
        orig_decode_video = ie_mod.Magi2InferenceEngine.decode_video

        def parallel_decode_video(self, latent: torch.Tensor):
            if not getattr(self.config, "use_turbo_vae", False) or _world_size() <= 1:
                return orig_decode_video(self, latent)

            from inference.common.offload_utils import OffloadUtils
            from inference.model.turbo_vaed import get_turbo_vaed

            # Lazily materialize lightweight 1.8 GB TurboVAED on non-rank-0 GPUs
            if not hasattr(self, "turbo_vae") or self.turbo_vae is None:
                self.turbo_vae = get_turbo_vaed(
                    self.config.student_config,
                    self.config.student_ckpt,
                    self.device,
                    weight_dtype=self.dtype,
                )
                OffloadUtils.setup(self.turbo_vae, self._vae_mode, self.device)

            OffloadUtils.maybe_load(self.turbo_vae, self._vae_mode, self.device)
            z = latent.squeeze(0).to(self.dtype) if _rank() == 0 else None
            if z is not None and z.dim() == 4:
                z = z.unsqueeze(0)

            video_np = parallel_turbo_vae_decode_uint8(self.turbo_vae, z, self.device)
            OffloadUtils.maybe_offload(self.turbo_vae, self._vae_mode)
            if video_np is None:
                return None
            return [video_np]

        parallel_decode_video._f1_parallel = True  # type: ignore[attr-defined]
        ie_mod.Magi2InferenceEngine.decode_video = parallel_decode_video

    if _rank() == 0:
        print(f"[f1-patch] Stage 1/4 fast patches active: {info}", flush=True)
    return info
