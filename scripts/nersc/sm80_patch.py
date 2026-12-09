# Copyright (c) 2026 — A100 (sm_80) drop-in compatibility patch for MAGI-2-preview.
"""Drop-in A100 (sm_80) monkey-patches for MAGI-2-preview inference on Perlmutter.

Patches two Hopper-only (sm_90) paths without modifying upstream repo files:
1. Stage 2 Preview (`inference.model.magi2_preview`):
   Routes `_fa3_varlen_func_with_sink_inference` and `fa3_func_with_sink` to
   `magi_attn_extensions.fa2_interface_with_sink` (`flash_attn_2_cuda` has 84
   native sm_80 cubins; `correct_attn_out_lse_with_sink_compiled` is pure
   PyTorch `@torch.compile`) with `softcap=max(0.0, float(softcap))`.
2. Stage 3 1080p Refiner (`inference.model.magi2_refiner` +
   `inference.pipeline.refiner_data_proxy`):
   - Skips the ~400k-pair `BlockGridLocalAttn.build_ranges()` allocation on
     non-Hopper GPUs and instead builds an exact PyTorch 2.9
     `torch.nn.attention.flex_attention.BlockMask` via `BlockMask.from_kv_blocks`
     in O(M^2) tile time (M = ceil(S / 128) ~ 4020 at 1080p, <10 ms on GPU,
     avoiding `create_block_mask`'s O(S^2) = 264B element scan).
   - Replaces `_custom_flex_flash_attn_func` (whose upstream fallback is an
     O(R*B) Python loop over ~400k FA2 calls per layer) with compiled
     `torch.nn.attention.flex_attention` (fused Triton FlashAttention on sm_80,
     native GQA 4:1 support, exact token-level masking for 112-token boundary
     blocks when T % 8 != 0).

Usage:
    from sm80_patch import apply_sm80_patches
    apply_sm80_patches()  # call before constructing Magi2Pipeline
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention


_PATCHED = False
_BLOCK_SIZE = 128

# Cache of built BlockMask objects keyed by geometry tuple.
# Keeping identical BlockMask (and mask_mod closure) instances across steps and
# layers ensures Dynamo compiles flex_attention only once per unique sequence
# length (twice total for a 1080p clip: cond and uncond).
_BLOCK_MASK_CACHE: dict[tuple, BlockMask] = {}

# Active BlockMask for the current refiner forward pass (indexed by (seq_len, need_q_blocks)
# so inference and training masks resolve unambiguously).
_ACTIVE_BLOCK_MASKS_BY_SEQLEN: dict[tuple[int, bool], BlockMask] = {}

# Compiled flex_attention kernel (lazily initialized on first call).
_COMPILED_FLEX_ATTENTION = None


def _is_sm80_or_older() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major < 9


def _should_apply(force: bool = False) -> bool:
    if force or os.environ.get("MAGI2_FORCE_SM80_PATCH", "0") == "1":
        return True
    return _is_sm80_or_older()


def _get_compiled_flex_attention():
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        # Bump Dynamo cache limit defensively in case a multi-sample batch uses
        # several distinct prompt lengths.
        try:
            import torch._dynamo as _dynamo

            if _dynamo.config.cache_size_limit < 256:
                _dynamo.config.cache_size_limit = 256
        except Exception:
            pass
        # IMPORTANT: flex_attention MUST run compiled so Inductor emits the
        # fused block-sparse Triton FlashAttention kernel instead of
        # materializing an O(S^2) attention matrix.
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTENTION


def _dense_to_ordered(dense_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert (1, 1, M, M) bool tile mask to BlockMask (num_blocks, indices)."""
    num_blocks = dense_mask.to(dtype=torch.int32).sum(dim=-1, dtype=torch.int32).contiguous()
    # argsort on int8 saves bandwidth; descending=True, stable=True puts active
    # block indices first in ascending order.
    indices = (
        torch.argsort(dense_mask.to(dtype=torch.int8), dim=-1, descending=True, stable=True)
        .to(dtype=torch.int32)
        .contiguous()
    )
    return num_blocks, indices


def _build_grid_block_mask(
    video_block_ranges: torch.Tensor,
    block_grid_shape: tuple[int, int, int],
    radius: tuple[int, int, int],
    video_token_num: int,
    total_token_num: int,
    device: torch.device,
    block_size: int = _BLOCK_SIZE,
    compute_q_blocks: bool = False,
) -> BlockMask:
    """Build an exact BlockMask for 3D block-grid window + global tail attention.

    Matches `Magi2RefinerDataProxy._build_window_local_attn_handler` with
    `level="block", block_mode="grid"` bit-for-bit, including non-128-aligned
    boundary blocks (e.g. T=63 with block_t_size=8 gives 112-token blocks on
    bt=7) and arbitrary tail length (audio + text tokens).
    """
    cache_key = (
        "grid",
        int(video_token_num),
        int(total_token_num),
        tuple(int(x) for x in block_grid_shape),
        tuple(int(x) for x in radius),
        int(block_size),
        str(device),
        bool(compute_q_blocks),
    )
    cached = _BLOCK_MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    nt, nh, nw = (int(x) for x in block_grid_shape)
    rt, rh, rw = (int(x) for x in radius)
    S = int(total_token_num)
    V = int(video_token_num)
    M = math.ceil(S / block_size)
    padded_S = M * block_size

    # 1. Per-token 3D block coordinates padded to M * block_size so mask_mod
    #    can never read out-of-bounds on partial trailing tiles.
    blk_lens = (video_block_ranges[:, 1] - video_block_ranges[:, 0]).to(torch.long)
    n_blk = int(video_block_ranges.shape[0])
    blk_ids = torch.repeat_interleave(
        torch.arange(n_blk, device=device, dtype=torch.int32), blk_lens
    )
    assert int(blk_ids.numel()) == V, f"blk_ids numel {blk_ids.numel()} != video_token_num {V}"

    tok_bt = torch.full((padded_S,), -1, device=device, dtype=torch.int32)
    tok_bh = torch.full((padded_S,), -1, device=device, dtype=torch.int32)
    tok_bw = torch.full((padded_S,), -1, device=device, dtype=torch.int32)
    if V > 0:
        tok_bt[:V] = blk_ids // (nh * nw)
        tok_bh[:V] = (blk_ids // nw) % nh
        tok_bw[:V] = blk_ids % nw

    # 2. Exact tile-level active/full classification in O(M^2) (~16 MB at 1080p).
    tile_starts = torch.arange(M, device=device, dtype=torch.int64) * block_size
    tile_ends = torch.clamp(tile_starts + block_size, max=S)

    tile_all_tail = tile_starts >= V
    tile_any_tail = tile_ends > V
    tile_has_vid = tile_starts < V
    tile_is_boundary = tile_has_vid & tile_any_tail
    tile_has_pad = (tile_starts + block_size) > S

    # Because blk_ids is monotonically non-decreasing, every video block inside
    # tile m is in the contiguous range [first_blk[m], last_blk[m]].
    vid_first_idx = torch.clamp(tile_starts, max=max(V - 1, 0))
    vid_last_idx = torch.clamp(
        torch.minimum(tile_ends, torch.tensor(V, device=device, dtype=torch.int64)) - 1,
        min=0,
    )
    if V > 0:
        first_blk = blk_ids[vid_first_idx]
        last_blk = blk_ids[vid_last_idx]
        max_span = int((last_blk[tile_has_vid] - first_blk[tile_has_vid]).max().item()) + 1
    else:
        first_blk = torch.zeros((M,), device=device, dtype=torch.int32)
        last_blk = torch.zeros((M,), device=device, dtype=torch.int32)
        max_span = 0

    any_active = torch.zeros((M, M), dtype=torch.bool, device=device)
    full_active = torch.ones((M, M), dtype=torch.bool, device=device)

    if max_span > 0:
        # At 1080p (min block len = 112, block_size = 128), max_span == 2,
        # so this runs only 2 x 2 = 4 vectorized (M, M) comparisons.
        for dq in range(max_span):
            qb = torch.minimum(first_blk + dq, last_blk)
            qt = qb // (nh * nw)
            qh = (qb // nw) % nh
            qw = qb % nw
            for dk in range(max_span):
                kb = torch.minimum(first_blk + dk, last_blk)
                kt = kb // (nh * nw)
                kh = (kb // nw) % nh
                kw = kb % nw
                ok = (
                    ((qt[:, None] - kt[None, :]).abs() <= rt)
                    & ((qh[:, None] - kh[None, :]).abs() <= rh)
                    & ((qw[:, None] - kw[None, :]).abs() <= rw)
                )
                any_active |= ok
                full_active &= ok

    # Mask video-video results strictly to tiles that have video tokens.
    both_vid = tile_has_vid[:, None] & tile_has_vid[None, :]
    any_active &= both_vid
    full_active &= both_vid

    # Tail rules:
    # - Any tile containing tail tokens attends to ALL tiles (and vice versa).
    # - A tile pair is guaranteed FULL when either tile is 100% tail (no video).
    any_tail_pair = tile_any_tail[:, None] | tile_any_tail[None, :]
    all_tail_pair = tile_all_tail[:, None] | tile_all_tail[None, :]
    any_active |= any_tail_pair
    full_active |= all_tail_pair

    # Keep any video/tail boundary tile and any S%128!=0 padded trailing tile
    # in partial_blocks so mask_mod runs at exact token granularity on them.
    unsafe_tile = tile_is_boundary | tile_has_pad
    full_active &= ~(unsafe_tile[:, None] | unsafe_tile[None, :])

    partial_active = any_active & ~full_active

    # Convert (1, 1, M, M) bool masks to BlockMask ordered sparse representation.
    kv_num_blocks, kv_indices = _dense_to_ordered(partial_active.unsqueeze(0).unsqueeze(0))
    full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full_active.unsqueeze(0).unsqueeze(0))

    # Capture read-only tensors and Python ints in the closure.
    _V = V
    _rt, _rh, _rw = rt, rh, rw
    _tok_bt, _tok_bh, _tok_bw = tok_bt, tok_bh, tok_bw

    def mask_mod(b, h, q_idx, kv_idx):
        is_tail = (q_idx >= _V) | (kv_idx >= _V)
        in_win = (
            ((_tok_bt[q_idx] - _tok_bt[kv_idx]).abs() <= _rt)
            & ((_tok_bh[q_idx] - _tok_bh[kv_idx]).abs() <= _rh)
            & ((_tok_bw[q_idx] - _tok_bw[kv_idx]).abs() <= _rw)
        )
        return is_tail | in_win

    bm = BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
        seq_lengths=(S, S),
        compute_q_blocks=bool(compute_q_blocks),
    )
    _BLOCK_MASK_CACHE[cache_key] = bm
    return bm


def _build_1d_window_block_mask(
    unit_ids: torch.Tensor,
    win_left: torch.Tensor,
    win_right: torch.Tensor,
    video_token_num: int,
    total_token_num: int,
    cache_key: tuple,
    device: torch.device,
    block_size: int = _BLOCK_SIZE,
    compute_q_blocks: bool = False,
) -> BlockMask:
    """Exact BlockMask for 1D scan-block or frame-level window + global tail."""
    cache_key = (*cache_key, bool(compute_q_blocks))
    cached = _BLOCK_MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    S = int(total_token_num)
    V = int(video_token_num)
    M = math.ceil(S / block_size)
    padded_S = M * block_size

    tok_unit = torch.full((padded_S,), -1, device=device, dtype=torch.int32)
    tok_lo = torch.zeros((padded_S,), device=device, dtype=torch.int32)
    tok_hi = torch.full((padded_S,), -1, device=device, dtype=torch.int32)
    if V > 0:
        tok_unit[:V] = unit_ids
        tok_lo[:V] = win_left[unit_ids.long()]
        tok_hi[:V] = win_right[unit_ids.long()]

    tile_starts = torch.arange(M, device=device, dtype=torch.int64) * block_size
    tile_ends = torch.clamp(tile_starts + block_size, max=S)
    tile_all_tail = tile_starts >= V
    tile_any_tail = tile_ends > V
    tile_has_vid = tile_starts < V
    tile_is_boundary = tile_has_vid & tile_any_tail
    tile_has_pad = (tile_starts + block_size) > S

    if V > 0:
        vid_first_idx = torch.clamp(tile_starts, max=V - 1)
        vid_last_idx = torch.clamp(
            torch.minimum(tile_ends, torch.tensor(V, device=device, dtype=torch.int64)) - 1,
            min=0,
        )
        q_lo_min = tok_lo[vid_first_idx]
        q_lo_max = tok_lo[vid_last_idx]
        q_hi_min = tok_hi[vid_first_idx]
        q_hi_max = tok_hi[vid_last_idx]
        k_min = unit_ids[vid_first_idx]
        k_max = unit_ids[vid_last_idx]
        # unit_ids, win_left, win_right are all monotonically non-decreasing:
        any_active = (k_max[None, :] >= q_lo_min[:, None]) & (k_min[None, :] <= q_hi_max[:, None])
        full_active = (k_min[None, :] >= q_lo_max[:, None]) & (k_max[None, :] <= q_hi_min[:, None])
    else:
        any_active = torch.zeros((M, M), dtype=torch.bool, device=device)
        full_active = torch.zeros((M, M), dtype=torch.bool, device=device)

    both_vid = tile_has_vid[:, None] & tile_has_vid[None, :]
    any_active &= both_vid
    full_active &= both_vid

    any_active |= tile_any_tail[:, None] | tile_any_tail[None, :]
    full_active |= tile_all_tail[:, None] | tile_all_tail[None, :]

    unsafe_tile = tile_is_boundary | tile_has_pad
    full_active &= ~(unsafe_tile[:, None] | unsafe_tile[None, :])
    partial_active = any_active & ~full_active

    kv_num_blocks, kv_indices = _dense_to_ordered(partial_active.unsqueeze(0).unsqueeze(0))
    full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full_active.unsqueeze(0).unsqueeze(0))

    _V = V
    _tok_unit, _tok_lo, _tok_hi = tok_unit, tok_lo, tok_hi

    def mask_mod(b, h, q_idx, kv_idx):
        is_tail = (q_idx >= _V) | (kv_idx >= _V)
        k_u = _tok_unit[kv_idx]
        in_win = (k_u >= _tok_lo[q_idx]) & (k_u <= _tok_hi[q_idx])
        return is_tail | in_win

    bm = BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
        seq_lengths=(S, S),
        compute_q_blocks=bool(compute_q_blocks),
    )
    _BLOCK_MASK_CACHE[cache_key] = bm
    return bm


def _patch_preview_attention() -> None:
    """Patch Stage 2 (magi2_preview) attention from FA3 to FA2+sink (sm_80)."""
    import inference.model.magi2_preview as preview_mod
    from magi_attn_extensions.fa2_interface_with_sink import (
        fa2_func_with_sink,
        fa2_varlen_func_with_sink,
    )

    def _fa2_varlen_func_with_sink_inference(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softcap: float,
        sink: Optional[torch.Tensor],
        sink_layout: str,
        deterministic: bool = False,
    ) -> torch.Tensor:
        return fa2_varlen_func_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q.contiguous(),
            cu_seqlens_k=cu_seqlens_k.contiguous(),
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
            sink=sink,
            sink_layout=sink_layout,
            dropout_p=0.0,
            softmax_scale=q.shape[-1] ** -0.5,
            causal=False,
            window_size=(-1, -1),
            # configs/magi2_preview.json uses attn_softcap=-1.0; FA2 disables at 0.0
            softcap=max(0.0, float(softcap)),
            deterministic=deterministic
            or os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
        )

    def _fa2_func_with_sink_compat(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softcap: float = 0.0,
        sink: Optional[torch.Tensor] = None,
        sink_layout: str = "sh",
        deterministic: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        return fa2_func_with_sink(
            q,
            k,
            v,
            sink=sink,
            sink_layout=sink_layout,
            dropout_p=0.0,
            softmax_scale=kwargs.get("softmax_scale", q.shape[-1] ** -0.5),
            causal=kwargs.get("causal", False),
            window_size=kwargs.get("window_size", (-1, -1)),
            softcap=max(0.0, float(softcap)),
            deterministic=deterministic
            or os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
        )

    preview_mod._fa3_varlen_func_with_sink_inference = _fa2_varlen_func_with_sink_inference
    preview_mod.fa3_func_with_sink = _fa2_func_with_sink_compat


def _patch_refiner_attention() -> None:
    """Patch Stage 3 (magi2_refiner) window attention to compiled flex_attention."""
    import inference.model.magi2_refiner as refiner_mod
    import inference.pipeline.refiner_data_proxy as proxy_mod

    orig_build_window = proxy_mod.Magi2RefinerDataProxy._build_window_local_attn_handler

    def _patched_build_window_local_attn_handler(
        self, item, total_token_num: int, device: torch.device
    ):
        window_cfg = {**self.attn_config, **self.window_attn_config}
        level = str(window_cfg.get("level", "block")).lower()
        if level not in {"block", "frame"}:
            return orig_build_window(self, item, total_token_num, device)

        patch_nums = (
            item.t // item.t_patch_size,
            item.h // item.patch_size,
            item.w // item.patch_size,
        )
        video_token_num = math.prod(patch_nums)
        S = int(total_token_num)
        need_q_blocks = bool(torch.is_grad_enabled() or os.environ.get("F1_REFINER_TRAIN", "0") == "1")

        if level == "block":
            block_sizes = (
                int(window_cfg.get("block_t_size", self.attn_config.get("block_t_size", 1))),
                int(window_cfg.get("block_size", self.attn_config.get("block_size", 1))),
                int(window_cfg.get("block_size", self.attn_config.get("block_size", 1))),
            )
            _, _, video_block_ranges, block_grid_shape = self._build_block_order(
                patch_nums=patch_nums,
                block_sizes=block_sizes,
                valid_token_num=S,
                device=device,
            )
            block_mode = str(
                window_cfg.get("block_mode", window_cfg.get("window_block_mode", "scan"))
            ).lower()

            if block_mode == "grid":
                radius = (
                    int(window_cfg.get("block_t_radius", 1)),
                    int(window_cfg.get("block_h_radius", 1)),
                    int(window_cfg.get("block_w_radius", 1)),
                )
                bm = _build_grid_block_mask(
                    video_block_ranges=video_block_ranges,
                    block_grid_shape=block_grid_shape,
                    radius=radius,
                    video_token_num=video_token_num,
                    total_token_num=S,
                    device=device,
                    compute_q_blocks=need_q_blocks,
                )
            elif block_mode == "scan":
                win_size = int(window_cfg.get("win_size", self.attn_config.get("win_size", 1)))
                n_blk = int(video_block_ranges.shape[0])
                blk_lens = (video_block_ranges[:, 1] - video_block_ranges[:, 0]).to(torch.long)
                unit_ids = torch.repeat_interleave(
                    torch.arange(n_blk, device=device, dtype=torch.int32), blk_lens
                )
                window_width = min(n_blk, max(1, win_size))
                left_w = window_width // 2
                q_blk = torch.arange(n_blk, device=device, dtype=torch.int32)
                win_left = (q_blk - left_w).clamp(min=0, max=max(n_blk - window_width, 0))
                win_right = win_left + window_width - 1
                cache_key = ("scan", video_token_num, S, n_blk, win_size, _BLOCK_SIZE, str(device))
                bm = _build_1d_window_block_mask(
                    unit_ids=unit_ids,
                    win_left=win_left,
                    win_right=win_right,
                    video_token_num=video_token_num,
                    total_token_num=S,
                    cache_key=cache_key,
                    device=device,
                    compute_q_blocks=need_q_blocks,
                )
            else:
                raise ValueError(f"Unsupported block window mode: {block_mode!r}")
            max_q_len = max(block_sizes[0] * block_sizes[1] * block_sizes[2], 1)
        else:
            # level == "frame"
            radius = int(window_cfg.get("frame_receptive_field", self.frame_receptive_field))
            if radius < 0:
                raise ValueError("frame-level window attention requires frame_receptive_field >= 0")
            n_frames = int(patch_nums[0])
            tok_per_frame = int(patch_nums[1] * patch_nums[2])
            unit_ids = torch.repeat_interleave(
                torch.arange(n_frames, device=device, dtype=torch.int32), tok_per_frame
            )
            f_idx = torch.arange(n_frames, device=device, dtype=torch.int32)
            win_left = (f_idx - radius).clamp(min=0)
            win_right = (f_idx + radius).clamp(max=max(n_frames - 1, 0))
            cache_key = ("frame", video_token_num, S, n_frames, radius, _BLOCK_SIZE, str(device))
            bm = _build_1d_window_block_mask(
                unit_ids=unit_ids,
                win_left=win_left,
                win_right=win_right,
                video_token_num=video_token_num,
                total_token_num=S,
                cache_key=cache_key,
                device=device,
                compute_q_blocks=need_q_blocks,
            )
            max_q_len = max(tok_per_frame, 1)

        _ACTIVE_BLOCK_MASKS_BY_SEQLEN[(S, need_q_blocks)] = bm

        # Return a lightweight WindowLocalAttnHandler without materializing the
        # ~400k (q_ranges, k_ranges) pairs. Keeping max_seqlen_q constant
        # (matching upstream block size = 128) avoids unnecessary MagiCompiler
        # int-specialization recompiles between cond and uncond text lengths.
        dummy_ranges = torch.tensor([[0, S]], device=device, dtype=torch.int32)
        dummy_type = torch.zeros((1,), device=device, dtype=torch.int32)
        return proxy_mod.WindowLocalAttnHandler(
            q_ranges=dummy_ranges,
            k_ranges=dummy_ranges,
            max_seqlen_q=max_q_len,
            max_seqlen_k=S,
            attn_type_map=dummy_type,
            bwd_q_ranges=dummy_ranges,
            bwd_k_ranges=dummy_ranges,
            bwd_attn_type_map=dummy_type,
            auto_range_merge=bool(window_cfg.get("auto_range_merge", False)),
            sparse_load=bool(window_cfg.get("sparse_load", False)),
        )

    def _patched_calc_local_attn_ffa_handler(
        num_video_tokens, num_audio_and_txt_tokens, num_frames, frame_receptive_field
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        V = int(num_video_tokens)
        S = V + int(num_audio_and_txt_tokens)
        n_frames = int(num_frames)
        tok_per_frame = V // n_frames
        radius = int(frame_receptive_field)
        unit_ids = torch.repeat_interleave(
            torch.arange(n_frames, device=device, dtype=torch.int32), tok_per_frame
        )
        f_idx = torch.arange(n_frames, device=device, dtype=torch.int32)
        win_left = (f_idx - radius).clamp(min=0)
        win_right = (f_idx + radius).clamp(max=max(n_frames - 1, 0))
        cache_key = ("frame_ffa", V, S, n_frames, radius, _BLOCK_SIZE, str(device))
        need_q_blocks = bool(torch.is_grad_enabled() or os.environ.get("F1_REFINER_TRAIN", "0") == "1")
        bm = _build_1d_window_block_mask(
            unit_ids=unit_ids,
            win_left=win_left,
            win_right=win_right,
            video_token_num=V,
            total_token_num=S,
            cache_key=cache_key,
            device=device,
            compute_q_blocks=need_q_blocks,
        )
        _ACTIVE_BLOCK_MASKS_BY_SEQLEN[(S, need_q_blocks)] = bm
        dummy_ranges = torch.tensor([[0, S]], device=device, dtype=torch.int32)
        return refiner_mod.FFAHandler(
            q_ranges=dummy_ranges,
            k_ranges=dummy_ranges,
            max_seqlen_q=max(tok_per_frame, 1),
            max_seqlen_k=S,
            attn_type_map=torch.zeros((1,), device=device, dtype=torch.int32),
            softmax_scale=None,
        )

    def _flex_attention_refiner_fallback(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop-in replacement for `_custom_flex_flash_attn_func` on sm_80.

        Inputs (after Ulysses CP all-to-all in `flex_flash_attn_with_cp`):
            query: (S, hq_local, D) bfloat16  (e.g. (514500, 4, 128) at CP=8)
            key:   (S, hkv_local, D) bfloat16 (e.g. (514500, 1, 128) at CP=8)
            value: (S, hkv_local, D) bfloat16
        Returns:
            output:     (S, hq_local, D) contiguous bfloat16
            output_lse: (S, hq_local) float32 (discarded by caller at L1559)
        """
        S, hq_local, head_dim = query.shape
        hkv_local = key.shape[1]
        need_q_blocks = bool(torch.is_grad_enabled() or os.environ.get("F1_REFINER_TRAIN", "0") == "1")
        bm = _ACTIVE_BLOCK_MASKS_BY_SEQLEN.get((S, need_q_blocks))
        if bm is None and not need_q_blocks:
            bm = _ACTIVE_BLOCK_MASKS_BY_SEQLEN.get((S, True))
        if bm is None:
            raise RuntimeError(
                f"[sm80_patch] No cached BlockMask found for seq_len={S}, need_q_blocks={need_q_blocks}; "
                f"available keys={list(_ACTIVE_BLOCK_MASKS_BY_SEQLEN.keys())}"
            )
        assert bm.seq_lengths == (S, S), (
            f"[sm80_patch] BlockMask seq_lengths {bm.seq_lengths} != ({S}, {S})"
        )

        # flex_attention layout: (B=1, H, S, D)
        q_bhsd = query.transpose(0, 1).unsqueeze(0).contiguous()
        k_bhsd = key.transpose(0, 1).unsqueeze(0).contiguous()
        v_bhsd = value.transpose(0, 1).unsqueeze(0).contiguous()

        compiled_fa = _get_compiled_flex_attention()
        fa_kwargs: dict[str, Any] = {
            "block_mask": bm,
            "scale": head_dim ** -0.5,
            "enable_gqa": (hq_local != hkv_local),
        }
        kopts_env = os.environ.get("F1_FLEX_ATTN_KERNEL_OPTIONS", "").strip()
        if kopts_env:
            import json as _json

            fa_kwargs["kernel_options"] = _json.loads(kopts_env)
        out_bhsd = compiled_fa(q_bhsd, k_bhsd, v_bhsd, **fa_kwargs)
        out = out_bhsd.squeeze(0).transpose(0, 1).contiguous()
        # flex_flash_attn_with_cp (`magi2_refiner.py:1559`) discards LSE (`out, _ = ...`).
        dummy_lse = torch.empty((S, hq_local), dtype=torch.float32, device=query.device)
        return out, dummy_lse

    proxy_mod.Magi2RefinerDataProxy._build_window_local_attn_handler = (
        _patched_build_window_local_attn_handler
    )
    proxy_mod.calc_local_attn_ffa_handler = _patched_calc_local_attn_ffa_handler
    refiner_mod.calc_local_attn_ffa_handler = _patched_calc_local_attn_ffa_handler
    refiner_mod._custom_flex_flash_attn_func = _flex_attention_refiner_fallback


def apply_sm80_patches(force: bool = False) -> bool:
    """Apply all A100 (sm_80) compatibility patches if running on major < 9.

    Safe to call multiple times (idempotent). Returns True if patches were applied.
    """
    global _PATCHED
    if _PATCHED:
        return True
    if not _should_apply(force=force):
        return False

    _patch_preview_attention()
    _patch_refiner_attention()
    _PATCHED = True

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else ("cpu",)
        print(
            f"[sm80_patch] Applied A100 sm_80 patches (device_cap={cap}): "
            "Preview->FA2+sink, Refiner->compiled flex_attention BlockMask",
            flush=True,
        )
    return True
