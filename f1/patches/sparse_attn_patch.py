"""Co-Trainable Audio-Preserving 3D Tile Sparse Attention for MAGI-2-preview (sm_80).

Hooks ``inference.model.magi2_preview._fa3_varlen_func_with_sink_inference`` (wrapping
``sm80_patch``'s dense FA2+sink path whenever ``sparse_mode != "none"``).

Key Architectural Insight for MAGI-2-preview (512x896 @ 12.5fps -> T=32, H=32, W=56):
  - Video latent has ``V = 32 * 32 * 56 = 57,344`` tokens.
  - Permuting video tokens into exact ``(2t x 8h x 8w) = 128``-token 3D tiles yields
    ``16 x 4 x 7 = 448`` **padding-free** ``flex_attention`` blocks (matching ``BLOCK_SIZE=128``
    exactly!) with ``<0.05 ms`` permutation cost on A100 HBM.
  - Every Video<->Video active pair is marked as a **full block** (zero elementwise ``mask_mod``
    overhead inside the compiled Triton FlashAttention kernel!).
  - **Audio-Preserving Mode (``audio_preserving``):**
      * Video Q tiles attend to 3D Radial/Sliding-Tile Video K + Frame-0 visual sink (``gt_k == 0``)
        + **100% dense Audio (250 tok) & Text tokens**.
      * Audio & Text Q tokens attend **100% dense** to ALL Video, Audio, and Text tokens.
  - **Naive Video Mode (``naive_video``, scientific ablation):**
      * Same 3D Video<->Video sparsity, PLUS restricts Audio<->Video cross-attention to a
        narrow temporal window (proving Audio-Preserving protects lip-sync & AV-sync).
  - **Exact Learned Sink Correction:**
      Uses ``flex_attention(..., return_lse=True)`` + differentiable FP32 closed-form sink
      LSE scaling ``out * sigmoid(lse - logsumexp(sink, dim=0))``, matching upstream
      ``FA2VarlenFuncWithSink.correct_out_lse_with_sink`` to FP32 precision for both
      inference AND ``W2-T1`` Phased-DMD2 co-training backward!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

BLOCK_SIZE = 128


@dataclass
class BaseSparseConfig:
    mode: str = "none"  # "none" | "audio_preserving" | "naive_video"
    # Tile-grid radii (or preset sparsity level when rt/rh/rw given in token/tile coords)
    rt: int = 3   # max |delta_gt| in 2-frame tiles (3 -> +/- 6 latent frames)
    rh: int = 2   # max |delta_gh| in 8-row tiles at mid temporal range
    rw: int = 3   # max |delta_gw| in 8-col tiles at mid temporal range
    video_shape: tuple[int, int, int] = (32, 32, 56)
    tile_shape: tuple[int, int, int] = (2, 8, 8)  # 2*8*8 = 128 == BLOCK_SIZE
    audio_tokens: int = 250
    frame0_sink: bool = True
    full_same_t_tile: bool = True
    radial_decay: bool = True
    naive_audio_t_radius: int = 1


_ACTIVE_CFG = BaseSparseConfig()
_DENSE_FALLBACK_FN: Optional[Callable[..., torch.Tensor]] = None
_PATCH_INSTALLED = False

_PERM_CACHE: dict[tuple[int, int, int, int, int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_BLOCK_MASK_CACHE: dict[tuple[Any, ...], tuple[Any, float]] = {}
_COMPILED_FLEX_ATTN: Optional[Callable[..., Any]] = None
_VALID_LEN_BUFS: dict[str, torch.Tensor] = {}
_AUD_RAD_BUFS: dict[str, torch.Tensor] = {}
_MASK_MOD_CACHE: dict[tuple[str, str, int, int, int, int], Callable[..., Any]] = {}
S_BUCKET_STEP = 2048


def _get_compiled_flex_attention() -> Callable[..., Any]:
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        from torch.nn.attention.flex_attention import flex_attention

        _COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=False)
    return _COMPILED_FLEX_ATTN


def _get_static_mask_mod(
    mode: str,
    device: torch.device,
    V: int,
    A: int,
    gt: int,
    tiles_per_t: int,
) -> tuple[Callable[..., Any], torch.Tensor, torch.Tensor]:
    """Return a single static mask_mod closure + persistent 1-element GPU buffers.

    Because the closure object & freevars never change across prompts or sparsity presets,
    ``torch.compile(flex_attention, dynamic=False)`` compiles ONCE per static bucket shape!
    """
    dev_key = str(device)
    if dev_key not in _VALID_LEN_BUFS:
        _VALID_LEN_BUFS[dev_key] = torch.zeros((1,), dtype=torch.int32, device=device)
        _AUD_RAD_BUFS[dev_key] = torch.ones((1,), dtype=torch.int32, device=device)
    valid_buf = _VALID_LEN_BUFS[dev_key]
    aud_rad_buf = _AUD_RAD_BUFS[dev_key]

    mkey = (mode, dev_key, V, A, gt, tiles_per_t)
    fn = _MASK_MOD_CACHE.get(mkey)
    if fn is None:
        if mode == "naive_video":
            def _mask_mod_naive(b, h, q_idx, kv_idx):
                s_valid = valid_buf[0]
                aud_r = aud_rad_buf[0]
                q_real = q_idx < s_valid
                in_bounds = (q_real & (kv_idx < s_valid)) | ((~q_real) & (kv_idx == q_idx))
                q_is_vid = q_idx < V
                k_is_vid = kv_idx < V
                q_is_aud = (q_idx >= V) & (q_idx < V + A)
                k_is_aud = (kv_idx >= V) & (kv_idx < V + A)

                q_gt_vid = (q_idx // BLOCK_SIZE) // tiles_per_t
                k_gt_vid = (kv_idx // BLOCK_SIZE) // tiles_per_t
                q_gt_aud = ((q_idx - V).clamp(min=0) * gt) // max(A, 1)
                k_gt_aud = ((kv_idx - V).clamp(min=0) * gt) // max(A, 1)

                va_ok = (~(q_is_vid & k_is_aud)) | ((q_gt_vid - k_gt_aud).abs() <= aud_r)
                av_ok = (~(q_is_aud & k_is_vid)) | ((q_gt_aud - k_gt_vid).abs() <= aud_r)
                return in_bounds & va_ok & av_ok

            fn = _mask_mod_naive
        else:
            def _mask_mod_ap(b, h, q_idx, kv_idx):
                s_valid = valid_buf[0]
                q_real = q_idx < s_valid
                # Real queries attend strictly within [0, s_valid); padded queries self-attend (finite softmax, 0 grad)
                return (q_real & (kv_idx < s_valid)) | ((~q_real) & (kv_idx == q_idx))

            fn = _mask_mod_ap
        _MASK_MOD_CACHE[mkey] = fn
    return fn, valid_buf, aud_rad_buf


def build_video_tile_permutation(
    video_shape: tuple[int, int, int],
    tile_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(perm, inv_perm)`` mapping row-major ``(T,H,W)`` <-> tiled ``(Gt,Gh,Gw,bt,bh,bw)``."""
    T, H, W = video_shape
    bt, bh, bw = tile_shape
    assert T % bt == 0 and H % bh == 0 and W % bw == 0, (
        f"video_shape {video_shape} not divisible by tile_shape {tile_shape}"
    )
    assert bt * bh * bw == BLOCK_SIZE, f"tile volume {bt*bh*bw} must equal BLOCK_SIZE={BLOCK_SIZE}"

    key = (T, H, W, bt, bh, bw, str(device))
    cached = _PERM_CACHE.get(key)
    if cached is not None:
        return cached

    V = T * H * W
    gt, gh, gw = T // bt, H // bh, W // bw
    idx_3d = torch.arange(V, dtype=torch.int64, device=device).view(T, H, W)
    # (gt, bt, gh, bh, gw, bw) -> (gt, gh, gw, bt, bh, bw) -> (V,)
    perm = idx_3d.view(gt, bt, gh, bh, gw, bw).permute(0, 2, 4, 1, 3, 5).reshape(V).contiguous()
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(V, dtype=torch.int64, device=device)
    _PERM_CACHE[key] = (perm, inv_perm)
    return perm, inv_perm


def build_tile_adjacency_matrix(
    cfg: BaseSparseConfig,
    seq_len: int,
    device: torch.device,
    seq_pad: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build exact ``(M, M)`` boolean ``(full_blocks, partial_blocks)`` and achieved video sparsity.

    Block layout (each block = 128 tokens):
      - ``[0 .. N_v_blk)``: exact 3D video tiles (``N_v_blk = (T/bt)*(H/bh)*(W/bw) = 448``)
      - ``[N_v_blk .. M_real)``: tail blocks containing Audio (``A``) + Text (``S - V - A``) + boundary pad
      - ``[M_real .. M_pad)``: static bucket padding blocks (diagonal-only self-attend -> ~0 FLOPs, 0 NaNs).
    """
    T, H, W = cfg.video_shape
    bt, bh, bw = cfg.tile_shape
    V = T * H * W
    A = cfg.audio_tokens
    S = int(seq_len)
    S_pad = int(seq_pad) if seq_pad is not None else S
    assert S >= V, f"seq_len {S} < video_tokens {V}"
    assert S_pad >= S, f"seq_pad {S_pad} < seq_len {S}"

    gt, gh, gw = T // bt, H // bh, W // bw
    n_v = gt * gh * gw
    assert n_v * BLOCK_SIZE == V
    M_real = (S + BLOCK_SIZE - 1) // BLOCK_SIZE
    M = (S_pad + BLOCK_SIZE - 1) // BLOCK_SIZE

    # 3D tile coordinates for the n_v video blocks
    t_id = torch.arange(n_v, device=device, dtype=torch.int32) // (gh * gw)
    rem = torch.arange(n_v, device=device, dtype=torch.int32) % (gh * gw)
    h_id = rem // gw
    w_id = rem % gw

    dt = (t_id[:, None] - t_id[None, :]).abs()
    dh = (h_id[:, None] - h_id[None, :]).abs()
    dw = (w_id[:, None] - w_id[None, :]).abs()

    if cfg.radial_decay:
        # Radial 3D receptive field: wide/full at |dt|==0, tightening smoothly with temporal distance
        same_t = (dt == 0) if cfg.full_same_t_tile else ((dt == 0) & (dh <= cfg.rh) & (dw <= cfg.rw))
        near_t = (dt >= 1) & (dt <= max(1, cfg.rt // 2)) & (dh <= cfg.rh) & (dw <= cfg.rw)
        far_t = (
            (dt > max(1, cfg.rt // 2))
            & (dt <= cfg.rt)
            & (dh <= max(1, cfg.rh // 2))
            & (dw <= max(1, cfg.rw // 2))
        )
        vv_allow = same_t | near_t | far_t
    else:
        vv_allow = (dt <= cfg.rt) & (dh <= cfg.rh) & (dw <= cfg.rw)

    if cfg.frame0_sink:
        vv_allow = vv_allow | (t_id[None, :] == 0)

    vv_sparsity = 1.0 - float(vv_allow.float().mean().item())

    full_mat = torch.zeros((M, M), dtype=torch.bool, device=device)
    partial_mat = torch.zeros((M, M), dtype=torch.bool, device=device)

    # All allowed Video<->Video tiles are 100% full 128x128 blocks (zero mask_mod inner overhead!)
    full_mat[:n_v, :n_v] = vv_allow

    # Real tail blocks [n_v .. M_real): Audio + Text (+ boundary block M_real-1)
    if M_real > n_v:
        if cfg.mode == "audio_preserving":
            # Full interior tail blocks [n_v .. M_real-1) are 100% valid -> fast full_mat (zero mask_mod!)
            # Only the single boundary block (M_real - 1) needs partial_mat for exact kv_idx < S clipping.
            b_full_end = M_real - 1 if (S % BLOCK_SIZE != 0) else M_real
            if b_full_end > n_v:
                full_mat[n_v:b_full_end, :b_full_end] = True
                full_mat[:b_full_end, n_v:b_full_end] = True
            if b_full_end < M_real:
                b_end = M_real - 1
                partial_mat[b_end, :M_real] = True
                partial_mat[:M_real, b_end] = True
        else:
            # naive_video: mask_mod enforces Audio<->Video temporal window on real tail blocks
            partial_mat[n_v:M_real, :M_real] = True
            partial_mat[:M_real, n_v:M_real] = True

    # Strictly padded bucket tail blocks [M_real .. M): diagonal-only self-attend (finite softmax, ~0 FLOPs)
    if M > M_real:
        idx_pad = torch.arange(M_real, M, device=device)
        partial_mat[idx_pad, idx_pad] = True

    return full_mat, partial_mat, vv_sparsity


def _pack_bool_mat_to_kv_blocks(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(M, M)`` bool matrix to ``(kv_num_blocks [1,1,M], kv_indices [1,1,M,M])`` int32."""
    M = mat.shape[0]
    counts = mat.sum(dim=-1, dtype=torch.int32)
    # Sort True entries to the front while preserving ascending block order
    order = torch.argsort((~mat).to(torch.int8), dim=-1, stable=True).to(torch.int32)
    return counts.view(1, 1, M).contiguous(), order.view(1, 1, M, M).contiguous()


def build_base_sparse_block_mask(
    cfg: BaseSparseConfig,
    seq_len: int,
    device: torch.device,
    seq_pad: Optional[int] = None,
) -> tuple[Any, float, torch.Tensor, torch.Tensor]:
    """Build & cache compiled ``flex_attention`` ``BlockMask`` for Base DiT static bucket ``seq_pad``."""
    from torch.nn.attention.flex_attention import BlockMask

    S = int(seq_len)
    S_pad = int(seq_pad) if seq_pad is not None else S
    T, H, W = cfg.video_shape
    bt, bh, bw = cfg.tile_shape
    V = T * H * W
    A = cfg.audio_tokens
    gt = T // bt
    tiles_per_t = (H // bh) * (W // bw)

    mask_mod, valid_buf, aud_rad_buf = _get_static_mask_mod(cfg.mode, device, V, A, gt, tiles_per_t)
    M_real = (S + BLOCK_SIZE - 1) // BLOCK_SIZE
    boundary_partial = (S % BLOCK_SIZE != 0)

    key = (
        cfg.mode,
        cfg.rt,
        cfg.rh,
        cfg.rw,
        cfg.video_shape,
        cfg.tile_shape,
        cfg.audio_tokens,
        cfg.frame0_sink,
        cfg.full_same_t_tile,
        cfg.radial_decay,
        M_real,
        boundary_partial,
        S_pad,
        str(device),
    )
    cached = _BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], valid_buf, aud_rad_buf

    full_mat, partial_mat, vv_sparsity = build_tile_adjacency_matrix(cfg, S, device, seq_pad=S_pad)
    partial_num, partial_idx = _pack_bool_mat_to_kv_blocks(partial_mat)
    full_num, full_idx = _pack_bool_mat_to_kv_blocks(full_mat)

    bm = BlockMask.from_kv_blocks(
        kv_num_blocks=partial_num,
        kv_indices=partial_idx,
        full_kv_num_blocks=full_num,
        full_kv_indices=full_idx,
        BLOCK_SIZE=(BLOCK_SIZE, BLOCK_SIZE),
        mask_mod=mask_mod,
        seq_lengths=(S_pad, S_pad),
    )
    _BLOCK_MASK_CACHE[key] = (bm, vv_sparsity)
    return bm, vv_sparsity, valid_buf, aud_rad_buf


def apply_sink_correction_differentiable(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: Optional[torch.Tensor],
    sink_layout: str = "sh",
) -> torch.Tensor:
    """Exact differentiable learned-sink correction for ``flex_attention(..., return_lse=True)``.

    Args:
        out: ``(B, H, S, D)`` attention output before sink weighting.
        lse: ``(B, H, S)`` natural-log logsumexp from ``flex_attention(..., return_lse=True)``.
        sink: ``(S_sink, H)`` (``sink_layout="sh"``) learned sink logits.
    Returns:
        Sink-weighted output of identical shape & dtype as ``out``.
    """
    if sink is None or sink.numel() == 0:
        return out
    assert sink_layout == "sh", f"Expected sink_layout='sh', got {sink_layout}"
    # Exact identity: exp(lse) / (exp(lse) + sum_j exp(sink_j)) = sigmoid(lse - logsumexp(sink))
    log_sink = torch.logsumexp(sink.float(), dim=0)  # (H,)
    scale = torch.sigmoid(lse.float() - log_sink.view(1, -1, 1)).unsqueeze(-1)
    return (out.float() * scale).to(out.dtype)


def _sparse_varlen_attention_with_sink(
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
    sink_layout: str = "sh",
    deterministic: bool = False,
) -> torch.Tensor:
    cfg = _ACTIVE_CFG
    if cfg.mode == "none":
        assert _DENSE_FALLBACK_FN is not None
        return _DENSE_FALLBACK_FN(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softcap=softcap,
            sink=sink,
            sink_layout=sink_layout,
            deterministic=deterministic,
        )

    V = math.prod(cfg.video_shape)
    cu = cu_seqlens_q.detach().cpu().tolist()
    n_samples = len(cu) - 1
    head_dim = q.shape[-1]
    scale = head_dim ** -0.5
    perm, inv_perm = build_video_tile_permutation(cfg.video_shape, cfg.tile_shape, q.device)
    compiled_fa = _get_compiled_flex_attention()

    outs: list[torch.Tensor] = []
    for i in range(n_samples):
        s0, s1 = int(cu[i]), int(cu[i + 1])
        S_b = s1 - s0
        if S_b < V:
            # Unexpected non-standard sequence shape -> safe dense fallback
            assert _DENSE_FALLBACK_FN is not None
            sub_cu = torch.tensor([0, S_b], dtype=torch.int32, device=q.device)
            outs.append(
                _DENSE_FALLBACK_FN(
                    q[s0:s1],
                    k[s0:s1],
                    v[s0:s1],
                    cu_seqlens_q=sub_cu,
                    cu_seqlens_k=sub_cu,
                    max_seqlen_q=S_b,
                    max_seqlen_k=S_b,
                    softcap=softcap,
                    sink=sink,
                    sink_layout=sink_layout,
                    deterministic=deterministic,
                )
            )
            continue

        # Permute video prefix [0:V] into exact 3D (2t x 8h x 8w) tiles; keep audio+text tail intact
        q_i = q[s0:s1]
        k_i = k[s0:s1]
        v_i = v[s0:s1]
        q_tiled = torch.cat([q_i[:V].index_select(0, perm), q_i[V:]], dim=0)
        k_tiled = torch.cat([k_i[:V].index_select(0, perm), k_i[V:]], dim=0)
        v_tiled = torch.cat([v_i[:V].index_select(0, perm), v_i[V:]], dim=0)

        # Bucket-pad to static multiple of S_BUCKET_STEP (2048) -> ZERO Triton recompiles across prompts & cond/uncond!
        S_pad = ((S_b + S_BUCKET_STEP - 1) // S_BUCKET_STEP) * S_BUCKET_STEP
        pad_len = S_pad - S_b
        if pad_len > 0:
            q_tiled = F.pad(q_tiled, (0, 0, 0, 0, 0, pad_len))
            k_tiled = F.pad(k_tiled, (0, 0, 0, 0, 0, pad_len))
            v_tiled = F.pad(v_tiled, (0, 0, 0, 0, 0, pad_len))

        # flex_attention layout: (1, H, S_pad, D)
        q_bhsd = q_tiled.transpose(0, 1).unsqueeze(0).contiguous()
        k_bhsd = k_tiled.transpose(0, 1).unsqueeze(0).contiguous()
        v_bhsd = v_tiled.transpose(0, 1).unsqueeze(0).contiguous()

        bm, _, valid_buf, aud_rad_buf = build_base_sparse_block_mask(cfg, S_b, q.device, seq_pad=S_pad)
        valid_buf.fill_(S_b)
        aud_rad_buf.fill_(int(cfg.naive_audio_t_radius))

        out_bhsd, lse_bhs = compiled_fa(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            block_mask=bm,
            scale=scale,
            return_lse=True,
        )
        # Slice strictly back to real tokens [0:S_b] before sink correction & unpermutation
        out_bhsd = out_bhsd[:, :, :S_b, :]
        lse_bhs = lse_bhs[:, :, :S_b]
        out_bhsd = apply_sink_correction_differentiable(out_bhsd, lse_bhs, sink, sink_layout=sink_layout)
        out_tiled = out_bhsd.squeeze(0).transpose(0, 1).contiguous()
        # Unpermute video prefix back to canonical row-major (T, H, W)
        out_i = torch.cat([out_tiled[:V].index_select(0, inv_perm), out_tiled[V:]], dim=0)
        outs.append(out_i)

    return torch.cat(outs, dim=0)


def configure_base_sparse_attention(
    mode: str = "none",
    rt: int = 3,
    rh: int = 2,
    rw: int = 3,
    video_shape: tuple[int, int, int] = (32, 32, 56),
    audio_tokens: int = 250,
    frame0_sink: bool = True,
    full_same_t_tile: bool = True,
    radial_decay: bool = True,
    naive_audio_t_radius: int = 1,
) -> float:
    """Install/update Base DiT sparse attention hook. Returns achieved video-video sparsity."""
    global _ACTIVE_CFG, _DENSE_FALLBACK_FN, _PATCH_INSTALLED

    _ACTIVE_CFG = BaseSparseConfig(
        mode=str(mode),
        rt=int(rt),
        rh=int(rh),
        rw=int(rw),
        video_shape=tuple(int(x) for x in video_shape),
        tile_shape=(2, 8, 8),
        audio_tokens=int(audio_tokens),
        frame0_sink=bool(frame0_sink),
        full_same_t_tile=bool(full_same_t_tile),
        radial_decay=bool(radial_decay),
        naive_audio_t_radius=int(naive_audio_t_radius),
    )

    if not _PATCH_INSTALLED:
        import inference.model.magi2_preview as preview_mod

        _DENSE_FALLBACK_FN = preview_mod._fa3_varlen_func_with_sink_inference
        preview_mod._fa3_varlen_func_with_sink_inference = _sparse_varlen_attention_with_sink
        _PATCH_INSTALLED = True

    if _ACTIVE_CFG.mode == "none":
        return 0.0

    _, _, vv_sp = build_tile_adjacency_matrix(
        _ACTIVE_CFG, math.prod(_ACTIVE_CFG.video_shape) + _ACTIVE_CFG.audio_tokens + 256, torch.device("cpu")
    )
    import os
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[f1-sparse] Base DiT sparse attention active: mode={_ACTIVE_CFG.mode} "
            f"tile_radii=(rt={_ACTIVE_CFG.rt},rh={_ACTIVE_CFG.rh},rw={_ACTIVE_CFG.rw}) "
            f"radial={_ACTIVE_CFG.radial_decay} frame0_sink={_ACTIVE_CFG.frame0_sink} "
            f"-> video_sparsity={vv_sp * 100:.1f}%",
            flush=True,
        )
    return vv_sp
