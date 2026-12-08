#!/usr/bin/env python3
"""Unit tests for Audio-Preserving 3D Tile Sparse Attention (f1/patches/sparse_attn_patch.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1.patches.sparse_attn_patch import (
    BLOCK_SIZE,
    BaseSparseConfig,
    apply_sink_correction_differentiable,
    build_tile_adjacency_matrix,
    build_video_tile_permutation,
)


def test_tile_permutation_exact_bijection() -> None:
    shape = (32, 32, 56)
    tile = (2, 8, 8)
    perm, inv_perm = build_video_tile_permutation(shape, tile, torch.device("cpu"))
    V = math.prod(shape)
    assert perm.shape == (V,) and inv_perm.shape == (V,)
    x = torch.arange(V, dtype=torch.int64)
    roundtrip = x.index_select(0, perm).index_select(0, inv_perm)
    assert torch.equal(roundtrip, x), "Permutation roundtrip failed"
    # Verify tile 0 contains exact (0..1, 0..7, 0..7)
    t0_indices = perm[:BLOCK_SIZE].tolist()
    expected = [t * (32 * 56) + h * 56 + w for t in range(2) for h in range(8) for w in range(8)]
    assert t0_indices == expected, "Tile 0 coordinates mismatch"


def test_sparsity_presets_and_audio_invariance() -> None:
    S = 57344 + 250 + 384
    presets = [
        ("65pct", dict(rt=4, rh=2, rw=3, radial_decay=True, full_same_t_tile=True)),
        ("75pct", dict(rt=3, rh=1, rw=2, radial_decay=True, full_same_t_tile=True)),
        ("82pct", dict(rt=2, rh=1, rw=2, radial_decay=True, full_same_t_tile=False)),
    ]
    for name, kw in presets:
        cfg = BaseSparseConfig(mode="audio_preserving", **kw)
        full_mat, partial_mat, sp = build_tile_adjacency_matrix(cfg, S, torch.device("cpu"))
        n_v = 448
        M = full_mat.shape[0]
        assert M == math.ceil(S / BLOCK_SIZE)
        # Frame-0 visual sink (tiles 0..27) must be 100% attended by every video tile
        assert bool(full_mat[:n_v, :28].all()), f"{name}: Frame-0 sink not preserved"
        # Audio+Text tail blocks [448..M) must be 100% covered by full_mat | partial_mat in audio_preserving mode
        covered = full_mat | partial_mat
        assert bool(covered[n_v:, :].all()), f"{name}: Tail Q not dense"
        assert bool(covered[:, n_v:].all()), f"{name}: Tail K not dense"
        assert not bool((full_mat & partial_mat).any()), f"{name}: full_mat & partial_mat must be disjoint"
        print(f"  preset {name}: video_sparsity={sp * 100:.2f}% (active={100*(1-sp):.2f}%)")


def test_sink_correction_exact_vs_explicit_softmax() -> None:
    torch.manual_seed(0)
    B, H, S, D = 1, 3, 64, 16
    q = torch.randn(B, H, S, D, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, H, S, D, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, H, S, D, dtype=torch.float32, requires_grad=True)
    sink = torch.randn(1, H, dtype=torch.float32, requires_grad=True)

    scale = D ** -0.5
    logits = torch.matmul(q, k.transpose(-1, -2)) * scale  # (B, H, S, S)
    # Explicit reference: append sink logit with zero value vector
    sink_col = sink.view(1, H, 1, 1).expand(B, H, S, 1)
    probs_with_sink = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
    out_ref = torch.matmul(probs_with_sink, v)

    # Closed-form LSE correction
    lse = torch.logsumexp(logits, dim=-1)  # (B, H, S)
    out_nosink = torch.matmul(torch.softmax(logits, dim=-1), v)
    out_fast = apply_sink_correction_differentiable(out_nosink, lse, sink, sink_layout="sh")

    max_diff = (out_ref - out_fast).abs().max().item()
    assert max_diff < 1e-6, f"Sink forward mismatch: {max_diff}"

    # Verify exact autograd backward through q, k, v, and sink!
    grad_out = torch.randn_like(out_ref)
    g_ref = torch.autograd.grad(out_ref, (q, k, v, sink), grad_out, retain_graph=True)
    g_fast = torch.autograd.grad(out_fast, (q, k, v, sink), grad_out)
    for name, a, b in zip(("dq", "dk", "dv", "dsink"), g_ref, g_fast):
        err = (a - b).abs().max().item()
        assert err < 1e-5, f"Sink backward mismatch for {name}: {err}"
    print(f"  sink fwd max_diff={max_diff:.2e}, bwd dq/dk/dv/dsink < 1e-5 OK")


if __name__ == "__main__":
    test_tile_permutation_exact_bijection()
    test_sparsity_presets_and_audio_invariance()
    test_sink_correction_exact_vs_explicit_softmax()
    print("SPARSE_ATTN_UNIT_TEST_OK")
