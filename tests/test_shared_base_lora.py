#!/usr/bin/env python3
"""Unit tests for Shared-Base Dual-LoRA & Differentiable SWIGLU7 Multi-Head MoE."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1.training.shared_base_lora import (
    GroupedLoRALinear,
    RouterLoRAAdapter,
    SharedBaseLoRAConfig,
    SharedBaseModeState,
    _DifferentiableMHMoEFwd,
    _pytorch_mh_moe_fwd_ref,
    attach_shared_base_lora,
    dmd2_surrogate_loss,
    flow_ode_warmstart_loss,
)


def test_mh_moe_autograd_finite_diff() -> None:
    torch.manual_seed(42)
    S, H, D, E, E_dim = 6, 2, 8, 4, 12
    x_heads = torch.randn(S, H, D, dtype=torch.float32, requires_grad=True)
    W_gate = torch.randn(E, D, E_dim, dtype=torch.float32) * 0.2
    W_up = torch.randn(E, D, E_dim, dtype=torch.float32) * 0.2
    W_down = torch.randn(E, E_dim, D, dtype=torch.float32) * 0.2

    # 2 assignments per (token, head) across 4 experts
    gather_ids = torch.tensor([0, 3, 5, 1, 2, 4, 7, 9, 10, 6, 8, 11, 0, 2, 5, 11], dtype=torch.int64)
    expert_offsets = torch.tensor([0, 3, 7, 12, 16], dtype=torch.int64)
    probs = torch.rand(len(gather_ids), dtype=torch.float32, requires_grad=True)

    # Compare custom autograd backward against pure PyTorch autograd reference
    x_ref = x_heads.detach().clone().requires_grad_(True)
    p_ref = probs.detach().clone().requires_grad_(True)
    out_ref = _pytorch_mh_moe_fwd_ref(x_ref, gather_ids, p_ref, expert_offsets, W_gate, W_up, W_down)
    out_custom = _DifferentiableMHMoEFwd.apply(x_heads, probs, gather_ids, expert_offsets, W_gate, W_up, W_down, None)

    assert (out_ref - out_custom).abs().max().item() < 1e-6, "MoE forward mismatch"

    g_out = torch.randn_like(out_ref)
    gx_ref, gp_ref = torch.autograd.grad(out_ref, (x_ref, p_ref), g_out)
    gx_c, gp_c = torch.autograd.grad(out_custom, (x_heads, probs), g_out)

    err_x = (gx_ref - gx_c).abs().max().item()
    err_p = (gp_ref - gp_c).abs().max().item()
    assert err_x < 1e-5, f"MoE dx mismatch: {err_x}"
    assert err_p < 1e-5, f"MoE dprobs mismatch: {err_p}"
    print(f"  MoE autograd exact match: err_dx={err_x:.2e}, err_dprobs={err_p:.2e}")


class _MockGroupedLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, num_experts: int = 3) -> None:
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.randn(num_experts * out_f, in_f) * 0.1)

    def forward(self, x: torch.Tensor, modality_dispatcher=None, gather_ids=None) -> torch.Tensor:
        w = self.weight.view(self.num_experts, self.out_features, self.in_features)
        if self.num_experts == 1:
            return F.linear(x, w[0])
        splits = modality_dispatcher
        chunks = torch.split(x, splits, dim=0)
        return torch.cat([F.linear(c, w[i]) for i, c in enumerate(chunks)], dim=0)


def test_grouped_lora_zero_init_and_isolation() -> None:
    torch.manual_seed(7)
    base = _MockGroupedLinear(32, 24, num_experts=3)
    state = SharedBaseModeState("off")
    wrapped = GroupedLoRALinear(base, state, rank=8, critic_rank=4)

    x = torch.randn(15, 32)
    splits = [8, 4, 3]
    y_off = wrapped(x, modality_dispatcher=splits)

    # At initialization, B == 0 so student_high == off identically!
    state.mode = "student_high"
    y_high_init = wrapped(x, modality_dispatcher=splits)
    assert (y_off - y_high_init).abs().max().item() == 0.0, "Zero-init invariant broken!"

    # Backprop in student_high mode MUST ONLY touch student_high params (never base, low, or critic)
    loss = (y_high_init - 1.0).pow(2).mean()
    loss.backward()
    assert base.weight.grad is None, "Frozen base received gradient!"
    assert wrapped.lora_B["student_high"].grad is not None and wrapped.lora_B["student_high"].grad.abs().sum() > 0
    assert wrapped.lora_B["student_low"].grad is None
    assert wrapped.lora_B["critic"].grad is None

    # Update student_high only -> student_low & off stay untouched!
    with torch.no_grad():
        wrapped.lora_B["student_high"].add_(0.05)
    y_high_after = wrapped(x, modality_dispatcher=splits)
    assert (y_high_after - y_off).abs().max().item() > 1e-4

    state.mode = "student_low"
    assert (wrapped(x, modality_dispatcher=splits) - y_off).abs().max().item() == 0.0
    state.mode = "off"
    assert (wrapped(x, modality_dispatcher=splits) - y_off).abs().max().item() == 0.0
    print("  GroupedLoRALinear zero-init + 3-modality isolation + O(1) mode switch OK")


def test_ode_and_dmd2_losses_descend() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(16, 16)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    x0_v = torch.randn(1, 16)
    x1_v = torch.randn(1, 16)
    x0_a = torch.randn(1, 16)
    x1_a = torch.randn(1, 16)

    losses = []
    for _ in range(15):
        opt.zero_grad()
        vp_v = lin(x1_v)
        vp_a = lin(x1_a)
        loss, _ = flow_ode_warmstart_loss(vp_v, vp_a, x0_v, x1_v, x0_a, x1_a)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.5, f"ODE loss did not descend: {losses[0]} -> {losses[-1]}"

    # DMD2 surrogate loss finite grad check
    x0h_v = torch.randn(1, 16, requires_grad=True)
    x0h_a = torch.randn(1, 16, requires_grad=True)
    l_dmd, info = dmd2_surrogate_loss(
        x0h_v, x0h_a, torch.randn(1, 16), torch.randn(1, 16), torch.randn(1, 16), torch.randn(1, 16)
    )
    l_dmd.backward()
    assert torch.isfinite(x0h_v.grad).all() and torch.isfinite(x0h_a.grad).all()
    print(f"  ODE loss descent {losses[0]:.4f} -> {losses[-1]:.4f} + DMD2 grad check OK ({info})")


if __name__ == "__main__":
    test_mh_moe_autograd_finite_diff()
    test_grouped_lora_zero_init_and_isolation()
    test_ode_and_dmd2_losses_descend()
    print("SHARED_BASE_LORA_UNIT_TEST_OK")
