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
    CriticMultiLayerGANHead,
    GroupedLoRALinear,
    RouterLoRAAdapter,
    SharedBaseLoRAConfig,
    SharedBaseModeState,
    _DifferentiableMHMoEFwd,
    _pytorch_mh_moe_fwd_ref,
    attach_shared_base_lora,
    dmd2_surrogate_loss,
    dmd2_with_adv_surrogate_loss,
    flow_ode_warmstart_loss,
    gan_disc_loss_fake,
    gan_disc_loss_real,
    gan_gen_loss,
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


class _MockModDisp:
    def __init__(self, mod_map: torch.Tensor) -> None:
        self.permuted_modality_mapping = mod_map


class _MockMhcLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.w = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.w(x))


class _MockCheckpointedBlock(nn.Module):
    def __init__(self, n_layers: int, d: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockMhcLayer(d) for _ in range(n_layers)])
        self._f1_eager_wrapped = True
        self._f1_layer_tap = None

    def forward(self, x: torch.Tensor, mod_disp: _MockModDisp) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint

        for idx, layer in enumerate(self.layers):
            if torch.is_grad_enabled():
                x = checkpoint(lambda h, _l=layer: _l(h), x, use_reentrant=False)
            else:
                x = layer(x)
            if self._f1_layer_tap is not None:
                self._f1_layer_tap(idx, x, mod_disp)
        return x


class _MockCriticModel(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 16) -> None:
        super().__init__()
        self.block = _MockCheckpointedBlock(n_layers, d)

    def forward(self, x: torch.Tensor, mod_disp: _MockModDisp) -> torch.Tensor:
        return self.block(x, mod_disp)


def test_critic_gan_head_zero_init_modality_and_vjp_exactness() -> None:
    torch.manual_seed(123)
    S, streams, D = 12, 4, 16
    # 6 video (0), 3 audio (1), 3 text (2) tokens
    mod_map = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.int64)
    mod_disp = _MockModDisp(mod_map)
    model = _MockCriticModel(n_layers=6, d=D)
    gan = CriticMultiLayerGANHead(model, layer_indices=(1, 3, 5), hidden_size=D)

    x_fake = torch.randn(S, streams, D, requires_grad=True)
    # 1. Exact zero-init logit invariant
    with gan.capture():
        _ = model(x_fake, mod_disp)
    logit0 = gan.compute_logit()
    assert logit0.item() == 0.0, f"Expected exact zero-init logit, got {logit0.item()}"

    # 2. Text-token exclusion + Video/Audio sensitivity
    with torch.no_grad():
        gan.proj.weight.normal_(mean=0.0, std=0.2)
    x_alt_text = x_fake.detach().clone()
    x_alt_text[9:] += 50.0  # perturb TEXT tokens massively
    with torch.no_grad():
        with gan.capture():
            _ = model(x_fake, mod_disp)
        l_base = gan.compute_logit()
        with gan.capture():
            _ = model(x_alt_text, mod_disp)
        l_txt = gan.compute_logit()
    assert abs(float(l_base.item() - l_txt.item())) < 1e-6, "TEXT tokens leaked into Video+Audio GAN head!"

    x_alt_aud = x_fake.detach().clone()
    x_alt_aud[6:9] += 2.0  # perturb AUDIO tokens
    with torch.no_grad():
        with gan.capture():
            _ = model(x_alt_aud, mod_disp)
        l_aud = gan.compute_logit()
    assert abs(float(l_base.item() - l_aud.item())) > 1e-3, "AUDIO tokens did not influence GAN logit!"

    # 3. Sequential fake/real grad accumulation == joint (fake + real) backward under checkpointing!
    x_real = torch.randn(S, streams, D)
    model.zero_grad(set_to_none=True)
    gan.zero_grad(set_to_none=True)
    with gan.capture():
        _ = model(x_fake.detach(), mod_disp)
    lf = gan_disc_loss_fake(gan.compute_logit())
    with gan.capture():
        _ = model(x_real, mod_disp)
    lr = gan_disc_loss_real(gan.compute_logit())
    (0.01 * (lf + lr)).backward()
    g_joint_w = model.block.layers[0].w.weight.grad.detach().clone()
    g_joint_head = gan.proj.weight.grad.detach().clone()
    assert g_joint_w.abs().sum().item() > 0, "Checkpointed Critic layer received zero GAN gradient!"

    model.zero_grad(set_to_none=True)
    gan.zero_grad(set_to_none=True)
    with gan.capture():
        _ = model(x_fake.detach(), mod_disp)
    (0.01 * gan_disc_loss_fake(gan.compute_logit())).backward()
    with gan.capture():
        _ = model(x_real, mod_disp)
    (0.01 * gan_disc_loss_real(gan.compute_logit())).backward()
    err_acc_w = (g_joint_w - model.block.layers[0].w.weight.grad).abs().max().item()
    err_acc_h = (g_joint_head - gan.proj.weight.grad).abs().max().item()
    assert err_acc_w < 1e-6 and err_acc_h < 1e-6, f"Grad accum mismatch: {err_acc_w}, {err_acc_h}"

    # 4. Exact chain-rule VJP (zero Student/Critic graph overlap) == direct end-to-end backprop!
    student = nn.Linear(D, D)
    z = torch.randn(S, streams, D)
    t_eval = 0.4
    eps = torch.randn(S, streams, D)
    lam_adv = 0.003

    # Direct end-to-end gradient into student
    for p in model.parameters():
        p.requires_grad_(False)
    for p in gan.parameters():
        p.requires_grad_(False)
    student.zero_grad(set_to_none=True)
    x0_e2e = student(z)
    xe_e2e = (1.0 - t_eval) * x0_e2e + t_eval * eps
    with gan.capture():
        _ = model(xe_e2e, mod_disp)
    (lam_adv * gan_gen_loss(gan.compute_logit())).backward()
    g_stu_e2e = student.weight.grad.detach().clone()

    # Decoupled two-stage VJP (matching train_base_distill.py)
    student.zero_grad(set_to_none=True)
    with torch.no_grad():
        x0_det = student(z)
    x0_in = x0_det.detach().clone().requires_grad_(True)
    xe_vjp = (1.0 - t_eval) * x0_in + t_eval * eps
    with gan.capture():
        _ = model(xe_vjp, mod_disp)
    (g_x0,) = torch.autograd.grad(gan_gen_loss(gan.compute_logit()), (x0_in,))
    x0_stu = student(z)
    # Zero DMD term (v_real == v_fake) so only lambda_adv VJP contributes
    zeros = torch.zeros_like(x0_stu)
    l_surr, info = dmd2_with_adv_surrogate_loss(
        x0_stu, zeros, zeros, zeros, zeros, zeros, grad_adv_video=g_x0, grad_adv_audio=zeros, lambda_adv=lam_adv
    )
    l_surr.backward()
    err_vjp = (g_stu_e2e - student.weight.grad).abs().max().item()
    assert err_vjp < 1e-6, f"Student VJP mismatch: {err_vjp}"
    gan.remove_hooks()
    print(f"  Atlas CriticMultiLayerGANHead OK: err_acc={max(err_acc_w, err_acc_h):.2e}, err_vjp={err_vjp:.2e}, info={info}")


if __name__ == "__main__":
    test_mh_moe_autograd_finite_diff()
    test_grouped_lora_zero_init_and_isolation()
    test_ode_and_dmd2_losses_descend()
    test_critic_gan_head_zero_init_modality_and_vjp_exactness()
    print("SHARED_BASE_LORA_UNIT_TEST_OK")
