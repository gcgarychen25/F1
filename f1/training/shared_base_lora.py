"""Shared-Base Multi-LoRA Distillation Engine for 114B MoE MAGI-2-preview (sm_80).

Holds ONE frozen 114B Base model in GPU VRAM and switches O(1) between 4 adapter banks:
  - ``"off"``:          Frozen 114B Real Teacher (no LoRA delta)
  - ``"student_high"``: High-noise Student LoRA (t in [0.5, 1.0])
  - ``"student_low"``:  Low-noise Student LoRA  (t in [0.0, 0.5))
  - ``"critic"``:       Fake-Score Critic LoRA  (Phased-DMD2)

Also installs exact runtime autograd wrappers (zero upstream edits to ``MAGI-2-preview/``)
for MAGI-2's inference-only collectives & Triton MoE forward so ``.backward()`` flows cleanly
across 8x A100-80GB (CP=8, EP=8):
  1. Differentiable Ulysses CP collectives (``batch_scatter_head_gather_seqlen`` / ``scatter_seqlen_gather_head``)
  2. Differentiable Expert-Parallel collectives (``ep_dispatch`` / ``ep_undispatch``)
  3. Exact differentiable ``SWIGLU7`` Multi-Head MoE backward (recomputing frozen expert hidden
     states on-the-fly during backward -> zero expert activation memory, exact ``dx`` & ``dprobs``
     flowing into MoE routers and ``split_linear`` LoRA!)
  4. Forces ``MHCHandler.backend = "torch"`` and bypasses ``@magi_register_custom_op`` boundaries
     during grad-enabled passes, plus per-layer gradient checkpointing (``use_reentrant=False``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ADAPTER_MODES = ("off", "student_high", "student_low", "critic")
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
SWIGLU7_BIAS = 1.0


def swiglu7_fwd_bwd(
    gate: torch.Tensor, up: torch.Tensor, grad_hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact forward & backward of MAGI-2's SWIGLU7 activation in float32.

    Matches ``inference/flash_mh_moe/triton/mh_moe_fwd.py:_swiglu7_fwd``:
        g_c = min(gate, 7.0)
        u_c = clamp(up, -7.0, 7.0)
        sig = sigmoid(1.702 * g_c)
        h   = (g_c * sig) * (u_c + 1.0)
    """
    g = gate.float()
    u = up.float()
    dh = grad_hidden.float()

    g_mask = g <= SWIGLU7_LIMIT
    g_c = g.clamp(max=SWIGLU7_LIMIT)
    u_mask = (u >= -SWIGLU7_LIMIT) & (u <= SWIGLU7_LIMIT)
    u_c = u.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)

    sig = torch.sigmoid(SWIGLU7_ALPHA * g_c)
    swish = g_c * sig
    up_shifted = u_c + SWIGLU7_BIAS
    h = swish * up_shifted

    # d(swish)/dg_c = sig * (1 + alpha * g_c * (1 - sig))
    dswish_dg = sig * (1.0 + SWIGLU7_ALPHA * g_c * (1.0 - sig))
    dgate = dh * up_shifted * dswish_dg * g_mask.to(dh.dtype)
    dup = dh * swish * u_mask.to(dh.dtype)
    return h, dgate, dup


class _DifferentiableMHMoEFwd(torch.autograd.Function):
    """Exact differentiable Multi-Head MoE with frozen expert weights (W_gate, W_up, W_down).

    Forward calls upstream Triton ``flash_mh_moe_fwd`` (or exact PyTorch fallback on CPU).
    Backward recomputes expert activations on-the-fly from frozen weights to produce exact
    ``dx_heads`` and ``dprobs`` (zero activation VRAM stored for 256 experts!).
    """

    @staticmethod
    def forward(
        ctx,
        x_heads: torch.Tensor,
        probs: torch.Tensor,
        gather_ids: torch.Tensor,
        expert_offsets: torch.Tensor,
        W_gate: torch.Tensor,
        W_up: torch.Tensor,
        W_down: torch.Tensor,
        triton_fwd_fn: Any,
    ) -> torch.Tensor:
        if triton_fwd_fn is not None and x_heads.is_cuda:
            out = triton_fwd_fn(
                x=x_heads,
                gather_ids=gather_ids,
                probs=probs,
                expert_offsets=expert_offsets,
                W_gate=W_gate,
                W_up=W_up,
                W_down=W_down,
            )
        else:
            out = _pytorch_mh_moe_fwd_ref(
                x_heads, gather_ids, probs, expert_offsets, W_gate, W_up, W_down
            )
        ctx.save_for_backward(x_heads, probs, gather_ids, expert_offsets, W_gate, W_up, W_down)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_heads, probs, gather_ids, expert_offsets, W_gate, W_up, W_down = ctx.saved_tensors
        S, H, D = x_heads.shape
        x_flat = x_heads.reshape(S * H, D)
        go_flat = grad_out.reshape(S * H, D)
        dx_flat = torch.zeros_like(x_flat, dtype=torch.float32)
        dprobs = torch.zeros_like(probs, dtype=torch.float32)

        if gather_ids.numel() == 0:
            return (
                dx_flat.to(x_heads.dtype).view(S, H, D),
                dprobs.to(probs.dtype),
                None,
                None,
                None,
                None,
                None,
                None,
            )

        compute_dtype = W_gate.dtype
        use_grouped_mm = (
            x_heads.is_cuda
            and hasattr(torch, "_grouped_mm")
            and compute_dtype in (torch.bfloat16, torch.float16)
            and W_gate.ndim == 3
            and W_gate.shape[0] == (expert_offsets.numel() - 1)
        )

        if use_grouped_mm:
            # Fast chunked CUTLASS grouped GEMM path (W1-T5b): chunks of 32 experts keep
            # temporary SWIGLU7 buffers <1.6 GiB while keeping fused CUTLASS throughput!
            CHUNK_E = 32
            offsets_cpu = expert_offsets.detach().cpu().tolist()
            num_e = len(offsets_cpu) - 1
            for e0 in range(0, num_e, CHUNK_E):
                e1 = min(e0 + CHUNK_E, num_e)
                t0 = int(offsets_cpu[e0])
                t1 = int(offsets_cpu[e1])
                if t1 <= t0:
                    continue
                offs_c = (expert_offsets[e0 + 1 : e1 + 1] - t0).to(torch.int32).contiguous()
                tok_c = gather_ids[t0:t1].long()
                p_c = probs[t0:t1].float()
                x_c = x_flat.index_select(0, tok_c).to(compute_dtype).contiguous()
                go_c = go_flat.index_select(0, tok_c).to(compute_dtype).contiguous()

                wg_c = W_gate[e0:e1]
                wu_c = W_up[e0:e1]
                wd_c = W_down[e0:e1]

                gate_pre = torch._grouped_mm(x_c, wg_c, offs=offs_c, out_dtype=compute_dtype)
                up_pre = torch._grouped_mm(x_c, wu_c, offs=offs_c, out_dtype=compute_dtype)
                del x_c

                g_f = gate_pre.float()
                u_f = up_pre.float()
                del gate_pre, up_pre
                g_mask = g_f <= SWIGLU7_LIMIT
                u_mask = (u_f >= -SWIGLU7_LIMIT) & (u_f <= SWIGLU7_LIMIT)
                g_c = g_f.clamp(max=SWIGLU7_LIMIT)
                u_c = u_f.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
                del g_f, u_f

                sig = torch.sigmoid(SWIGLU7_ALPHA * g_c)
                swish = g_c * sig
                up_shifted = u_c + SWIGLU7_BIAS
                h_c = (swish * up_shifted).to(compute_dtype)

                # Recompute forward y_c for exact dprobs = <go_c, y_c>
                y_c = torch._grouped_mm(h_c, wd_c, offs=offs_c, out_dtype=compute_dtype)
                del h_c
                dprobs[t0:t1] = (go_c.float() * y_c.float()).sum(dim=-1)
                del y_c

                # Backward into hidden -> SWIGLU7 -> gate/up -> x_c
                dy_c = (go_c.float() * p_c.unsqueeze(-1)).to(compute_dtype)
                del go_c, p_c
                dh_c = torch._grouped_mm(dy_c, wd_c.transpose(1, 2), offs=offs_c, out_dtype=compute_dtype).float()
                del dy_c

                dswish_dg = sig * (1.0 + SWIGLU7_ALPHA * g_c * (1.0 - sig))
                dgate_c = torch.where(g_mask, dh_c * up_shifted * dswish_dg, 0.0).to(compute_dtype)
                dup_c = torch.where(u_mask, dh_c * swish, 0.0).to(compute_dtype)
                del dh_c, g_c, u_c, sig, swish, up_shifted, dswish_dg, g_mask, u_mask

                dx_c = torch._grouped_mm(
                    dgate_c, wg_c.transpose(1, 2), offs=offs_c, out_dtype=compute_dtype
                ).float()
                del dgate_c
                dx_c.add_(
                    torch._grouped_mm(dup_c, wu_c.transpose(1, 2), offs=offs_c, out_dtype=compute_dtype).float()
                )
                del dup_c
                dx_flat.index_add_(0, tok_c, dx_c)
                del dx_c, tok_c
        else:
            offsets_cpu = expert_offsets.detach().cpu().tolist()
            num_e = len(offsets_cpu) - 1

            for e in range(num_e):
                start = int(offsets_cpu[e])
                end = int(offsets_cpu[e + 1])
                if end <= start:
                    continue
                tok_ids = gather_ids[start:end].long()
                p_e = probs[start:end].float()  # (n,)
                x_e = x_flat.index_select(0, tok_ids).to(compute_dtype)  # (n, D)
                go_e = go_flat.index_select(0, tok_ids).to(compute_dtype)  # (n, D)

                wg = W_gate[e]  # (D, E_dim)
                wu = W_up[e]    # (D, E_dim)
                wd = W_down[e]  # (E_dim, D)

                gate_pre = torch.matmul(x_e, wg)
                up_pre = torch.matmul(x_e, wu)

                # Recompute forward y_e for exact dprobs = <go_e, y_e>
                g_c = gate_pre.float().clamp(max=SWIGLU7_LIMIT)
                u_c = up_pre.float().clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
                h_e = (g_c * torch.sigmoid(SWIGLU7_ALPHA * g_c) * (u_c + SWIGLU7_BIAS)).to(compute_dtype)
                y_e = torch.matmul(h_e, wd)
                dprobs[start:end] = (go_e.float() * y_e.float()).sum(dim=-1)

                # Backward into hidden -> gate/up -> x_e
                dy_e = (go_e.float() * p_e.unsqueeze(-1)).to(compute_dtype)
                dh_e = torch.matmul(dy_e, wd.transpose(0, 1))
                _, dgate_e, dup_e = swiglu7_fwd_bwd(gate_pre, up_pre, dh_e)
                dx_e = torch.matmul(dgate_e.to(compute_dtype), wg.transpose(0, 1)).float() + torch.matmul(
                    dup_e.to(compute_dtype), wu.transpose(0, 1)
                ).float()
                dx_flat.index_add_(0, tok_ids, dx_e)

        return (
            dx_flat.to(x_heads.dtype).view(S, H, D),
            dprobs.to(probs.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _pytorch_mh_moe_fwd_ref(
    x_heads: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
) -> torch.Tensor:
    """Reference PyTorch SWIGLU7 Multi-Head MoE forward (for CPU unit tests / verification)."""
    S, H, D = x_heads.shape
    x_flat = x_heads.reshape(S * H, D)
    out_flat = torch.zeros_like(x_flat, dtype=torch.float32)
    offsets_cpu = expert_offsets.detach().cpu().tolist()
    for e in range(len(offsets_cpu) - 1):
        start, end = int(offsets_cpu[e]), int(offsets_cpu[e + 1])
        if end <= start:
            continue
        tok_ids = gather_ids[start:end].long()
        p_e = probs[start:end].float().unsqueeze(-1)
        x_e = x_flat.index_select(0, tok_ids).to(W_gate.dtype)
        g_c = torch.matmul(x_e, W_gate[e]).float().clamp(max=SWIGLU7_LIMIT)
        u_c = torch.matmul(x_e, W_up[e]).float().clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
        h_e = (g_c * torch.sigmoid(SWIGLU7_ALPHA * g_c) * (u_c + SWIGLU7_BIAS)).to(W_down.dtype)
        y_e = torch.matmul(h_e, W_down[e]).float() * p_e
        out_flat.index_add_(0, tok_ids, y_e)
    return out_flat.to(x_heads.dtype).view(S, H, D)


# -----------------------------------------------------------------------------
# Differentiable Distributed Collectives for MAGI-2 CP=8 & EP=8 Training
# -----------------------------------------------------------------------------


class _DiffEPDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, ep_group: Any, dispatch_fn: Any, undispatch_fn: Any) -> torch.Tensor:
        ctx.ep_group = ep_group
        ctx.undispatch_fn = undispatch_fn
        return dispatch_fn(x, ep_group=ep_group)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return ctx.undispatch_fn(grad_out.contiguous(), ep_group=ctx.ep_group), None, None, None


class _DiffEPUndispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, ep_group: Any, dispatch_fn: Any, undispatch_fn: Any) -> torch.Tensor:
        ctx.ep_group = ep_group
        ctx.dispatch_fn = dispatch_fn
        return undispatch_fn(x, ep_group=ep_group)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return ctx.dispatch_fn(grad_out.contiguous(), ep_group=ctx.ep_group), None, None, None


class _DiffUlyssesDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, sched: Any) -> torch.Tensor:
        out = sched.dispatch(x)
        ctx.sched = sched
        cp_splits = getattr(sched, "cp_split_sizes", None)
        ctx.cp_split_sizes = list(cp_splits) if cp_splits is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.cp_split_sizes is not None:
            from inference.infra.distributed import psm
            from inference.infra.parallelism.gather_scatter_primitive import (
                gather_from_context_parallel_region,
            )

            return (
                gather_from_context_parallel_region(
                    grad_out.contiguous(), ctx.cp_split_sizes, group=psm.get_parallel_group("cp")
                ),
                None,
            )
        return ctx.sched.undispatch(grad_out.contiguous()), None


class _DiffUlyssesUndispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, sched: Any) -> torch.Tensor:
        cp_splits = getattr(sched, "cp_split_sizes", None)
        ctx.cp_split_sizes = list(cp_splits) if cp_splits is not None else None
        ctx.sched = sched
        return sched.undispatch(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.cp_split_sizes is not None:
            from inference.infra.distributed import psm
            from inference.infra.parallelism.gather_scatter_primitive import (
                scatter_to_context_parallel_region,
            )

            return (
                scatter_to_context_parallel_region(
                    grad_out.contiguous(), ctx.cp_split_sizes, group=psm.get_parallel_group("cp")
                ),
                None,
            )
        out = ctx.sched.dispatch(grad_out.contiguous())
        if hasattr(ctx.sched, "_cp_split_sizes"):
            ctx.sched._cp_split_sizes = None
        return out, None


class _DiffBatchScatterHeadGatherSeqlen(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cp_split_sizes: list[int],
        cp_group: Any,
        fwd_fn: Any,
        bwd_fn: Any,
    ):
        ctx.cp_split_sizes = cp_split_sizes
        ctx.cp_group = cp_group
        ctx.bwd_fn = bwd_fn
        qo, ko, vo = fwd_fn([q, k, v], cp_split_sizes, cp_group)
        return qo.contiguous(), ko.contiguous(), vo.contiguous()

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        from einops import rearrange

        cp_size = dist.get_world_size(ctx.cp_group)
        grads = []
        for g in (dq, dk, dv):
            g_out = ctx.bwd_fn(g.contiguous(), ctx.cp_split_sizes, ctx.cp_group, async_op=False)
            g_out = rearrange(g_out, "(cp sq) hn hd -> sq (cp hn) hd", cp=cp_size).contiguous()
            grads.append(g_out)
        return grads[0], grads[1], grads[2], None, None, None, None


class _DiffScatterSeqlenGatherHead(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        out: torch.Tensor,
        cp_split_sizes: list[int],
        cp_group: Any,
        fwd_fn: Any,
        bwd_fn: Any,
    ):
        from einops import rearrange

        ctx.cp_split_sizes = cp_split_sizes
        ctx.cp_group = cp_group
        ctx.bwd_fn = bwd_fn
        cp_size = dist.get_world_size(cp_group)
        y = fwd_fn(out.contiguous(), cp_split_sizes, cp_group, async_op=False)
        return rearrange(y, "(cp sq) hn hd -> sq (cp hn) hd", cp=cp_size).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g = ctx.bwd_fn([grad_out.contiguous()], ctx.cp_split_sizes, ctx.cp_group)[0].contiguous()
        return g, None, None, None, None


# -----------------------------------------------------------------------------
# Shared-Base Multi-Adapter LoRA Modules (CustomGroupedLinear, nn.Linear, Router)
# -----------------------------------------------------------------------------


class SharedBaseModeState:
    """Shared mutable mode holder referenced by all LoRA modules for O(1) mode switching."""

    def __init__(self, mode: str = "off") -> None:
        self.mode = mode


class GroupedLoRALinear(nn.Module):
    """Wraps a frozen ``CustomGroupedLinear`` (or ``nn.Linear``) with 3 switchable LoRA banks.

    For ``num_experts == 3`` (MAGI-2 modality-specific layers), maintains independent low-rank
    ``(A_e, B_e)`` pairs per modality so video, audio, and text gradients never cross-contaminate!
    """

    def __init__(
        self,
        base: nn.Module,
        state: SharedBaseModeState,
        rank: int = 128,
        alpha: Optional[float] = None,
        critic_rank: Optional[int] = None,
        adapter_names: tuple[str, ...] = ("student_high", "student_low", "critic"),
    ) -> None:
        super().__init__()
        self.base = base
        self.state = state
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.num_experts = int(getattr(base, "num_experts", 1))
        self.adapter_names = adapter_names

        # Freeze base weights permanently
        for p in self.base.parameters():
            p.requires_grad_(False)

        ref_p = next(self.base.parameters())
        dev = ref_p.device

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scales: dict[str, float] = {}

        for name in adapter_names:
            r = int(critic_rank if (name == "critic" and critic_rank is not None) else rank)
            r = min(r, self.in_features, self.out_features)
            a_val = float(r if alpha is None else alpha)
            self.scales[name] = a_val / float(max(r, 1))

            # FP32 master adapter weights (Ampere sm_80 numerical safety)
            a_param = nn.Parameter(torch.empty((self.num_experts, r, self.in_features), device=dev, dtype=torch.float32))
            b_param = nn.Parameter(torch.zeros((self.num_experts, self.out_features, r), device=dev, dtype=torch.float32))
            for e in range(self.num_experts):
                nn.init.kaiming_uniform_(a_param[e], a=math.sqrt(5))
            self.lora_A[name] = a_param
            self.lora_B[name] = b_param

    def _resolve_splits(self, modality_dispatcher: Any) -> Optional[list[int]]:
        if self.num_experts <= 1:
            return None
        if hasattr(modality_dispatcher, "group_size_cpu"):
            return list(modality_dispatcher.group_size_cpu)
        if isinstance(modality_dispatcher, torch.Tensor):
            return [int(v) for v in modality_dispatcher.detach().cpu().tolist()]
        if isinstance(modality_dispatcher, list):
            return [int(v) for v in modality_dispatcher]
        if hasattr(modality_dispatcher, "cu_group_sizes") and modality_dispatcher.cu_group_sizes is not None:
            return [int(v) for v in torch.diff(modality_dispatcher.cu_group_sizes).detach().cpu().tolist()]
        return None

    def forward(
        self,
        input: torch.Tensor,
        output_dtype: Optional[torch.dtype] = None,
        modality_dispatcher: Any = None,
        gather_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kw: dict[str, Any] = {}
        if output_dtype is not None:
            kw["output_dtype"] = output_dtype
        if modality_dispatcher is not None:
            kw["modality_dispatcher"] = modality_dispatcher
        if gather_ids is not None:
            kw["gather_ids"] = gather_ids
        base_out = self.base(input, **kw) if kw else self.base(input)

        mode = self.state.mode
        if mode == "off" or mode not in self.lora_A:
            return base_out

        A = self.lora_A[mode]
        B = self.lora_B[mode]
        scale = self.scales[mode]
        x = input.index_select(0, gather_ids) if gather_ids is not None else input

        if self.num_experts == 1:
            a_w = A[0].to(dtype=x.dtype)
            b_w = B[0].to(dtype=x.dtype)
            delta = F.linear(F.linear(x, a_w), b_w) * scale
            return base_out + delta.to(base_out.dtype)

        m_splits = self._resolve_splits(modality_dispatcher)
        assert m_splits is not None and len(m_splits) == self.num_experts, (
            f"GroupedLoRALinear expected {self.num_experts} splits, got {m_splits}"
        )
        chunks = torch.split(x, m_splits, dim=0)
        deltas = []
        for e, ch in enumerate(chunks):
            if ch.shape[0] == 0:
                deltas.append(ch.new_empty((0, self.out_features), dtype=base_out.dtype))
            else:
                a_w = A[e].to(dtype=ch.dtype)
                b_w = B[e].to(dtype=ch.dtype)
                d_e = F.linear(F.linear(ch, a_w), b_w) * scale
                deltas.append(d_e.to(base_out.dtype))
        return base_out + torch.cat(deltas, dim=0)


class RouterLoRAAdapter(nn.Module):
    """Low-rank FP32 residual delta on ``CoreMultiHeadMoE.gate`` (shape ``[local_E, d_head]``)."""

    def __init__(
        self,
        num_local_experts: int,
        d_head: int,
        state: SharedBaseModeState,
        rank: int = 32,
        adapter_names: tuple[str, ...] = ("student_high", "student_low", "critic"),
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.state = state
        r = min(int(rank), int(num_local_experts), int(d_head))
        self.scale = 1.0
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for name in adapter_names:
            a_p = nn.Parameter(torch.empty((r, d_head), device=device, dtype=torch.float32))
            b_p = nn.Parameter(torch.zeros((num_local_experts, r), device=device, dtype=torch.float32))
            nn.init.kaiming_uniform_(a_p, a=math.sqrt(5))
            self.lora_A[name] = a_p
            self.lora_B[name] = b_p

    def delta_gate(self) -> Optional[torch.Tensor]:
        mode = self.state.mode
        if mode == "off" or mode not in self.lora_A:
            return None
        return torch.matmul(self.lora_B[mode], self.lora_A[mode]) * self.scale


@dataclass
class SharedBaseLoRAConfig:
    student_rank: int = 128
    critic_rank: int = 128
    router_rank: int = 32
    alpha: Optional[float] = None
    adapt_attention: bool = True
    adapt_moe_split_merge: bool = True
    adapt_shared_experts: bool = True
    adapt_dense_mlp: bool = True
    adapt_routers: bool = True
    adapt_io_adapters: bool = True
    enable_grad_checkpointing: bool = True


class SharedBaseLoRAController:
    """Manages O(1) adapter switching, parameter groups, and training autograd patches."""

    def __init__(self, model: nn.Module, state: SharedBaseModeState, cfg: SharedBaseLoRAConfig) -> None:
        self.model = model
        self.state = state
        self.cfg = cfg
        self.wrapped_modules: list[str] = []

    def set_mode(self, mode: str) -> None:
        assert mode in ADAPTER_MODES, f"Invalid mode {mode}; expected one of {ADAPTER_MODES}"
        self.state.mode = mode

    def adapter_parameters(self, mode: str) -> list[nn.Parameter]:
        assert mode in ("student_high", "student_low", "critic")
        params: list[nn.Parameter] = []
        for m in self.model.modules():
            if isinstance(m, (GroupedLoRALinear, RouterLoRAAdapter)):
                if mode in m.lora_A:
                    params.append(m.lora_A[mode])
                    params.append(m.lora_B[mode])
        return params

    def set_trainable_modes(self, active_modes: Iterable[str]) -> None:
        active = set(active_modes)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for mode in active:
            for p in self.adapter_parameters(mode):
                p.requires_grad_(True)

    def param_summary(self) -> dict[str, Any]:
        total_frozen = sum(p.numel() for p in self.model.parameters())
        per_bank = {
            m: sum(p.numel() for p in self.adapter_parameters(m))
            for m in ("student_high", "student_low", "critic")
        }
        return {
            "wrapped_modules": len(self.wrapped_modules),
            "total_params_local_rank": total_frozen,
            "adapter_params_per_bank_local_rank": per_bank,
            "adapter_fp32_mb_all_banks": round(sum(per_bank.values()) * 4 / (1024 ** 2), 2),
        }

    def state_dict_adapters(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, p in self.model.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                out[name] = p.detach().cpu()
        return out

    def save_adapters_distributed(
        self,
        path: Any,
        extra_rank0: Optional[dict[str, Any]] = None,
    ) -> None:
        """Save replicated LoRA banks + per-EP-rank router LoRA banks into one portable .pt file."""
        from pathlib import Path

        sd = self.state_dict_adapters()
        replicated_sd = {k: v for k, v in sd.items() if "f1_router_lora" not in k}
        router_sd = {k: v for k, v in sd.items() if "f1_router_lora" in k}

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            rank = dist.get_rank()
            world = dist.get_world_size()
            gathered: Optional[list[dict[str, torch.Tensor]]] = [None] * world if rank == 0 else None  # type: ignore[list-item]
            dist.gather_object(router_sd, gathered, dst=0)
            if rank == 0:
                assert gathered is not None
                save_obj: dict[str, Any] = dict(replicated_sd)
                if any(bool(d) for d in gathered):
                    save_obj["__f1_ep_router_lora__"] = {r: d for r, d in enumerate(gathered)}
                if extra_rank0:
                    save_obj.update(extra_rank0)
                out_p = Path(path)
                tmp_p = out_p.with_suffix(".tmp")
                torch.save(save_obj, tmp_p)
                os.replace(tmp_p, out_p)
            dist.barrier()
        else:
            save_obj = dict(replicated_sd)
            if router_sd:
                save_obj["__f1_ep_router_lora__"] = {0: router_sd}
            if extra_rank0:
                save_obj.update(extra_rank0)
            out_p = Path(path)
            tmp_p = out_p.with_suffix(".tmp")
            torch.save(save_obj, tmp_p)
            os.replace(tmp_p, out_p)

    def load_adapters_distributed(
        self,
        path: Any,
        gan_head: Optional[nn.Module] = None,
    ) -> dict[str, Any]:
        """Load replicated LoRA banks + this rank's EP-sharded router LoRA slice (+ optional GAN head)."""
        raw = torch.load(path, map_location="cpu", weights_only=False)
        assert isinstance(raw, dict), f"Expected dict checkpoint at {path}"
        sd = dict(raw)
        gan_sd = sd.pop("__f1_gan_head__", None)
        ep_router_all = sd.pop("__f1_ep_router_lora__", None)

        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        router_loaded = 0
        if isinstance(ep_router_all, dict):
            my_router = ep_router_all.get(rank) or ep_router_all.get(str(rank))
            if isinstance(my_router, dict):
                sd.update(my_router)
                router_loaded = len(my_router)

        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        gan_loaded = False
        if gan_head is not None and isinstance(gan_sd, dict):
            gan_head.load_state_dict(gan_sd, strict=True)
            gan_loaded = True
        return {
            "loaded_keys": len(sd),
            "router_keys": router_loaded,
            "unexpected_keys": len(unexpected),
            "gan_loaded": gan_loaded,
        }


def install_magi2_training_autograd_patches(model: nn.Module, enable_grad_ckpt: bool = True) -> None:
    """Enable exact differentiable backward through MAGI-2-preview (CP=8, EP=8, MH-MoE, mHC)."""
    import inference.model.magi2_preview as preview_mod
    from inference.infra.distributed import psm

    os.environ["MAGI2_MHC_BACKEND"] = "torch"
    os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"

    # 1. Switch all instantiated MHCHandlers to differentiable PyTorch backend
    for m in model.modules():
        mh = getattr(m, "mhc_handler", None)
        if mh is not None and hasattr(mh, "backend"):
            mh.backend = "torch"

    # 2. Wrap CP & EP collectives and MoE/Attention custom-op boundaries (idempotent)
    if not getattr(preview_mod, "_f1_train_autograd_patched", False):
        orig_batch_scatter = preview_mod.batch_scatter_head_gather_seqlen
        orig_scatter_gather = preview_mod.scatter_seqlen_gather_head
        orig_ep_dispatch = preview_mod.ep_dispatch
        orig_ep_undispatch = preview_mod.ep_undispatch
        orig_fa_cp = preview_mod.magi2_fa3_with_sink_cp
        orig_mh_moe_op = preview_mod.magi2_mh_moe
        orig_mh_moe_fwd = preview_mod._mh_moe_fwd

        def _patched_fa_cp(q, k, v, attn_sinks, cu_seqlens_q, cu_seqlens_k, cp_split_sizes, attn_softcap):
            if not torch.is_grad_enabled():
                return orig_fa_cp(q, k, v, attn_sinks, cu_seqlens_q, cu_seqlens_k, cp_split_sizes, attn_softcap)

            q2, k2, v2 = q.squeeze(0).bfloat16(), k.squeeze(0).bfloat16(), v.squeeze(0).bfloat16()
            sinks = None if (attn_sinks is None or attn_sinks.numel() == 0) else preview_mod._attention_sinks_for_cp(attn_sinks)
            cp_splits = cp_split_sizes.tolist() if isinstance(cp_split_sizes, torch.Tensor) else list(cp_split_sizes)

            if psm.get_world_size("cp") > 1:
                q2, k2, v2 = _DiffBatchScatterHeadGatherSeqlen.apply(
                    q2, k2, v2, cp_splits, psm.get_parallel_group("cp"), orig_batch_scatter, orig_scatter_gather
                )

            if cu_seqlens_q is not None:
                max_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
                max_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item())
                out = preview_mod._fa3_varlen_func_with_sink_inference(
                    q2,
                    k2,
                    v2,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_q,
                    max_seqlen_k=max_k,
                    softcap=attn_softcap,
                    sink=sinks,
                    sink_layout="sh",
                    deterministic=False,
                )
            else:
                out = preview_mod.fa3_func_with_sink(
                    q2.unsqueeze(0),
                    k2.unsqueeze(0),
                    v2.unsqueeze(0),
                    softcap=attn_softcap,
                    sink=sinks.unsqueeze(0) if sinks is not None else None,
                    sink_layout="sh",
                    deterministic=False,
                ).squeeze(0)

            if psm.get_world_size("cp") > 1:
                out = _DiffScatterSeqlenGatherHead.apply(
                    out, cp_splits, psm.get_parallel_group("cp"), orig_scatter_gather, orig_batch_scatter
                )
            return out

        def _patched_ep_dispatch(x, ep_group):
            if not torch.is_grad_enabled() or ep_group is None or dist.get_world_size(ep_group) == 1:
                return orig_ep_dispatch(x, ep_group=ep_group)
            return _DiffEPDispatch.apply(x, ep_group, orig_ep_dispatch, orig_ep_undispatch)

        def _patched_ep_undispatch(x, ep_group):
            if not torch.is_grad_enabled() or ep_group is None or dist.get_world_size(ep_group) == 1:
                return orig_ep_undispatch(x, ep_group=ep_group)
            return _DiffEPUndispatch.apply(x, ep_group, orig_ep_dispatch, orig_ep_undispatch)

        def _patched_mh_moe_op(x, moe_key):
            if not torch.is_grad_enabled():
                return orig_mh_moe_op(x, moe_key)
            moe_module = preview_mod._magi2_moe_registry[moe_key]
            # Mirror CoreMultiHeadMoE._forward_impl while keeping autograd connected on dummy EP ranks (ranks 6,7)
            x_heads = x.view(-1, moe_module.num_heads, moe_module.d_head)
            if moe_module.ep_pad_heads > 0:
                x_heads = torch.cat(
                    [x_heads, moe_module._ep_pad_zeros.expand(x_heads.shape[0], -1, -1)], dim=1
                )
            ep_group = psm.get_parallel_group("ep") if moe_module.ep_size > 1 else None
            if moe_module.ep_size > 1:
                x_heads = preview_mod.ep_dispatch(x_heads, ep_group=ep_group)
            if moe_module.has_real_moe_heads:
                topk_probs, topk_indices = moe_module._route(x_heads)
                out = moe_module._flash_forward(x_heads, topk_probs, topk_indices)
            else:
                # CRITICAL: x_heads * 0.0 (NOT torch.zeros_like) keeps autograd connected so
                # dummy EP ranks still enter ep_dispatch.backward() in lockstep with ranks 0..5!
                out = x_heads * 0.0
            if moe_module.ep_size > 1:
                out = preview_mod.ep_undispatch(out, ep_group=ep_group)
            if moe_module.ep_pad_heads > 0:
                out = out[:, : moe_module.num_heads, :]
            return out.reshape(-1, moe_module.num_heads * moe_module.d_head)

        def _patched_flash_forward(self, x_heads, topk_probs, topk_indices):
            gather_ids, probs, expert_offsets = preview_mod._mh_moe_global_sort(
                topk_probs=topk_probs,
                topk_indices=topk_indices,
                num_experts=self.num_experts,
            )
            if not torch.is_grad_enabled():
                return orig_mh_moe_fwd(
                    x=x_heads,
                    gather_ids=gather_ids,
                    probs=probs,
                    expert_offsets=expert_offsets,
                    W_gate=self.W_gate,
                    W_up=self.W_up,
                    W_down=self.W_down,
                )
            return _DifferentiableMHMoEFwd.apply(
                x_heads, probs, gather_ids, expert_offsets, self.W_gate, self.W_up, self.W_down, orig_mh_moe_fwd
            )

        def _patched_route(self, x_heads):
            num_heads = x_heads.size(1)
            gate_w = self.gate
            router_lora = getattr(self, "f1_router_lora", None)
            if router_lora is not None:
                dg = router_lora.delta_gate()
                if dg is not None:
                    gate_w = gate_w + dg
            gate = gate_w.view(num_heads, self.num_experts, self.d_head).float()
            router_logits = torch.einsum("shd,hed->hse", x_heads.float(), gate)
            expert_bias = self.router.expert_bias.view(num_heads, self.num_experts)
            if not torch.is_grad_enabled():
                topk_probs, topk_indices = preview_mod._mh_moe_compute_topk(
                    router_logits=router_logits,
                    top_k=self.topk,
                    score_func=self.config.score_func,
                    expert_bias=expert_bias,
                    route_norm=self.config.route_norm,
                )
                return topk_probs * self.config.route_scale, topk_indices

            # Differentiable top-k sigmoid/softmax routing matching upstream _mh_moe_compute_topk
            if self.config.score_func == "sigmoid":
                scores = torch.sigmoid(router_logits)
            else:
                scores = torch.softmax(router_logits, dim=-1)
            scores_for_choice = scores + expert_bias.unsqueeze(1)
            _, topk_indices = torch.topk(scores_for_choice, k=self.topk, dim=-1, sorted=False)
            topk_probs = torch.gather(scores, dim=-1, index=topk_indices)
            if self.config.route_norm:
                topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-20)
            return topk_probs * self.config.route_scale, topk_indices

        preview_mod.magi2_fa3_with_sink_cp = _patched_fa_cp
        preview_mod.ep_dispatch = _patched_ep_dispatch
        preview_mod.ep_undispatch = _patched_ep_undispatch
        preview_mod.magi2_mh_moe = _patched_mh_moe_op
        preview_mod.CoreMultiHeadMoE._flash_forward = _patched_flash_forward
        preview_mod.CoreMultiHeadMoE._route = _patched_route
        preview_mod._f1_train_autograd_patched = True

    # 3. Bypass @magi_compile on model.block + wrap Transformer.forward with differentiable
    #    Ulysses undispatch & out-of-place Pre/PostAdapter scatter (zero in-place view errors!)
    block = getattr(model, "block", None)
    layers = getattr(block, "layers", None) if block is not None else getattr(model, "layers", [])
    if block is not None and not getattr(block, "_f1_eager_wrapped", False):
        def _eager_block_forward(
            x: torch.Tensor,
            rope: torch.Tensor,
            varlen_handler: Any,
            modality_dispatcher: Any,
            cp_split_sizes: torch.Tensor,
        ) -> torch.Tensor:
            x = x.to(torch.bfloat16)
            x = modality_dispatcher._permute(x)
            stop_after = getattr(block, "_f1_stop_after_layer", None)
            for layer_idx, layer in enumerate(block.layers):
                if enable_grad_ckpt and torch.is_grad_enabled():
                    x = checkpoint(
                        lambda h, _l=layer: _l(h, rope, varlen_handler, modality_dispatcher, cp_split_sizes),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = layer(x, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
                tap_fn = getattr(block, "_f1_layer_tap", None)
                if tap_fn is not None:
                    tap_fn(layer_idx, x, modality_dispatcher)
                if stop_after is not None and layer_idx >= stop_after:
                    return x
            x = modality_dispatcher._inv_permute(x)
            return x

        block.forward = _eager_block_forward  # type: ignore[assignment]
        block._f1_eager_wrapped = True

    # Out-of-place PreAdapter / PostAdapter scatter when grad enabled
    pre = getattr(model, "pre_adapter", None)
    if pre is not None and not getattr(pre, "_f1_diff_wrapped", False):
        orig_pre_fwd = pre.forward

        def _diff_pre_fwd(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx):
            if not torch.is_grad_enabled():
                return orig_pre_fwd(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx)
            rope = pre.rope(coords_mapping)
            out = torch.zeros((x.shape[0], pre.adapter_dim), device=x.device, dtype=torch.float32)
            if text_idx.numel() > 0:
                txt_val = pre.text_embedder(x.index_select(0, text_idx)[:, : pre.config.text_in_channels]).float()
                out = out.index_add(0, text_idx, txt_val)
            if audio_idx.numel() > 0:
                aud_val = pre.audio_embedder(x.index_select(0, audio_idx)[:, : pre.config.audio_in_channels]).float()
                out = out.index_add(0, audio_idx, aud_val)
            if video_idx.numel() > 0:
                vid_val = pre.video_embedder(x.index_select(0, video_idx)[:, : pre.config.video_in_channels]).float()
                out = out.index_add(0, video_idx, vid_val)
            return out, rope

        pre.forward = _diff_pre_fwd  # type: ignore[assignment]
        pre._f1_diff_wrapped = True

    post = getattr(model, "post_adapter", None)
    if post is not None and not getattr(post, "_f1_diff_wrapped", False):
        orig_post_fwd = post.forward

        def _diff_post_fwd(x, video_idx, audio_idx):
            if not torch.is_grad_enabled():
                return orig_post_fwd(x, video_idx, audio_idx)
            out = torch.zeros((x.shape[0], post.final_out_dim), device=x.device, dtype=torch.float32)
            if video_idx.numel() > 0:
                xv = post.final_norm_video(x.index_select(0, video_idx).to(post.final_norm_video.weight.dtype))
                xv = post.final_linear_video(xv).to(torch.float32)
                pad_v = post.final_out_dim - post.config.video_in_channels
                if pad_v > 0:
                    xv = F.pad(xv, (0, pad_v))
                out = out.index_add(0, video_idx, xv)
            if audio_idx.numel() > 0:
                xa = post.final_norm_audio(x.index_select(0, audio_idx).to(post.final_norm_audio.weight.dtype))
                xa = post.final_linear_audio(xa).to(torch.float32)
                pad_a = post.final_out_dim - post.config.audio_in_channels
                if pad_a > 0:
                    xa = F.pad(xa, (0, pad_a))
                out = out.index_add(0, audio_idx, xa)
            return out

        post.forward = _diff_post_fwd  # type: ignore[assignment]
        post._f1_diff_wrapped = True

    # Differentiable Transformer.forward (out-of-place time splice + _DiffUlyssesUndispatch)
    if not getattr(model, "_f1_diff_transformer_wrapped", False):
        orig_model_fwd = model.forward

        def _diff_transformer_fwd(
            x: torch.Tensor,
            coords_mapping: torch.Tensor,
            modality_mapping: torch.Tensor,
            varlen_handler: Any,
            time_token_sequence: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if not torch.is_grad_enabled():
                return orig_model_fwd(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence)

            sched = preview_mod.ulysses_scheduler()
            if hasattr(sched, "_cp_split_sizes"):
                sched._cp_split_sizes = None
            x = _DiffUlyssesDispatch.apply(x, sched)
            coords_mapping = sched.dispatch(coords_mapping)
            modality_mapping = sched.dispatch(modality_mapping)
            if time_token_sequence is not None:
                time_token_sequence = sched.dispatch(time_token_sequence)
            cp_split_sizes = sched.cp_split_sizes
            cp_split_sizes_t = torch.tensor(cp_split_sizes, device=x.device, dtype=torch.long)

            time_mask = modality_mapping == preview_mod.Modality.TIME
            modality_mapping = modality_mapping.clone()
            modality_mapping[time_mask] = preview_mod.Modality.TEXT
            modality_dispatcher = preview_mod.ModalityDispatcher(modality_mapping, 3)
            video_idx = (modality_mapping == preview_mod.Modality.VIDEO).nonzero().flatten()
            audio_idx = (modality_mapping == preview_mod.Modality.AUDIO).nonzero().flatten()
            text_idx = (modality_mapping == preview_mod.Modality.TEXT).nonzero().flatten()
            time_idx = time_mask.nonzero().flatten()

            x, rope = model.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx)
            if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
                tdim = time_token_sequence.shape[-1]
                x = torch.cat([time_token_sequence.to(x.dtype), x[:, tdim:]], dim=-1)

            x = model.block(
                x,
                rope,
                varlen_handler=varlen_handler,
                modality_dispatcher=modality_dispatcher,
                cp_split_sizes=cp_split_sizes_t,
            )
            if getattr(model.block, "_f1_stop_after_layer", None) is not None:
                # Early-exit after last GAN tap layer: reset Ulysses state cleanly & skip layers 31..35/post_adapter
                if hasattr(sched, "_cp_split_sizes"):
                    sched._cp_split_sizes = None
                return x
            x_out = model.post_adapter(x, video_idx, audio_idx)
            x_out = _DiffUlyssesUndispatch.apply(x_out, sched)
            return x_out

        model.forward = _diff_transformer_fwd  # type: ignore[assignment]
        model._f1_diff_transformer_wrapped = True


def attach_shared_base_lora(
    model: nn.Module,
    cfg: Optional[SharedBaseLoRAConfig] = None,
    install_autograd_patches: bool = True,
) -> SharedBaseLoRAController:
    """Freeze base 114B weights and inject 3 switchable LoRA banks (high/low/critic)."""
    cfg = cfg or SharedBaseLoRAConfig()
    state = SharedBaseModeState(mode="off")
    ctrl = SharedBaseLoRAController(model=model, state=state, cfg=cfg)

    for p in model.parameters():
        p.requires_grad_(False)

    def _wrap_attr(parent: nn.Module, attr: str, prefix: str) -> None:
        mod = getattr(parent, attr, None)
        if mod is None or isinstance(mod, GroupedLoRALinear):
            return
        wrapped = GroupedLoRALinear(
            base=mod,
            state=state,
            rank=cfg.student_rank,
            alpha=cfg.alpha,
            critic_rank=cfg.critic_rank,
        )
        setattr(parent, attr, wrapped)
        ctrl.wrapped_modules.append(f"{prefix}.{attr}")

    # 1. PreAdapter & PostAdapter (video + audio I/O & time conditioning)
    if cfg.adapt_io_adapters:
        pre = getattr(model, "pre_adapter", None)
        if pre is not None:
            for attr in ("video_embedder", "audio_embedder"):
                _wrap_attr(pre, attr, "pre_adapter")
        post = getattr(model, "post_adapter", None)
        if post is not None:
            for attr in ("final_linear_video", "final_linear_audio"):
                _wrap_attr(post, attr, "post_adapter")

    # 2. All 40 TransformerLayers (on model.block.layers for MAGI-2-preview, or model.layers)
    block = getattr(model, "block", None)
    layer_list = getattr(block, "layers", None) if block is not None else getattr(model, "layers", [])
    for idx, layer in enumerate(layer_list or []):
        if cfg.adapt_attention and hasattr(layer, "attention"):
            for attr in ("linear_qkv", "linear_proj", "linear_g"):
                _wrap_attr(layer.attention, attr, f"layers.{idx}.attention")

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            if hasattr(mlp, "moe_mlp"):
                if cfg.adapt_moe_split_merge:
                    for attr in ("split_linear", "merge_linear"):
                        _wrap_attr(mlp, attr, f"layers.{idx}.mlp")
                if cfg.adapt_shared_experts:
                    for attr in (
                        "shared_expert_fc1",
                        "shared_expert_fc2",
                        "modality_specific_shared_expert_fc1",
                        "modality_specific_shared_expert_fc2",
                    ):
                        _wrap_attr(mlp, attr, f"layers.{idx}.mlp")
                if cfg.adapt_routers and getattr(mlp.moe_mlp, "has_real_moe_heads", True):
                    gate_p = mlp.moe_mlp.gate
                    mlp.moe_mlp.f1_router_lora = RouterLoRAAdapter(
                        num_local_experts=gate_p.shape[0],
                        d_head=gate_p.shape[1],
                        state=state,
                        rank=cfg.router_rank,
                        device=gate_p.device,
                    )
                    ctrl.wrapped_modules.append(f"layers.{idx}.mlp.moe_mlp.gate")
            elif cfg.adapt_dense_mlp:
                for attr in ("fc1", "fc2"):
                    _wrap_attr(mlp, attr, f"layers.{idx}.mlp")

    if install_autograd_patches:
        install_magi2_training_autograd_patches(model, enable_grad_ckpt=cfg.enable_grad_checkpointing)

    return ctrl


# -----------------------------------------------------------------------------
# Flow-Matching ODE Warm-Start (W1-T6) & Phased-DMD2 (W2-T1) Loss Primitives
# -----------------------------------------------------------------------------


def flow_ode_warmstart_loss(
    v_pred_video: torch.Tensor,
    v_pred_audio: torch.Tensor,
    x0_video: torch.Tensor,
    x1_video: torch.Tensor,
    x0_audio: torch.Tensor,
    x1_audio: torch.Tensor,
    lambda_audio: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rectified-flow velocity matching loss against CFG-guided Teacher (x_1 -> x_0) pair.

    With linear interpolation ``x_t = (1 - t) * x_0 + t * x_1``, target velocity is
    ``v_target = x_1 - x_0`` (identical to MAGI-2's FlowUniPC convention).
    """
    target_v = (x1_video - x0_video).float()
    target_a = (x1_audio - x0_audio).float()
    loss_v = F.mse_loss(v_pred_video.float(), target_v)
    loss_a = F.mse_loss(v_pred_audio.float(), target_a)
    total = loss_v + float(lambda_audio) * loss_a
    return total, {
        "loss_total": round(float(total.item()), 6),
        "loss_video": round(float(loss_v.item()), 6),
        "loss_audio": round(float(loss_a.item()), 6),
    }


def dmd2_surrogate_loss(
    x0_hat_video: torch.Tensor,
    x0_hat_audio: torch.Tensor,
    v_real_video: torch.Tensor,
    v_fake_video: torch.Tensor,
    v_real_audio: torch.Tensor,
    v_fake_audio: torch.Tensor,
    lambda_audio: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact stop-grad DMD2 score-difference surrogate loss (gradient = (v_real - v_fake) / norm).

    In rectified flow ``x_t = (1-t) x_0 + t eps``, ``s_fake - s_real = ((1-t)/t) * (v_real - v_fake)``.
    Minimizing ``0.5 * ||x0_hat - stop_grad(x0_hat - grad_dir)||^2`` produces exact analytical
    gradient ``dL/dx0_hat = grad_dir`` moving ``x0_hat`` toward the real Teacher distribution.
    """
    with torch.no_grad():
        # In rectified flow x_t = (1-t)x_0 + t*eps, x0 = x_t - t*v => s_real - s_fake ~ (v_fake - v_real)
        diff_v = (v_real_video - v_fake_video).float()
        norm_v = diff_v.abs().mean().clamp_min(1e-4)
        grad_v = diff_v / norm_v

        diff_a = (v_real_audio - v_fake_audio).float()
        norm_a = diff_a.abs().mean().clamp_min(1e-4)
        grad_a = diff_a / norm_a

        target_v = x0_hat_video.detach().float() - grad_v
        target_a = x0_hat_audio.detach().float() - grad_a

    loss_v = 0.5 * F.mse_loss(x0_hat_video.float(), target_v)
    loss_a = 0.5 * F.mse_loss(x0_hat_audio.float(), target_a)
    total = loss_v + float(lambda_audio) * loss_a
    return total, {
        "dmd2_loss_total": round(float(total.item()), 6),
        "dmd2_grad_norm_v": round(float(norm_v.item()), 6),
        "dmd2_grad_norm_a": round(float(norm_a.item()), 6),
    }


# -----------------------------------------------------------------------------
# Atlas-Style Zero-VRAM Multi-Layer Video+Audio Critic GAN Head (W2-T1)
# -----------------------------------------------------------------------------


class _DiffAllReduceSum(torch.autograd.Function):
    """Differentiable sum across CP ranks for exact global sequence mean pooling.

    Because every CP rank evaluates the identical scalar loss L(y) from global sum y = sum_r x_r,
    dL/dx_r = dL/dy * 1 = grad_out (exact pass-through in backward without multiplying by cp_size).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: Any) -> torch.Tensor:
        if group is None or not dist.is_available() or not dist.is_initialized():
            return x
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


def _global_masked_mean(
    h: torch.Tensor,
    mask: torch.Tensor,
    cp_group: Any = None,
) -> torch.Tensor:
    """Compute exact global mean over masked tokens across CP ranks (shape [D])."""
    m = mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
    local_sum = (h.float() * m).sum(dim=0)
    local_cnt = m.sum()
    global_sum = _DiffAllReduceSum.apply(local_sum, cp_group)
    if cp_group is not None and dist.is_available() and dist.is_initialized():
        cnt_t = local_cnt.detach().clone()
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM, group=cp_group)
    else:
        cnt_t = local_cnt.detach()
    return global_sum / cnt_t.clamp_min(1.0)


class CriticMultiLayerGANHead(nn.Module):
    """Zero-backbone-overhead multi-layer Video+Audio GAN head on Critic features (Atlas App. B.5).

    Hooks intermediate TransformerLayers of the shared 114B base (while in ``mode='critic'``),
    mean-pools Video tokens and Audio tokens separately across all CP ranks (excluding Text/Pad),
    applies parameter-free LayerNorm to each vector, concatenates them, and projects to a single
    real/fake logit via a **zero-initialized** linear layer (<1 MB total parameters).
    """

    def __init__(
        self,
        model: nn.Module,
        layer_indices: tuple[int, ...] = (14, 22, 30),
        hidden_size: Optional[int] = None,
        video_modality_id: int = 0,
        audio_modality_id: int = 1,
        cp_group: Any = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        block = getattr(model, "block", None)
        layers = getattr(block, "layers", None) if block is not None else getattr(model, "layers", None)
        assert layers is not None and len(layers) > 0, "Model must expose block.layers or layers"
        n_layers = len(layers)
        # Keep unique sorted valid layer indices (gracefully clamped for small unit-test models)
        resolved = tuple(sorted({min(max(0, int(i)), n_layers - 1) for i in layer_indices}))
        self.layer_indices = resolved
        self.video_modality_id = int(video_modality_id)
        self.audio_modality_id = int(audio_modality_id)
        self.cp_group = cp_group

        if hidden_size is None:
            # Infer hidden_size from layer attention or first parameter
            first_layer = layers[0]
            attn = getattr(first_layer, "attention", None)
            if attn is not None and hasattr(attn, "linear_proj"):
                lp = attn.linear_proj
                base_lp = getattr(lp, "base", lp)
                hidden_size = int(getattr(base_lp, "out_features", 3072))
            else:
                hidden_size = 3072
        self.hidden_size = int(hidden_size)

        # 2 vectors (video + audio) per hooked layer, projected via exact zero-init linear layer
        in_dim = 2 * len(self.layer_indices) * self.hidden_size
        self.proj = nn.Linear(in_dim, 1, bias=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

        self._capturing = False
        self._captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list[Any] = []
        # IMPORTANT: Keep block inside a plain list (NOT an nn.Module attribute!) so PyTorch
        # never registers the 114B TransformerBlock as a submodule of CriticMultiLayerGANHead!
        self._block_ref_holder: list[nn.Module] = []
        if block is not None and getattr(block, "_f1_eager_wrapped", False):
            # Attach directly to post-checkpoint layer tap so activation checkpointing
            # never strips grad_fn or double-fires hooks during backward recomputation!
            block._f1_layer_tap = self._on_layer_tap
            self._block_ref_holder.append(block)
        else:
            for idx in self.layer_indices:
                self._handles.append(layers[idx].register_forward_hook(self._make_hook(idx)))
        assert sum(p.numel() for p in self.parameters()) == in_dim + 1, (
            f"CriticMultiLayerGANHead leaked non-head parameters: {sum(p.numel() for p in self.parameters())}"
        )

    def _on_layer_tap(self, layer_idx: int, output: Any, modality_dispatcher: Any = None) -> None:
        if not self._capturing or layer_idx not in self.layer_indices:
            return
        out_t = output[0] if isinstance(output, (tuple, list)) else output
        if out_t.ndim == 3:
            h = out_t.float().mean(dim=1)
        elif out_t.ndim == 2 and out_t.shape[-1] != self.hidden_size and out_t.shape[-1] % self.hidden_size == 0:
            # MAGI-2 mHC flattens streams into [S_local, mhc_streams * hidden_size] (e.g. 4 * 3072 = 12288)
            h = out_t.float().view(out_t.shape[0], -1, self.hidden_size).mean(dim=1)
        else:
            h = out_t.float()
        mod_map = getattr(modality_dispatcher, "permuted_modality_mapping", None)
        if mod_map is None:
            vid_mask = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
            aud_mask = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
        else:
            vid_mask = mod_map == self.video_modality_id
            aud_mask = mod_map == self.audio_modality_id

        cp_grp = self.cp_group
        if cp_grp is None and dist.is_available() and dist.is_initialized():
            try:
                from inference.infra.distributed import psm

                if psm.get_world_size("cp") > 1:
                    cp_grp = psm.get_parallel_group("cp")
            except Exception:
                cp_grp = None

        v_mean = _global_masked_mean(h, vid_mask, cp_group=cp_grp)
        a_mean = _global_masked_mean(h, aud_mask, cp_group=cp_grp)
        v_norm = F.layer_norm(v_mean, (v_mean.shape[-1],), weight=None, bias=None)
        a_norm = F.layer_norm(a_mean, (a_mean.shape[-1],), weight=None, bias=None)
        self._captured[layer_idx] = (v_norm, a_norm)

    def _make_hook(self, layer_idx: int):
        def _hook(_mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            if not self._capturing:
                return
            mod_disp = None
            for a in args:
                if hasattr(a, "permuted_modality_mapping"):
                    mod_disp = a
                    break
            self._on_layer_tap(layer_idx, output, mod_disp)

        return _hook

    class _CaptureCtx:
        def __init__(self, head: "CriticMultiLayerGANHead", early_exit: bool = False) -> None:
            self.head = head
            self.early_exit = bool(early_exit)

        def __enter__(self) -> "CriticMultiLayerGANHead":
            self.head._captured.clear()
            self.head._capturing = True
            if self.early_exit and self.head._block_ref_holder:
                self.head._block_ref_holder[0]._f1_stop_after_layer = max(self.head.layer_indices)
            return self.head

        def __exit__(self, exc_type, exc, tb) -> None:
            self.head._capturing = False
            if self.head._block_ref_holder and hasattr(self.head._block_ref_holder[0], "_f1_stop_after_layer"):
                self.head._block_ref_holder[0]._f1_stop_after_layer = None

    def capture(self, early_exit: bool = False) -> "_CaptureCtx":
        return self._CaptureCtx(self, early_exit=early_exit)

    def compute_logit(self) -> torch.Tensor:
        """Compute scalar real/fake logit from the captured multi-layer Video+Audio features."""
        vecs: list[torch.Tensor] = []
        for idx in self.layer_indices:
            assert idx in self._captured, f"Missing captured features for layer {idx}"
            v_norm, a_norm = self._captured[idx]
            vecs.append(v_norm)
            vecs.append(a_norm)
        feat = torch.cat(vecs, dim=-1).to(device=self.proj.weight.device, dtype=torch.float32)
        self._captured.clear()
        return self.proj(feat).squeeze(-1)

    def remove_hooks(self) -> None:
        if self._block_ref_holder:
            blk = self._block_ref_holder[0]
            if getattr(blk, "_f1_layer_tap", None) == self._on_layer_tap:
                blk._f1_layer_tap = None
            self._block_ref_holder.clear()
        for h in self._handles:
            h.remove()
        self._handles.clear()


def gan_disc_loss_real(logit_real: torch.Tensor) -> torch.Tensor:
    """Non-saturating logistic discriminator loss on real Teacher sequences (Atlas App. B.5)."""
    return F.softplus(-logit_real.float())


def gan_disc_loss_fake(logit_fake: torch.Tensor) -> torch.Tensor:
    """Non-saturating logistic discriminator loss on Student rollouts (Atlas App. B.5)."""
    return F.softplus(logit_fake.float())


def gan_gen_loss(logit_fake: torch.Tensor) -> torch.Tensor:
    """Non-saturating logistic generator adversarial loss (Atlas App. B.5)."""
    return F.softplus(-logit_fake.float())


def dmd2_with_adv_surrogate_loss(
    x0_hat_video: torch.Tensor,
    x0_hat_audio: torch.Tensor,
    v_real_video: torch.Tensor,
    v_fake_video: torch.Tensor,
    v_real_audio: torch.Tensor,
    v_fake_audio: torch.Tensor,
    grad_adv_video: Optional[torch.Tensor] = None,
    grad_adv_audio: Optional[torch.Tensor] = None,
    lambda_audio: float = 1.5,
    lambda_adv: float = 0.003,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact combined L_G = L_DMD2 + lambda_adv * L_adv via chain-rule VJP (zero Student/Critic graph overlap)."""
    dmd_loss, info = dmd2_surrogate_loss(
        x0_hat_video, x0_hat_audio, v_real_video, v_fake_video, v_real_audio, v_fake_audio, lambda_audio=lambda_audio
    )
    total = dmd_loss
    if grad_adv_video is not None and grad_adv_audio is not None and lambda_adv > 0.0:
        adv_surr = (
            (x0_hat_video.float() * grad_adv_video.detach().float()).sum()
            + (x0_hat_audio.float() * grad_adv_audio.detach().float()).sum()
        )
        total = total + float(lambda_adv) * adv_surr
        info["adv_vjp_norm_v"] = round(float(grad_adv_video.detach().float().norm().item()), 6)
        info["adv_vjp_norm_a"] = round(float(grad_adv_audio.detach().float().norm().item()), 6)
    return total, info


# -----------------------------------------------------------------------------
# Zero-VRAM CPU-Offloaded FP32 AdamW Optimizer (with Exact Checkpoint Support)
# -----------------------------------------------------------------------------


class OffloadedAdamW:
    """Bit-exact FP32 AdamW storing optimizer moments in CPU RAM (0.0 GB GPU optimizer VRAM).

    Skips allocating first-moment ``exp_avg`` completely when ``beta1 == 0.0`` (Atlas App. B.5).
    Streams one tiny LoRA parameter (<5 MB) at a time onto GPU during step (~0.15s total).
    Implements standard PyTorch-compatible CPU ``state_dict()`` and ``load_state_dict()``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 5e-5,
        betas: tuple[float, float] = (0.0, 0.999),
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        self.param_groups: list[dict[str, Any]] = [
            {
                "params": list(params),
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "weight_decay": float(weight_decay),
                "eps": float(eps),
            }
        ]
        self._state: dict[int, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for pg in self.param_groups:
            lr = float(pg["lr"])
            beta1, beta2 = float(pg["betas"][0]), float(pg["betas"][1])
            wd = float(pg["weight_decay"])
            eps = float(pg["eps"])
            for p in pg["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                pid = id(p)
                st = self._state.get(pid)
                if st is None:
                    st = {
                        "step": 0,
                        "v": torch.zeros(p.shape, dtype=torch.float32, device="cpu"),
                    }
                    if beta1 > 0.0:
                        st["m"] = torch.zeros(p.shape, dtype=torch.float32, device="cpu")
                    self._state[pid] = st
                elif beta1 > 0.0 and "m" not in st:
                    st["m"] = torch.zeros(p.shape, dtype=torch.float32, device="cpu")
                st["step"] += 1
                t_step = st["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                v_dev = st["v"].to(device=p.device, non_blocking=True)
                v_dev.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                bc2 = 1.0 - (beta2 ** t_step)
                denom = (v_dev / bc2).sqrt_().add_(eps)

                if beta1 > 0.0:
                    m_dev = st["m"].to(device=p.device, non_blocking=True)
                    m_dev.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    bc1 = 1.0 - (beta1 ** t_step)
                    p.addcdiv_(m_dev, denom, value=-lr / bc1)
                    if m_dev.data_ptr() != st["m"].data_ptr():
                        st["m"].copy_(m_dev, non_blocking=False)
                else:
                    p.addcdiv_(g, denom, value=-lr)
                if v_dev.data_ptr() != st["v"].data_ptr():
                    st["v"].copy_(v_dev, non_blocking=False)

    def state_dict(self) -> dict[str, Any]:
        """Return portable CPU-only state dict preserving step counters and m/v buffers."""
        param_to_idx: dict[int, int] = {}
        packed_groups: list[dict[str, Any]] = []
        next_idx = 0
        for pg in self.param_groups:
            idxs: list[int] = []
            for p in pg["params"]:
                pid = id(p)
                if pid not in param_to_idx:
                    param_to_idx[pid] = next_idx
                    next_idx += 1
                idxs.append(param_to_idx[pid])
            packed_groups.append(
                {
                    "lr": float(pg["lr"]),
                    "betas": (float(pg["betas"][0]), float(pg["betas"][1])),
                    "weight_decay": float(pg["weight_decay"]),
                    "eps": float(pg["eps"]),
                    "params": idxs,
                }
            )

        packed_state: dict[int, dict[str, Any]] = {}
        for pid, idx in param_to_idx.items():
            st = self._state.get(pid)
            if st is None:
                continue
            entry: dict[str, Any] = {
                "step": int(st["step"]),
                "v": st["v"].detach().to(device="cpu", dtype=torch.float32).clone(),
            }
            if "m" in st and st["m"] is not None:
                entry["m"] = st["m"].detach().to(device="cpu", dtype=torch.float32).clone()
            packed_state[idx] = entry

        return {"state": packed_state, "param_groups": packed_groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer hyperparams, step counters, and CPU m/v buffers."""
        if not isinstance(state_dict, dict) or "state" not in state_dict or "param_groups" not in state_dict:
            raise ValueError("Invalid OffloadedAdamW state_dict: expected 'state' and 'param_groups'")
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"OffloadedAdamW param_groups length mismatch: saved={len(saved_groups)} vs current={len(self.param_groups)}"
            )

        idx_to_param: dict[int, torch.nn.Parameter] = {}
        for saved_pg, cur_pg in zip(saved_groups, self.param_groups):
            saved_idxs = saved_pg["params"]
            cur_params = cur_pg["params"]
            if len(saved_idxs) != len(cur_params):
                raise ValueError(
                    f"OffloadedAdamW param group size mismatch: saved={len(saved_idxs)} vs current={len(cur_params)}"
                )
            for idx, p in zip(saved_idxs, cur_params):
                idx_to_param[int(idx)] = p
            cur_pg["lr"] = float(saved_pg.get("lr", cur_pg["lr"]))
            if "betas" in saved_pg:
                b = saved_pg["betas"]
                cur_pg["betas"] = (float(b[0]), float(b[1]))
            cur_pg["weight_decay"] = float(saved_pg.get("weight_decay", cur_pg["weight_decay"]))
            cur_pg["eps"] = float(saved_pg.get("eps", cur_pg["eps"]))

        new_state: dict[int, dict[str, Any]] = {}
        for raw_idx, st_saved in state_dict["state"].items():
            idx = int(raw_idx)
            if idx not in idx_to_param:
                raise KeyError(f"Saved optimizer state references unknown parameter index {idx}")
            p = idx_to_param[idx]
            v_saved = st_saved["v"]
            if tuple(v_saved.shape) != tuple(p.shape):
                raise ValueError(
                    f"OffloadedAdamW 'v' shape mismatch for param {idx}: saved={tuple(v_saved.shape)} vs {tuple(p.shape)}"
                )
            entry: dict[str, Any] = {
                "step": int(st_saved["step"]),
                "v": v_saved.detach().to(device="cpu", dtype=torch.float32).clone(),
            }
            if "m" in st_saved and st_saved["m"] is not None:
                m_saved = st_saved["m"]
                if tuple(m_saved.shape) != tuple(p.shape):
                    raise ValueError(
                        f"OffloadedAdamW 'm' shape mismatch for param {idx}: saved={tuple(m_saved.shape)} vs {tuple(p.shape)}"
                    )
                entry["m"] = m_saved.detach().to(device="cpu", dtype=torch.float32).clone()
            new_state[id(p)] = entry

        self._state = new_state
