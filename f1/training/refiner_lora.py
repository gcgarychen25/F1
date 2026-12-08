"""1080p Refiner (magi2_refiner) cp=8 Shared-Base LoRA & sm_80 Autograd Module (W1-T7).

Enables 1-2 step CFG=1 + tighter 3D block-grid window distillation of the 13 GB
30-layer dense ``magi2_refiner`` across ``cp=8`` (required for 514,080-token activations
on A100-80GB) with zero upstream code mutations.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from f1.training.shared_base_lora import (
    GroupedLoRALinear,
    SharedBaseLoRAConfig,
    SharedBaseLoRAController,
    SharedBaseModeState,
    _DiffBatchScatterHeadGatherSeqlen,
    _DiffScatterSeqlenGatherHead,
)


def install_refiner_training_autograd_patches(model: nn.Module, enable_grad_ckpt: bool = True) -> None:
    """Bypass @magi_register_custom_op and wrap Ulysses CP collectives for magi2_refiner backward."""
    import inference.model.magi2_refiner as refiner_mod
    from inference.infra.distributed import psm

    os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"

    if not getattr(refiner_mod, "_f1_refiner_autograd_patched", False):
        orig_batch_scatter = refiner_mod.batch_scatter_head_gather_seqlen
        orig_scatter_gather = refiner_mod.scatter_seqlen_gather_head
        orig_flex_cp = refiner_mod.flex_flash_attn_with_cp

        def _patched_flex_cp(
            q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge, sparse_load, cp_split_sizes
        ):
            if not torch.is_grad_enabled():
                return orig_flex_cp(
                    q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge, sparse_load, cp_split_sizes
                )

            q2 = q.to(torch.bfloat16).squeeze(0)
            k2 = k.to(torch.bfloat16).squeeze(0)
            v2 = v.to(torch.bfloat16).squeeze(0)
            cp_splits = cp_split_sizes.tolist() if isinstance(cp_split_sizes, torch.Tensor) else list(cp_split_sizes)

            if psm.get_world_size("cp") > 1:
                q2, k2, v2 = _DiffBatchScatterHeadGatherSeqlen.apply(
                    q2, k2, v2, cp_splits, psm.get_parallel_group("cp"), orig_batch_scatter, orig_scatter_gather
                )

            out, _ = refiner_mod._custom_flex_flash_attn_func(q2, k2, v2, q_ranges, k_ranges)

            if psm.get_world_size("cp") > 1:
                out = _DiffScatterSeqlenGatherHead.apply(
                    out, cp_splits, psm.get_parallel_group("cp"), orig_scatter_gather, orig_batch_scatter
                )
            return out

        refiner_mod.flex_flash_attn_with_cp = _patched_flex_cp
        refiner_mod._f1_refiner_autograd_patched = True

    if enable_grad_ckpt:
        block = getattr(model, "block", None)
        layer_list = getattr(block, "layers", None) if block is not None else getattr(model, "layers", [])
        for layer in layer_list or []:
            if getattr(layer, "_f1_ckpt_wrapped", False):
                continue
            orig_fwd = layer.forward

            def _make_ckpt_fwd(fn):
                def _wrapped(*args, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                    return fn(*args, **kwargs)
                return _wrapped

            layer.forward = _make_ckpt_fwd(orig_fwd)  # type: ignore[assignment]
            layer._f1_ckpt_wrapped = True


def attach_refiner_lora(
    model: nn.Module,
    rank: int = 128,
    alpha: Optional[float] = None,
    enable_grad_ckpt: bool = True,
) -> SharedBaseLoRAController:
    """Attach switchable ``student_low`` / ``critic`` LoRA banks onto 30-layer dense magi2_refiner."""
    cfg = SharedBaseLoRAConfig(
        student_rank=rank,
        critic_rank=rank,
        alpha=alpha,
        adapt_routers=False,
        enable_grad_checkpointing=enable_grad_ckpt,
    )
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
            rank=rank,
            alpha=alpha,
            critic_rank=rank,
            adapter_names=("student_low", "critic"),
        )
        setattr(parent, attr, wrapped)
        ctrl.wrapped_modules.append(f"{prefix}.{attr}")

    block = getattr(model, "block", None)
    layer_list = getattr(block, "layers", None) if block is not None else getattr(model, "layers", [])
    for idx, layer in enumerate(layer_list or []):
        if hasattr(layer, "attention"):
            for attr in ("linear_qkv", "linear_proj", "linear_g"):
                _wrap_attr(layer.attention, attr, f"refiner.layers.{idx}.attention")
        if hasattr(layer, "mlp"):
            for attr in ("fc1", "fc2", "linear_fc1", "linear_fc2"):
                _wrap_attr(layer.mlp, attr, f"refiner.layers.{idx}.mlp")

    install_refiner_training_autograd_patches(model, enable_grad_ckpt=enable_grad_ckpt)
    return ctrl
