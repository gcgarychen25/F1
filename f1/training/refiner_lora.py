"""1080p Refiner (magi2_refiner) cp=8 Shared-Base LoRA & sm_80 Autograd Module (W1-T7).

Enables direct 1-step CFG=1 + locked (1,1,1) 3D block-grid window distillation of
the 13 GB 30-layer dense ``magi2_refiner`` across ``cp=8`` (required for 514,080-token
activations on A100-80GB) with zero upstream code mutations, plus zero-overhead
weight merging for fast 1-step inference.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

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
    _DiffUlyssesDispatch,
    _DiffUlyssesUndispatch,
)


class _SliceModalityDispatcher:
    """Bit-exact modality dispatcher for a contiguous token slice of a sorted sequence."""

    def __init__(self, splits: list[int]) -> None:
        self._splits = splits

    @property
    def group_size_cpu(self) -> list[int]:
        return list(self._splits)

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(x, self._splits, dim=0))

    def undispatch(self, *processed_groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(list(processed_groups), dim=0)


def _slice_modality_splits(full_splits: list[int], start: int, end: int) -> list[int]:
    out: list[int] = []
    cur = 0
    for sz in full_splits:
        lo = max(start, cur)
        hi = min(end, cur + sz)
        out.append(max(0, hi - lo))
        cur += sz
    return out


def install_refiner_training_autograd_patches(
    model: nn.Module,
    enable_grad_ckpt: bool = True,
    mlp_chunk_tokens: int = 16384,
) -> None:
    """Bypass @torch.compile / @magi_register_custom_op and wrap Ulysses CP collectives for magi2_refiner backward."""
    import inference.model.magi2_refiner as refiner_mod
    from inference.infra.distributed import psm

    os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"
    os.environ["F1_REFINER_TRAIN"] = "1"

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

    # Eager TransformerBlock forward passing only tensor `x` to activation checkpointing
    block = getattr(model, "block", None)
    if block is not None and not getattr(block, "_f1_refiner_block_wrapped", False):
        def _eager_refiner_block_forward(
            x,
            rope,
            permute_mapping,
            inv_permute_mapping,
            varlen_handler,
            local_attn_handler,
            modality_dispatcher,
            cp_split_sizes,
        ):
            for layer in block.layers:
                if enable_grad_ckpt and torch.is_grad_enabled():
                    x = checkpoint(
                        lambda h, _l=layer: _l(
                            h,
                            rope,
                            permute_mapping,
                            inv_permute_mapping,
                            varlen_handler,
                            local_attn_handler,
                            modality_dispatcher,
                            cp_split_sizes,
                        ),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = layer(
                        x,
                        rope,
                        permute_mapping,
                        inv_permute_mapping,
                        varlen_handler,
                        local_attn_handler,
                        modality_dispatcher,
                        cp_split_sizes,
                    )
            return x

        block.forward = _eager_refiner_block_forward  # type: ignore[assignment]
        block._f1_refiner_block_wrapped = True

        # Bit-exact token-chunked checkpointed MLP wrapper: at 1080p (S_local=64,260),
        # unchunked FP32 swiglu7 allocates ~21 GiB simultaneously while Attention activations
        # are live; 16K-token chunks cut MLP transient peak to ~5.2 GiB (-16 GiB VRAM!).
        if enable_grad_ckpt and mlp_chunk_tokens > 0:
            for layer in block.layers:
                mlp = getattr(layer, "mlp", None)
                if mlp is None or getattr(mlp, "_f1_chunked_mlp_wrapped", False):
                    continue
                orig_mlp_fwd = mlp.forward

                def _make_chunked_mlp(fn):
                    def _chunked_mlp_fwd(x: torch.Tensor, modality_dispatcher: Any) -> torch.Tensor:
                        if not torch.is_grad_enabled() or x.shape[0] <= mlp_chunk_tokens:
                            return fn(x, modality_dispatcher)
                        full_splits = (
                            list(modality_dispatcher.group_size_cpu)
                            if modality_dispatcher is not None and hasattr(modality_dispatcher, "group_size_cpu")
                            else None
                        )
                        outs: list[torch.Tensor] = []
                        n_tok = int(x.shape[0])
                        for s0 in range(0, n_tok, mlp_chunk_tokens):
                            s1 = min(s0 + mlp_chunk_tokens, n_tok)
                            xc = x[s0:s1]
                            sub_md = (
                                _SliceModalityDispatcher(_slice_modality_splits(full_splits, s0, s1))
                                if full_splits is not None
                                else modality_dispatcher
                            )
                            outs.append(
                                checkpoint(
                                    lambda c, _md=sub_md: fn(c, _md),
                                    xc,
                                    use_reentrant=False,
                                )
                            )
                        return torch.cat(outs, dim=0)

                    return _chunked_mlp_fwd

                mlp.forward = _make_chunked_mlp(orig_mlp_fwd)  # type: ignore[assignment]
                mlp._f1_chunked_mlp_wrapped = True

    # Out-of-place PostAdapter scatter when grad enabled (avoids in-place view errors)
    post = getattr(model, "post_adapter", None)
    if post is not None and not getattr(post, "_f1_refiner_post_wrapped", False):
        orig_post_fwd = post.forward

        def _diff_refiner_post_fwd(x: torch.Tensor, video_mask: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
            if not torch.is_grad_enabled():
                return orig_post_fwd(x, video_mask, audio_mask)
            out_ch = max(int(post.config.video_in_channels), int(post.config.audio_in_channels))
            x_out = torch.zeros((x.shape[0], out_ch), device=x.device, dtype=torch.float32)
            vid_idx = torch.nonzero(video_mask, as_tuple=False).squeeze(-1)
            if vid_idx.numel() > 0:
                xv = x.index_select(0, vid_idx).to(post.final_norm_video.weight.dtype)
                xv = post.final_linear_video(post.final_norm_video(xv)).float()
                if xv.shape[1] < out_ch:
                    xv = torch.nn.functional.pad(xv, (0, out_ch - xv.shape[1]))
                x_out = x_out.index_add(0, vid_idx, xv)
            aud_idx = torch.nonzero(audio_mask, as_tuple=False).squeeze(-1)
            if aud_idx.numel() > 0:
                xa = x.index_select(0, aud_idx).to(post.final_norm_audio.weight.dtype)
                xa = post.final_linear_audio(post.final_norm_audio(xa)).float()
                if xa.shape[1] < out_ch:
                    xa = torch.nn.functional.pad(xa, (0, out_ch - xa.shape[1]))
                x_out = x_out.index_add(0, aud_idx, xa)
            return x_out.to(x.dtype)

        post.forward = _diff_refiner_post_fwd  # type: ignore[assignment]
        post._f1_refiner_post_wrapped = True

    # Bypass @torch.compile on Transformer.forward & wrap Ulysses dispatch/undispatch in autograd
    if not getattr(model, "_f1_refiner_fwd_wrapped", False):
        orig_model_fwd = model.forward

        def _diff_refiner_model_fwd(
            x: torch.Tensor,
            coords_mapping: torch.Tensor,
            modality_mapping: torch.Tensor,
            varlen_handler: Any,
            local_attn_handler: Any,
        ) -> torch.Tensor:
            if not torch.is_grad_enabled():
                return orig_model_fwd(x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler)
            sched = refiner_mod.ulysses_scheduler()
            if hasattr(sched, "_cp_split_sizes"):
                sched._cp_split_sizes = None
            x = _DiffUlyssesDispatch.apply(x, sched)
            coords_mapping = sched.dispatch(coords_mapping)
            modality_mapping = sched.dispatch(modality_mapping)
            cp_split_sizes = sched.cp_split_sizes

            modality_dispatcher = refiner_mod.ModalityDispatcher(modality_mapping, 3)
            permute_mapping = modality_dispatcher.permute_mapping
            inv_permute_mapping = modality_dispatcher.inv_permute_mapping
            video_mask = modality_mapping == refiner_mod.Modality.VIDEO
            audio_mask = modality_mapping == refiner_mod.Modality.AUDIO
            text_mask = modality_mapping == refiner_mod.Modality.TEXT

            x, rope = model.pre_adapter(x, coords_mapping, video_mask, audio_mask, text_mask)
            x = x.to(model.config.params_dtype)
            x = refiner_mod.ModalityDispatcher.permute(x, permute_mapping)
            x = model.block(
                x,
                rope,
                permute_mapping=permute_mapping,
                inv_permute_mapping=inv_permute_mapping,
                varlen_handler=varlen_handler,
                local_attn_handler=local_attn_handler,
                modality_dispatcher=modality_dispatcher,
                cp_split_sizes=cp_split_sizes,
            )
            x = refiner_mod.ModalityDispatcher.inv_permute(x, inv_permute_mapping)
            x_out = model.post_adapter(x, video_mask, audio_mask)
            return _DiffUlyssesUndispatch.apply(x_out, sched)

        model.forward = _diff_refiner_model_fwd  # type: ignore[assignment]
        model._f1_refiner_fwd_wrapped = True


def attach_refiner_lora(
    model: nn.Module,
    rank: int = 128,
    alpha: Optional[float] = None,
    enable_grad_ckpt: bool = True,
    install_autograd_patches: bool = True,
    include_critic: bool = False,
) -> SharedBaseLoRAController:
    """Attach switchable ``student_low`` (and optional ``critic``) LoRA banks onto 30-layer dense magi2_refiner."""
    cfg = SharedBaseLoRAConfig(
        student_rank=rank,
        critic_rank=rank,
        alpha=alpha,
        adapt_routers=False,
        enable_grad_checkpointing=enable_grad_ckpt,
    )
    state = SharedBaseModeState(mode="off")
    ctrl = SharedBaseLoRAController(model=model, state=state, cfg=cfg)
    adapter_names: tuple[str, ...] = ("student_low", "critic") if include_critic else ("student_low",)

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
            adapter_names=adapter_names,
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
            for attr in ("up_gate_proj", "down_proj", "fc1", "fc2", "linear_fc1", "linear_fc2"):
                _wrap_attr(layer.mlp, attr, f"refiner.layers.{idx}.mlp")

    if install_autograd_patches:
        install_refiner_training_autograd_patches(model, enable_grad_ckpt=enable_grad_ckpt)
    return ctrl


def merge_refiner_lora_into_model(
    model: nn.Module,
    ckpt_path: Path | str,
    mode: str = "student_low",
    alpha: Optional[float] = None,
) -> int:
    """Fuse a trained Refiner LoRA checkpoint directly into BaseLinear/NativeMoELinear weights.

    Preserves 100% of upstream @torch.compile + flex_attention inference speed with zero LoRA overhead.
    """
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert isinstance(sd, dict), f"Expected dict state_dict at {ckpt_path}"
    named_mods = dict(model.named_modules())

    a_suffix = f".lora_A.{mode}"
    b_suffix = f".lora_B.{mode}"
    merged = 0

    with torch.no_grad():
        for k, a_val in sd.items():
            if not k.endswith(a_suffix):
                continue
            prefix = k[: -len(a_suffix)]
            b_key = prefix + b_suffix
            if b_key not in sd:
                continue
            target_mod = named_mods.get(prefix)
            if target_mod is None or not hasattr(target_mod, "weight"):
                continue
            b_val = sd[b_key]
            # A: [E, r, in_features], B: [E, out_features, r]
            num_e, r, _ = a_val.shape
            scale = float(r if alpha is None else alpha) / float(max(r, 1))
            w = target_mod.weight
            dev = w.device
            a_f = a_val.to(device=dev, dtype=torch.float32)
            b_f = b_val.to(device=dev, dtype=torch.float32)
            # [E, out_features, in_features] -> [E * out_features, in_features]
            delta = torch.bmm(b_f, a_f).reshape(-1, a_f.shape[-1]) * scale
            assert delta.shape == w.shape, f"Shape mismatch merging {prefix}: {delta.shape} vs {w.shape}"
            w.copy_((w.float() + delta).to(dtype=w.dtype))
            merged += 1

    assert merged > 0, f"No Refiner LoRA keys matching mode={mode!r} were merged from {ckpt_path}!"
    return merged
