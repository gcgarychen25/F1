#!/usr/bin/env python3
"""Production Multi-Node Trainer for F1 Base DiT Distillation (W1-T6 ODE Warm-Start & W2-T1 Phased-DMD2).

Supports both stages cleanly on top of ONE frozen 114B magi2_preview (CP=8, EP=8):
  - ``--stage warmstart`` (W1-T6): Trains ``student_high`` (t in [0.5, 1.0]) and ``student_low``
    (t in [0.0, 0.5)) LoRA banks via CFG=1 rectified-flow velocity matching against saved
    Teacher ``(x_1, x_0)`` latent traces from ``W1-T4``.
  - ``--stage dmd2`` (W2-T1): Prompt-only Joint Sparse-Aware Phased-DMD2 + AV-Sync distillation
    alternating Critic updates (``mode="critic"``) and Phased Student updates
    (``student_high`` -> ``student_low`` rollout vs frozen Real Teacher ``mode="off"`` with CFG),
    optionally co-training under ``audio_preserving`` 3D Tile Sparse Attention!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

BASE_DIR = Path(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")))
REPO_DIR = Path(os.environ.get("MAGI2_REPO_DIR", str(BASE_DIR / "MAGI-2-preview")))

_SCRIPT_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_SCRIPT_ROOT), str(REPO_DIR), str(BASE_DIR / "scripts"), str(BASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from f1.training.shared_base_lora import OffloadedAdamW  # noqa: E402


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _broadcast_tensor(t: torch.Tensor | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    rank = dist.get_rank()
    ndim_t = torch.zeros(1, dtype=torch.int64, device=device)
    if rank == 0:
        assert t is not None
        t = t.to(device=device, dtype=dtype).contiguous()
        ndim_t[0] = t.ndim
    dist.broadcast(ndim_t, src=0)
    ndim = int(ndim_t.item())
    shape_t = torch.zeros(ndim, dtype=torch.int64, device=device)
    if rank == 0:
        shape_t[:] = torch.tensor(list(t.shape), dtype=torch.int64, device=device)
    dist.broadcast(shape_t, src=0)
    shape = tuple(int(x) for x in shape_t.tolist())
    if rank != 0:
        t = torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(t, src=0)
    return t


def _run_staggered(fn, *args):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "4"))
    res = None
    for lr in range(local_world):
        if local_rank == lr:
            res = fn(*args)
        dist.barrier()
    return res


def _build_b1_input(
    data_proxy: Any,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    txt_emb: torch.Tensor,
    t_norm_scalar: float,
    device: torch.device,
) -> tuple[Any, ...]:
    from inference.pipeline.preview_data_proxy import ModelInput

    _, _, vt, vh, vw = x_v.shape
    at = x_a.shape[1]
    t_norm = torch.tensor([t_norm_scalar], device=device, dtype=torch.float32)
    ptv = t_norm.view(1, 1, 1, 1, 1).expand(1, 1, vt, vh, vw).clone()
    pta = t_norm.view(1, 1, 1).expand(1, at, 1).clone()
    ref_a = torch.zeros((1, 0, 64), device=device, dtype=torch.float32)
    ref_v = torch.empty_like(x_v)
    mi = ModelInput(
        x_t=x_v,
        audio_x_t=x_a,
        audio_feat_len=torch.tensor([at], device=device),
        txt_feat=txt_emb,
        txt_feat_len=torch.tensor([txt_emb.shape[1]], device=device),
        t=t_norm,
        per_token_video_t=ptv,
        per_token_audio_t=pta,
        ref_audio_feat=ref_a,
        ref_audio_feat_len=torch.tensor([0], device=device),
        ref_video_feat=ref_v,
        ref_video_feat_len=torch.tensor([0], device=device),
        ref_image_feat=None,
        ref_image_feat_len=None,
        ref_image_special_token_embedding=None,
    )
    return data_proxy.process_input(mi)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 50) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Base DiT Shared-Base Multi-LoRA Trainer")
    parser.add_argument("--stage", choices=["warmstart", "dmd2"], required=True)
    parser.add_argument("--traces-dir", type=Path, required=True, help="Dir containing *_latents.pt Teacher traces")
    parser.add_argument("--emb-dir", type=Path, default=BASE_DIR / "cache/text_embs_skip2")
    parser.add_argument("--null-emb-pt", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--init-adapter-pt", type=Path, default=None, help="Optional W1-T6 warm-start checkpoint")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5, help="Student LoRA LR (Atlas: higher than critic_lr)")
    parser.add_argument("--critic-lr", type=float, default=2e-5, help="Critic LoRA LR (Atlas App. B.5 asymmetric)")
    parser.add_argument("--adv-lr", type=float, default=2e-4, help="Zero-init Critic GAN head LR (Atlas App. B.5)")
    parser.add_argument("--adam-beta1", type=float, default=-1.0, help="Auto: 0.0 in dmd2 (Atlas App. B.5), 0.9 in warmstart")
    parser.add_argument("--adam-beta2", type=float, default=-1.0, help="Auto: 0.999 in dmd2, 0.95 in warmstart")
    parser.add_argument("--critic-steps-per-student", type=int, default=5, help="Atlas 5:1 Critic:Student update cadence in dmd2")
    parser.add_argument("--p-t1", type=float, default=0.15, help="Atlas Tab. H5 explicit pure-noise (t=1.0) prob in warmstart")
    parser.add_argument("--lambda-audio", type=float, default=1.5)
    parser.add_argument("--disable-critic-gan", action="store_true", help="Disable Atlas zero-VRAM multi-layer Critic GAN head in dmd2")
    parser.add_argument("--gan-layers", type=str, default="14,22,30", help="Comma-separated Critic layers tapped by GAN head")
    parser.add_argument("--lambda-adv", type=float, default=0.003, help="Atlas App. B.5 generator adversarial loss weight")
    parser.add_argument("--lambda-disc", type=float, default=0.01, help="Atlas App. B.5 critic discriminator loss weight")
    parser.add_argument("--rollout-steps", type=int, default=8, help="Student inference steps for DMD2 consistency-jump rollout")
    parser.add_argument("--sparse-mode", choices=["none", "audio_preserving"], default="none")
    parser.add_argument(
        "--sparse-curriculum-start",
        type=float,
        default=-1.0,
        help="Optional fraction in [0,1) (e.g. 0.7) to train Dense first then switch to audio_preserving AP79",
    )
    parser.add_argument("--sparse-rt", type=int, default=3)
    parser.add_argument("--sparse-rh", type=int, default=1)
    parser.add_argument("--sparse-rw", type=int, default=2)
    parser.add_argument("--prompts-json", type=Path, default=None, help="Optional large prompt pool (e.g. f1_train10k.json) for prompt-only DMD2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto-resume", action="store_true", help="Resume from latest complete ckpt_step* checkpoint in --save-dir")
    parser.add_argument("--max-checkpoints", type=int, default=2, help="Max rolling ckpt_step* checkpoints to keep on disk")
    parser.add_argument("--wall-budget-seconds", type=int, default=0, help="Optional explicit wall-clock budget in seconds (0 = SLURM_JOB_END_TIME only)")
    parser.add_argument("--exit-margin-seconds", type=int, default=600, help="Minimum safety reserve seconds before wall-clock deadline")
    parser.add_argument("--no-divergence-abort", action="store_true", help="Warn instead of aborting on NaN/Inf or loss explosion")
    args = parser.parse_args()

    os.environ["MAGI2_MHC_BACKEND"] = "torch"
    os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"

    import sm80_patch
    import sparse_attn_patch
    from f1.training.hpc_safety import (
        Step10ETAChecker,
        WallClockGuard,
        atomic_relative_symlink,
        atomic_torch_save,
        atomic_write_json,
        check_divergence,
        commit_checkpoint_dir,
        find_latest_complete_checkpoint,
        gather_offloaded_adamw_state,
        load_offloaded_adamw_state,
        prepare_tmp_checkpoint_dir,
        prune_old_checkpoints,
    )
    from f1.training.shared_base_lora import (
        CriticMultiLayerGANHead,
        SharedBaseLoRAConfig,
        attach_shared_base_lora,
        dmd2_with_adv_surrogate_loss,
        flow_ode_warmstart_loss,
        gan_disc_loss_fake,
        gan_disc_loss_real,
        gan_gen_loss,
    )

    sm80_patch.apply_sm80_patches()

    from inference.common.magi2_config import load_config
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model
    from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel
    from inference.pipeline.preview_data_proxy import Magi2DataProxy

    config = load_config(str(REPO_DIR / "configs/magi2_preview.json"))
    if not dist.is_initialized():
        dist.init_process_group(backend=config.engine_config.distributed_backend)
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    torch.cuda.set_device(local_rank)
    initialize_model_parallel(
        cp_size=config.engine_config.cp_size,
        distributed_timeout_minutes=config.engine_config.distributed_timeout_minutes,
    )
    if config.engine_config.ep_size > 1:
        initialize_expert_parallel(config.engine_config.ep_size)

    rank = dist.get_rank()
    device = torch.device(f"cuda:{local_rank}")

    if args.sparse_mode != "none" and args.sparse_curriculum_start < 0.0:
        sparse_attn_patch.configure_base_sparse_attention(
            mode=args.sparse_mode, rt=args.sparse_rt, rh=args.sparse_rh, rw=args.sparse_rw
        )
    sparse_activated = args.sparse_mode != "none" and args.sparse_curriculum_start < 0.0

    model = _run_staggered(load_magi2_model, config)
    model.to(device)
    lora_cfg = SharedBaseLoRAConfig(
        student_rank=args.rank,
        critic_rank=args.rank,
        router_rank=32,
        enable_grad_checkpointing=True,
    )
    ctrl = attach_shared_base_lora(model, cfg=lora_cfg, install_autograd_patches=True)

    use_critic_gan = (args.stage == "dmd2") and (not args.disable_critic_gan)
    gan_layers = tuple(int(x.strip()) for x in args.gan_layers.split(",") if x.strip())
    gan_head = (
        CriticMultiLayerGANHead(model, layer_indices=gan_layers, device=device)
        if use_critic_gan
        else None
    )

    resume_dir_list: list[str] = [""]
    if args.auto_resume and rank == 0:
        found_ckpt = find_latest_complete_checkpoint(args.save_dir, stage=args.stage)
        if found_ckpt is not None:
            resume_dir_list[0] = str(found_ckpt[0])
    dist.broadcast_object_list(resume_dir_list, src=0)
    resume_dir: Path | None = Path(resume_dir_list[0]) if resume_dir_list[0] else None

    if resume_dir is not None:
        load_info = ctrl.load_adapters_distributed(resume_dir / "adapters.pt", gan_head=gan_head)
        if rank == 0:
            print(
                f"[f1-train] Auto-resumed adapters from {resume_dir / 'adapters.pt'}: {load_info}",
                flush=True,
            )
    elif args.init_adapter_pt is not None and args.init_adapter_pt.is_file():
        load_info = ctrl.load_adapters_distributed(args.init_adapter_pt, gan_head=gan_head)
        if rank == 0:
            print(
                f"[f1-train] Loaded init adapters from {args.init_adapter_pt}: {load_info}",
                flush=True,
            )

    if rank == 0:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        trace_files = sorted(args.traces_dir.glob("*_latents.pt"))
        assert trace_files, f"No *_latents.pt files found in {args.traces_dir}"
        dmd2_prompt_ids: list[str] = []
        if args.prompts_json is not None and args.prompts_json.is_file():
            p_entries = json.loads(args.prompts_json.read_text(encoding="utf-8"))
            dmd2_prompt_ids = [
                str(e["sample_id"])
                for e in p_entries
                if (args.emb_dir / f"{e['sample_id']}.pt").is_file()
            ]
        null_cpu = torch.load(args.null_emb_pt, map_location="cpu", weights_only=True).to(torch.bfloat16)
        print(
            f"[f1-train] stage={args.stage} traces={len(trace_files)} dmd2_prompts={len(dmd2_prompt_ids)} "
            f"steps={args.steps} sparse={args.sparse_mode} curric={args.sparse_curriculum_start} "
            f"lora={ctrl.param_summary()}",
            flush=True,
        )
    else:
        trace_files = []
        dmd2_prompt_ids = []
        null_cpu = None

    null_emb = _broadcast_tensor(null_cpu, device, torch.bfloat16)
    data_proxy = Magi2DataProxy(config.evaluation_config.data_proxy_config)

    # Atlas App. B.5 optimization defaults: Adam(beta1=0, beta2=0.999) + asymmetric LRs in dmd2
    beta1 = args.adam_beta1 if args.adam_beta1 >= 0.0 else (0.0 if args.stage == "dmd2" else 0.9)
    beta2 = args.adam_beta2 if args.adam_beta2 >= 0.0 else (0.999 if args.stage == "dmd2" else 0.95)
    wd = 0.0 if args.stage == "dmd2" else 0.01

    opt_high = OffloadedAdamW(ctrl.adapter_parameters("student_high"), lr=args.lr, betas=(beta1, beta2), weight_decay=wd)
    opt_low = OffloadedAdamW(ctrl.adapter_parameters("student_low"), lr=args.lr, betas=(beta1, beta2), weight_decay=wd)
    opt_critic = OffloadedAdamW(ctrl.adapter_parameters("critic"), lr=args.critic_lr, betas=(beta1, beta2), weight_decay=wd)
    opt_gan = (
        torch.optim.AdamW(gan_head.parameters(), lr=args.adv_lr, betas=(beta1, beta2), weight_decay=0.0)
        if gan_head is not None
        else None
    )

    if rank == 0:
        print(
            f"[f1-train] Opt: betas=({beta1},{beta2}) wd={wd} lr={args.lr} critic_lr={args.critic_lr} "
            f"adv_lr={args.adv_lr} critic_per_student={args.critic_steps_per_student} "
            f"p_t1={args.p_t1} critic_gan={use_critic_gan} gan_layers={gan_layers}",
            flush=True,
        )

    def _sync_grads(mode: str, extra_params: list[torch.nn.Parameter] | None = None) -> float:
        sq = 0.0
        for name, p in model.named_parameters():
            if not p.requires_grad or f".{mode}" not in name:
                continue
            if "f1_router_lora" not in name:
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                dist.all_reduce(g, op=dist.ReduceOp.AVG)
                p.grad = g
            if p.grad is not None:
                gn = float(p.grad.float().norm().item())
                sq += gn * gn
        if extra_params:
            for p in extra_params:
                if p.requires_grad:
                    g = p.grad if p.grad is not None else torch.zeros_like(p)
                    dist.all_reduce(g, op=dist.ReduceOp.AVG)
                    p.grad = g
                    gn = float(p.grad.float().norm().item())
                    sq += gn * gn
        return sq ** 0.5

    rng = random.Random(args.seed)
    metrics_log: list[dict[str, Any]] = []
    start_step = 0
    init_loss: float | None = None

    if resume_dir is not None:
        tstate_path = resume_dir / "trainer_state.pt"
        tstate = torch.load(tstate_path, map_location="cpu", weights_only=False)
        start_step = int(tstate["next_step"])
        init_loss = tstate.get("init_loss", None)
        if tstate.get("opt_high") is not None:
            load_offloaded_adamw_state(opt_high, model, tstate["opt_high"], rank=rank)
        if tstate.get("opt_low") is not None:
            load_offloaded_adamw_state(opt_low, model, tstate["opt_low"], rank=rank)
        if tstate.get("opt_critic") is not None:
            load_offloaded_adamw_state(opt_critic, model, tstate["opt_critic"], rank=rank)
        if opt_gan is not None and tstate.get("opt_gan") is not None:
            opt_gan.load_state_dict(tstate["opt_gan"])
        if rank == 0:
            if tstate.get("rng_state") is not None:
                rng.setstate(tstate["rng_state"])
            if isinstance(tstate.get("metrics_log"), list):
                metrics_log = list(tstate["metrics_log"])
            print(
                f"[f1-train] Restored trainer_state from {tstate_path}: "
                f"start_step={start_step}/{args.steps} init_loss={init_loss} log_entries={len(metrics_log)}",
                flush=True,
            )
        if (
            not sparse_activated
            and args.sparse_curriculum_start >= 0.0
            and float(start_step) >= args.sparse_curriculum_start * float(args.steps)
        ):
            sparse_attn_patch.configure_base_sparse_attention(
                mode="audio_preserving", rt=args.sparse_rt, rh=args.sparse_rh, rw=args.sparse_rw
            )
            sparse_activated = True
        if start_step >= args.steps:
            if rank == 0:
                atomic_relative_symlink(
                    f"{resume_dir.name}/adapters.pt",
                    args.save_dir / f"adapters_{args.stage}_final.pt",
                )
                print(
                    f"[f1-train] Stage {args.stage} already complete ({start_step}/{args.steps}); exiting cleanly.",
                    flush=True,
                )
            dist.barrier()
            dist.destroy_process_group()
            return

    def _save_rolling_checkpoint(
        completed_step: int,
        rec: dict[str, Any],
        *,
        is_final: bool,
        reason: str,
    ) -> float:
        t_s0 = time.perf_counter()
        tmp_dir, final_dir = prepare_tmp_checkpoint_dir(args.save_dir, completed_step, rank=rank)
        dist.barrier()
        extra_r0 = (
            {"__f1_gan_head__": {k: v.detach().cpu() for k, v in gan_head.state_dict().items()}}
            if gan_head is not None
            else None
        )
        ctrl.save_adapters_distributed(tmp_dir / "adapters.pt", extra_rank0=extra_r0)
        opt_high_sd = gather_offloaded_adamw_state(opt_high, model, dist_mod=dist, rank=rank)
        opt_low_sd = gather_offloaded_adamw_state(opt_low, model, dist_mod=dist, rank=rank)
        opt_critic_sd = gather_offloaded_adamw_state(opt_critic, model, dist_mod=dist, rank=rank)
        if rank == 0:
            tstate_obj: dict[str, Any] = {
                "stage": args.stage,
                "next_step": int(completed_step),
                "total_steps": int(args.steps),
                "init_loss": init_loss,
                "sparse_activated": bool(sparse_activated),
                "rng_state": rng.getstate(),
                "metrics_log": metrics_log,
                "opt_high": opt_high_sd,
                "opt_low": opt_low_sd,
                "opt_critic": opt_critic_sd,
                "opt_gan": opt_gan.state_dict() if opt_gan is not None else None,
            }
            atomic_torch_save(tstate_obj, tmp_dir / "trainer_state.pt")
        commit_checkpoint_dir(
            tmp_dir,
            final_dir,
            step=completed_step,
            stage=args.stage,
            files=["adapters.pt", "trainer_state.pt"],
            metrics=rec,
            extra_meta={"is_final": bool(is_final), "reason": reason},
            dist_mod=dist,
            rank=rank,
        )
        pruned: list[Path] = []
        if rank == 0:
            rel_target = f"{final_dir.name}/adapters.pt"
            atomic_relative_symlink(
                rel_target,
                args.save_dir / f"adapters_{args.stage}_step{completed_step:05d}.pt",
            )
            if is_final:
                atomic_relative_symlink(
                    rel_target,
                    args.save_dir / f"adapters_{args.stage}_final.pt",
                )
            atomic_write_json(args.save_dir / f"train_log_{args.stage}.json", metrics_log)
            pruned = prune_old_checkpoints(
                args.save_dir,
                max_checkpoints=args.max_checkpoints,
                stage=args.stage,
                keep_steps=[completed_step] if is_final else None,
            )
        dist.barrier()
        save_s = time.perf_counter() - t_s0
        if rank == 0:
            print(
                f"[f1-train][ckpt] Committed {final_dir.name} (step={completed_step}/{args.steps}, "
                f"reason={reason}, final={is_final}, save_s={save_s:.2f}s, pruned={len(pruned)})",
                flush=True,
            )
        return save_s

    wall_guard = WallClockGuard(
        wall_budget_seconds=args.wall_budget_seconds,
        min_margin_seconds=args.exit_margin_seconds,
        install_signals=True,
    )
    eta_checker = Step10ETAChecker(start_step=start_step, total_steps=args.steps)
    last_saved_step = start_step
    last_rec: dict[str, Any] = metrics_log[-1] if metrics_log else {}
    if rank == 0:
        print(
            f"[f1-train][hpc-safety] {wall_guard.summary()} | auto_resume={args.auto_resume} "
            f"max_checkpoints={args.max_checkpoints} start_step={start_step}/{args.steps}",
            flush=True,
        )

    for step in range(start_step, args.steps):
        pre_exit, pre_reason = wall_guard.should_exit_distributed(dist, device=device)
        if pre_exit:
            if rank == 0:
                print(
                    f"[f1-train][hpc-safety] Early exit triggered before step {step + 1}/{args.steps} ({pre_reason})",
                    flush=True,
                )
            if step > last_saved_step:
                save_s = _save_rolling_checkpoint(step, last_rec, is_final=False, reason=pre_reason)
                wall_guard.record_save(save_s)
                last_saved_step = step
            break

        ts0 = time.perf_counter()
        # Optional 70% Dense -> 30% AP79 sparse curriculum switch
        if (
            not sparse_activated
            and args.sparse_curriculum_start >= 0.0
            and float(step) >= args.sparse_curriculum_start * float(args.steps)
        ):
            sparse_attn_patch.configure_base_sparse_attention(
                mode="audio_preserving", rt=args.sparse_rt, rh=args.sparse_rh, rw=args.sparse_rw
            )
            sparse_activated = True
            if rank == 0:
                print(
                    f"[f1-train] Curriculum switch at step {step}/{args.steps}: "
                    f"Dense -> audio_preserving (rt={args.sparse_rt}, rh={args.sparse_rh}, rw={args.sparse_rw})",
                    flush=True,
                )

        # Rank 0 selects trace (or prompt-only rollout + real GAN trace for DMD2) & timestep cleanly
        if rank == 0:
            # Always load a real Teacher trace (used for warmstart OR Atlas Critic GAN real distribution)
            tf_real = trace_files[rng.randrange(len(trace_files))]
            pay_real = torch.load(tf_real, map_location="cpu", weights_only=True)
            sid_real = str(pay_real["sample_id"])
            x0_v_c = pay_real["video_latent"].float()
            x1_v_c = pay_real["init_video_noise"].float()
            x0_a_c = pay_real["audio_latent"].float()
            x1_a_c = pay_real["init_audio_noise"].float()
            txt_real_c = torch.load(args.emb_dir / f"{sid_real}.pt", map_location="cpu", weights_only=True).to(torch.bfloat16)

            if args.stage == "dmd2" and dmd2_prompt_ids:
                # Sample student rollout prompt from large 10K DMD2 prompt pool (prevents Critic overfitting!)
                sid_roll = dmd2_prompt_ids[rng.randrange(len(dmd2_prompt_ids))]
                txt_c = torch.load(args.emb_dir / f"{sid_roll}.pt", map_location="cpu", weights_only=True).to(torch.bfloat16)
                x1_v_c = torch.randn_like(x0_v_c)
                x1_a_c = torch.randn_like(x0_a_c)
                has_mid = 0
                mid_t = 0.5
                xm_v_c = x0_v_c
                xm_a_c = x0_a_c
            else:
                txt_c = txt_real_c
                if "mid_video_latent" in pay_real and "mid_audio_latent" in pay_real and "mid_t" in pay_real:
                    has_mid = 1
                    mid_t = float(pay_real["mid_t"])
                    xm_v_c = pay_real["mid_video_latent"].float()
                    xm_a_c = pay_real["mid_audio_latent"].float()
                else:
                    has_mid = 0
                    mid_t = 0.5
                    xm_v_c = x0_v_c
                    xm_a_c = x0_a_c

            # Sample timestep: in warmstart, Atlas Tab. H5 explicit pure-noise (t=1.0) supervision with prob p_t1!
            is_high = 1 if (step % 2 == 0) else 0
            if args.stage == "warmstart" and is_high and args.p_t1 > 0.0 and rng.random() < args.p_t1:
                t_val = 1.0
            elif is_high:
                t_val = rng.uniform(mid_t, 0.98)
            else:
                t_val = rng.uniform(0.02, max(0.05, mid_t))

            # For DMD2, sample uniform exit step across 1..rollout_steps covering BOTH high & low phases
            n_roll = max(2, args.rollout_steps)
            high_ks = [k for k in range(n_roll) if (1.0 - k / float(n_roll)) >= 0.5]
            low_ks = [k for k in range(n_roll) if (1.0 - k / float(n_roll)) < 0.5]
            k_exit = rng.choice(high_ks if (is_high and high_ks) else (low_ks or [n_roll - 1]))
            meta_t = torch.tensor(
                [float(is_high), t_val, float(has_mid), float(mid_t), float(k_exit)],
                dtype=torch.float64,
                device=device,
            )
        else:
            x0_v_c = x1_v_c = x0_a_c = x1_a_c = xm_v_c = xm_a_c = txt_c = txt_real_c = None
            meta_t = torch.zeros(5, dtype=torch.float64, device=device)

        dist.broadcast(meta_t, src=0)
        mode = "student_high" if int(meta_t[0].item()) == 1 else "student_low"
        t_val = float(meta_t[1].item())
        has_mid = int(meta_t[2].item()) == 1
        mid_t = float(meta_t[3].item())
        k_exit = int(meta_t[4].item())

        x0_v = _broadcast_tensor(x0_v_c, device, torch.float32)
        x1_v = _broadcast_tensor(x1_v_c, device, torch.float32)
        x0_a = _broadcast_tensor(x0_a_c, device, torch.float32)
        x1_a = _broadcast_tensor(x1_a_c, device, torch.float32)
        xm_v = _broadcast_tensor(xm_v_c, device, torch.float32) if has_mid else x0_v
        xm_a = _broadcast_tensor(xm_a_c, device, torch.float32) if has_mid else x0_a
        txt_emb = _broadcast_tensor(txt_c, device, torch.bfloat16)
        txt_real_emb = _broadcast_tensor(txt_real_c, device, torch.bfloat16) if use_critic_gan else txt_emb

        cur_lr = args.lr if args.stage == "dmd2" else _cosine_lr(step, args.steps, args.lr)
        opt = opt_high if mode == "student_high" else opt_low
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if args.stage == "warmstart":
            if has_mid and 0.1 < mid_t < 0.9:
                # Exact piecewise Phased ODE supervision through Teacher midpoint (x_1 -> x_mid -> x_0)
                if mode == "student_high":
                    alpha = (t_val - mid_t) / max(1e-4, 1.0 - mid_t)
                    xt_v = (1.0 - alpha) * xm_v + alpha * x1_v
                    xt_a = (1.0 - alpha) * xm_a + alpha * x1_a
                    vt_v = (x1_v - xm_v) / max(1e-4, 1.0 - mid_t)
                    vt_a = (x1_a - xm_a) / max(1e-4, 1.0 - mid_t)
                else:
                    beta = t_val / max(1e-4, mid_t)
                    xt_v = (1.0 - beta) * x0_v + beta * xm_v
                    xt_a = (1.0 - beta) * x0_a + beta * xm_a
                    vt_v = (xm_v - x0_v) / max(1e-4, mid_t)
                    vt_a = (xm_a - x0_a) / max(1e-4, mid_t)
            else:
                xt_v = (1.0 - t_val) * x0_v + t_val * x1_v
                xt_a = (1.0 - t_val) * x0_a + t_val * x1_a
                vt_v = x1_v - x0_v
                vt_a = x1_a - x0_a

            ctrl.set_trainable_modes([mode])
            ctrl.set_mode(mode)
            opt.zero_grad(set_to_none=True)
            inp = _build_b1_input(data_proxy, xt_v, xt_a, txt_emb, t_val, device)
            vp_v, vp_a = data_proxy.process_output(model(*inp))
            loss_v = torch.nn.functional.mse_loss(vp_v.float(), vt_v.float())
            loss_a = torch.nn.functional.mse_loss(vp_a.float(), vt_a.float())
            loss = loss_v + args.lambda_audio * loss_a
            info = {
                "loss_total": round(float(loss.detach().item()), 6),
                "loss_video": round(float(loss_v.detach().item()), 6),
                "loss_audio": round(float(loss_a.detach().item()), 6),
                "used_mid": has_mid,
                "sparse_active": sparse_activated,
            }
            loss.backward()
            gnorm = _sync_grads(mode)
            torch.nn.utils.clip_grad_norm_(ctrl.adapter_parameters(mode), 1.0)
            opt.step()
            rec = {"step": step, "mode": mode, "t": round(t_val, 3), "lr": round(cur_lr, 7), "gnorm": round(gnorm, 4), **info}
        else:
            # W2-T1 Phased-DMD2: no-grad rollout up to stochastic exit step k_exit (covers BOTH high & low phases!)
            n_roll = max(2, args.rollout_steps)
            ts_grid = [1.0 - k / float(n_roll) for k in range(n_roll)]
            zv, za = x1_v.clone(), x1_a.clone()
            with torch.no_grad():
                for k in range(k_exit):
                    tk = ts_grid[k]
                    dt_k = tk - ts_grid[k + 1]
                    ctrl.set_mode("student_high" if tk >= 0.5 else "student_low")
                    inp_k = _build_b1_input(data_proxy, zv, za, txt_emb, tk, device)
                    vk_v, vk_a = data_proxy.process_output(model(*inp_k))
                    zv = zv - dt_k * vk_v.float()
                    za = za - dt_k * vk_a.float()

            t_last = ts_grid[k_exit]
            mode_last = "student_high" if t_last >= 0.5 else "student_low"
            opt_last = opt_high if mode_last == "student_high" else opt_low
            # No-grad last rollout step first so Critic and Student autograd graphs never overlap in VRAM
            with torch.no_grad():
                ctrl.set_mode(mode_last)
                inp_l0 = _build_b1_input(data_proxy, zv, za, txt_emb, t_last, device)
                vl0_v, vl0_a = data_proxy.process_output(model(*inp_l0))
                x0h_det_v = zv - t_last * vl0_v.float()
                x0h_det_a = za - t_last * vl0_a.float()

            t_eval = t_val
            eps_v = _broadcast_tensor(torch.randn_like(x0h_det_v) if rank == 0 else None, device, torch.float32)
            eps_a = _broadcast_tensor(torch.randn_like(x0h_det_a) if rank == 0 else None, device, torch.float32)
            xe_v = (1.0 - t_eval) * x0h_det_v + t_eval * eps_v
            xe_a = (1.0 - t_eval) * x0h_det_a + t_eval * eps_a

            # Critic update EVERY step (Atlas App. B.5: 5:1 Critic:Student cadence + Critic GAN head!)
            # Uses sequential fake/real micro-pass grad accumulation so peak VRAM stays <= 65 GB!
            ctrl.set_trainable_modes(["critic"])
            ctrl.set_mode("critic")
            opt_critic.zero_grad(set_to_none=True)
            if gan_head is not None and opt_gan is not None:
                gan_head.requires_grad_(True)
                opt_gan.zero_grad(set_to_none=True)

            inp_c = _build_b1_input(data_proxy, xe_v, xe_a, txt_emb, t_eval, device)
            if gan_head is not None:
                with gan_head.capture(early_exit=False):
                    vc_v, vc_a = data_proxy.process_output(model(*inp_c))
                logit_fake_c = gan_head.compute_logit()
                c_denoise_loss, c_info = flow_ode_warmstart_loss(
                    vc_v, vc_a, x0h_det_v, eps_v, x0h_det_a, eps_a, lambda_audio=args.lambda_audio
                )
                l_disc_fake = gan_disc_loss_fake(logit_fake_c)
                c_info["disc_loss_fake"] = round(float(l_disc_fake.detach().item()), 6)
                c_info["logit_fake"] = round(float(logit_fake_c.detach().item()), 5)
                (c_denoise_loss + float(args.lambda_disc) * l_disc_fake).backward()
                del vc_v, vc_a, logit_fake_c, c_denoise_loss, l_disc_fake, inp_c
                torch.cuda.empty_cache()
                if rank == 0 and step == 0:
                    print(
                        f"[f1-train][dmd2 step0] mp1_done alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                        f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                        flush=True,
                    )

                # Micro-pass 2 (real W1-T4 Teacher trace at matched noise level t_eval):
                # early_exit=True stops at layer max(gan_layers)=30 (saves ~5 GB VRAM + 15% time!)
                eps_rv = _broadcast_tensor(torch.randn_like(x0_v) if rank == 0 else None, device, torch.float32)
                eps_ra = _broadcast_tensor(torch.randn_like(x0_a) if rank == 0 else None, device, torch.float32)
                xe_rv = (1.0 - t_eval) * x0_v + t_eval * eps_rv
                xe_ra = (1.0 - t_eval) * x0_a + t_eval * eps_ra
                inp_cr = _build_b1_input(data_proxy, xe_rv, xe_ra, txt_real_emb, t_eval, device)
                with gan_head.capture(early_exit=True):
                    _real_out = model(*inp_cr)
                del _real_out, inp_cr, xe_rv, xe_ra, eps_rv, eps_ra
                logit_real_c = gan_head.compute_logit()
                l_disc_real = gan_disc_loss_real(logit_real_c)
                c_info["disc_loss_real"] = round(float(l_disc_real.detach().item()), 6)
                c_info["logit_real"] = round(float(logit_real_c.detach().item()), 5)
                (float(args.lambda_disc) * l_disc_real).backward()
                del logit_real_c, l_disc_real
                torch.cuda.empty_cache()
                if rank == 0 and step == 0:
                    print(
                        f"[f1-train][dmd2 step0] mp2_done alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                        f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                        flush=True,
                    )
            else:
                vc_v, vc_a = data_proxy.process_output(model(*inp_c))
                c_loss, c_info = flow_ode_warmstart_loss(
                    vc_v, vc_a, x0h_det_v, eps_v, x0h_det_a, eps_a, lambda_audio=args.lambda_audio
                )
                c_loss.backward()
                del vc_v, vc_a, c_loss, inp_c

            critic_gnorm = _sync_grads("critic", extra_params=list(gan_head.parameters()) if gan_head is not None else None)
            torch.nn.utils.clip_grad_norm_(ctrl.adapter_parameters("critic"), 1.0)
            if gan_head is not None:
                torch.nn.utils.clip_grad_norm_(gan_head.parameters(), 1.0)
            opt_critic.step()
            opt_critic.zero_grad(set_to_none=True)
            if opt_gan is not None:
                opt_gan.step()
                opt_gan.zero_grad(set_to_none=True)

            # Student update only every `critic_steps_per_student` steps (Atlas App. B.5: 5:1 cadence!)
            do_student = ((step + 1) % max(1, args.critic_steps_per_student) == 0) or (step == args.steps - 1)
            if do_student:
                # Real Teacher (mode="off", CFG=5/7) vs Fake Critic (pair each build_b1_input with process_output!)
                with torch.no_grad():
                    ctrl.set_mode("off")
                    inp_rc = _build_b1_input(data_proxy, xe_v, xe_a, txt_emb, t_eval, device)
                    vrc_v, vrc_a = data_proxy.process_output(model(*inp_rc))
                    ctrl.set_mode("critic")
                    v_fake_v, v_fake_a = data_proxy.process_output(model(*inp_rc))

                    ctrl.set_mode("off")
                    inp_ru = _build_b1_input(data_proxy, xe_v, xe_a, null_emb, t_eval, device)
                    vru_v, vru_a = data_proxy.process_output(model(*inp_ru))
                    v_real_v = vru_v + 5.0 * (vrc_v - vru_v)
                    v_real_a = vru_a + 7.0 * (vrc_a - vru_a)

                # Exact chain-rule adversarial VJP through frozen Critic+GAN head (zero Student/Critic graph overlap!)
                grad_adv_v = grad_adv_a = None
                gen_adv_loss_val = 0.0
                if gan_head is not None and args.lambda_adv > 0.0:
                    ctrl.set_trainable_modes([])
                    ctrl.set_mode("critic")
                    gan_head.requires_grad_(False)
                    x0h_v_in = x0h_det_v.detach().clone().requires_grad_(True)
                    x0h_a_in = x0h_det_a.detach().clone().requires_grad_(True)
                    xe_vg = (1.0 - t_eval) * x0h_v_in + t_eval * eps_v
                    xe_ag = (1.0 - t_eval) * x0h_a_in + t_eval * eps_a
                    inp_adv = _build_b1_input(data_proxy, xe_vg, xe_ag, txt_emb, t_eval, device)
                    with gan_head.capture(early_exit=True):
                        _adv_out = model(*inp_adv)
                    del _adv_out, inp_adv
                    l_adv_g = gan_gen_loss(gan_head.compute_logit())
                    gen_adv_loss_val = round(float(l_adv_g.detach().item()), 6)
                    grad_adv_v, grad_adv_a = torch.autograd.grad(l_adv_g, (x0h_v_in, x0h_a_in))
                    del l_adv_g, x0h_v_in, x0h_a_in, xe_vg, xe_ag
                    torch.cuda.empty_cache()
                    if rank == 0 and step == args.steps - 1:
                        print(
                            f"[f1-train][dmd2 student] vjp_done alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                            f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                            flush=True,
                        )

                # Student grad pass + combined L_DMD2 + lambda_adv * L_adv update
                ctrl.set_trainable_modes([mode_last])
                ctrl.set_mode(mode_last)
                opt_last.zero_grad(set_to_none=True)
                inp_l = _build_b1_input(data_proxy, zv, za, txt_emb, t_last, device)
                vl_v, vl_a = data_proxy.process_output(model(*inp_l))
                x0h_v = zv - t_last * vl_v.float()
                x0h_a = za - t_last * vl_a.float()
                d_loss, d_info = dmd2_with_adv_surrogate_loss(
                    x0h_v,
                    x0h_a,
                    v_real_v,
                    v_fake_v,
                    v_real_a,
                    v_fake_a,
                    grad_adv_video=grad_adv_v,
                    grad_adv_audio=grad_adv_a,
                    lambda_audio=args.lambda_audio,
                    lambda_adv=args.lambda_adv,
                )
                d_loss.backward()
                gnorm = _sync_grads(mode_last)
                torch.nn.utils.clip_grad_norm_(ctrl.adapter_parameters(mode_last), 1.0)
                opt_last.step()
                if gan_head is not None:
                    d_info["gen_adv_loss"] = gen_adv_loss_val
                rec = {
                    "step": step,
                    "student_updated": True,
                    "mode": mode_last,
                    "k_exit": k_exit,
                    "t_eval": round(t_eval, 3),
                    "critic_gnorm": round(critic_gnorm, 4),
                    "gnorm": round(gnorm, 4),
                    **c_info,
                    **d_info,
                }
            else:
                rec = {
                    "step": step,
                    "student_updated": False,
                    "mode": "critic_only",
                    "k_exit": k_exit,
                    "t_eval": round(t_eval, 3),
                    "critic_gnorm": round(critic_gnorm, 4),
                    **c_info,
                }

        _sync()
        rec["step_s"] = round(time.perf_counter() - ts0, 3)
        rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        metrics_log.append(rec)
        last_rec = rec
        wall_guard.record_step(rec["step_s"], warmup=(step - start_step < 2))

        cur_loss = float(rec["loss_total"])
        cur_gnorm = float(rec.get("gnorm", rec.get("critic_gnorm", 0.0)))
        if init_loss is None and math.isfinite(cur_loss) and cur_loss > 0.0:
            init_loss = cur_loss
        div_msg = check_divergence(
            cur_loss,
            cur_gnorm,
            step=step,
            init_loss=init_loss,
            abort=not args.no_divergence_abort,
        )
        if div_msg is not None and rank == 0:
            print(f"[f1-train][hpc-safety][WARNING] {div_msg}", flush=True)
        if args.stage == "dmd2" and rec.get("student_updated"):
            div_stu = check_divergence(
                float(rec["dmd2_loss_total"]),
                float(rec["gnorm"]),
                step=step,
                init_loss=None,
                abort=not args.no_divergence_abort,
            )
            if div_stu is not None and rank == 0:
                print(f"[f1-train][hpc-safety][WARNING] {div_stu}", flush=True)

        eta_rep = eta_checker.update(step=step, step_s=rec["step_s"], deadline=wall_guard.deadline)
        if eta_rep is not None and rank == 0:
            print(eta_rep["message"], flush=True)

        if rank == 0:
            if step < start_step + 5 or (step + 1) % 10 == 0 or step == args.steps - 1:
                print(f"[f1-train][{args.stage} {step + 1}/{args.steps}] {rec}", flush=True)

        completed_step = step + 1
        is_final = completed_step >= args.steps
        is_periodic = args.save_every > 0 and (completed_step % args.save_every == 0)
        post_exit, post_reason = (False, "") if is_final else wall_guard.should_exit_distributed(dist, device=device)

        if is_periodic or is_final or post_exit:
            reason = "final" if is_final else (post_reason if post_exit else "periodic")
            save_s = _save_rolling_checkpoint(completed_step, rec, is_final=is_final, reason=reason)
            wall_guard.record_save(save_s)
            last_saved_step = completed_step
            if post_exit and not is_final:
                if rank == 0:
                    print(
                        f"[f1-train][hpc-safety] Saved atomic early-exit checkpoint at step "
                        f"{completed_step}/{args.steps} ({post_reason}); exiting cleanly.",
                        flush=True,
                    )
                break
        dist.barrier()

    wall_guard.restore_signal_handlers()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
