#!/usr/bin/env python3
"""Production Multi-Node Direct 1-Step 1080p Refiner Distillation Trainer (W1-T7).

Trains the ``student_low`` LoRA bank on 30-layer dense ``magi2_refiner`` across ``cp=8``
(8x A100-80GB) using saved ``W1-T4`` ``(video_latent, refiner_video_latent, refiner_seed)``
pairs under locked ``(1,1,1)`` 3D block-grid window attention and ``CFG=1`` direct 1-step
prediction:

    lowres_up = trilinear(base_x0 -> (63, 68, 120))
    x_init    = sigma * lowres_up + sqrt(1 - sigma^2) * eps
    x0_pred   = x_init - v_theta(x_init, c_txt)
    L         = MSE(x0_pred, x0_teacher) + l1_weight * L1(x0_pred, x0_teacher)

Matches ``FlowUniPCMultistepScheduler.set_timesteps(1)`` (sigma_0=1 -> sigma_1=0) verbatim,
eliminating all 5x2=10 Teacher forward passes in favor of a single CFG=1 forward (~8.3s)!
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
import torch.nn.functional as F

BASE_DIR = Path(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")))
REPO_DIR = Path(os.environ.get("MAGI2_REPO_DIR", str(BASE_DIR / "MAGI-2-preview")))

for p in (str(REPO_DIR), str(BASE_DIR / "scripts"), str(BASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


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


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 30) -> float:
    w = min(warmup_steps, max(1, total_steps // 4))
    if step < w:
        return base_lr * float(step + 1) / float(max(w, 1))
    prog = float(step - w) / float(max(total_steps - w, 1))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Direct 1-Step 1080p Refiner LoRA Trainer (W1-T7)")
    parser.add_argument("--traces-dir", type=Path, required=True, help="Dir containing *_latents.pt with refiner_video_latent")
    parser.add_argument("--emb-dir", type=Path, default=BASE_DIR / "cache/text_embs_train_skip2")
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--init-adapter-pt", type=Path, default=None, help="Optional checkpoint to resume Refiner LoRA")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--l1-weight", type=float, default=0.1, help="L1 edge/texture weight added to MSE on x0_pred")
    parser.add_argument("--refiner-radius", type=str, default="1,1,1", help="Locked 3D block-grid window radius rt,rh,rw")
    parser.add_argument("--random-noise-prob", type=float, default=0.0, help="Prob of fresh Gaussian noise instead of Teacher refiner_seed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["MAGI2_DISABLE_MAGI_COMPILE"] = "1"
    os.environ["F1_REFINER_TRAIN"] = "1"

    import sm80_patch
    from f1.training.refiner_lora import attach_refiner_lora
    from f1.training.train_base_distill import OffloadedAdamW

    sm80_patch.apply_sm80_patches()

    from inference.common.magi2_config import load_config
    from inference.infra.checkpoint.load_checkpoint import load_magi2_refiner
    from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel
    from inference.pipeline.inference_engine import EvalInput, ZeroSNRDDPMDiscretization
    from inference.pipeline.refiner_data_proxy import Magi2RefinerDataProxy

    config = load_config(str(REPO_DIR / "configs/magi2_refiner.json"))
    eval_cfg = config.evaluation_config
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

    t_load0 = time.perf_counter()
    model = _run_staggered(load_magi2_refiner, config)
    model.to(device)
    ctrl = attach_refiner_lora(model, rank=args.rank, enable_grad_ckpt=True, install_autograd_patches=True)
    _sync()
    t_load = time.perf_counter() - t_load0

    if args.init_adapter_pt is not None and args.init_adapter_pt.is_file():
        load_info = ctrl.load_adapters_distributed(args.init_adapter_pt)
        if rank == 0:
            print(f"[f1-refiner-train] Resumed Refiner adapters from {args.init_adapter_pt}: {load_info}", flush=True)

    refiner_proxy = Magi2RefinerDataProxy(eval_cfg.magi2_refiner_data_proxy_config)
    rt, rh, rw = [int(x.strip()) for x in args.refiner_radius.split(",")]
    refiner_proxy.window_attn_config["block_t_radius"] = rt
    refiner_proxy.window_attn_config["block_h_radius"] = rh
    refiner_proxy.window_attn_config["block_w_radius"] = rw

    sigmas = ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True).to(device)
    sigma_ref = float(sigmas[int(eval_cfg.magi2_refiner_noise_value)].item())
    noise_coeff = math.sqrt(max(0.0, 1.0 - sigma_ref * sigma_ref))

    # Discover all saved traces that contain refiner_video_latent
    pair_files: list[Path] = []
    if rank == 0:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for tf in sorted(args.traces_dir.glob("*_latents.pt")):
            d = torch.load(tf, map_location="cpu", weights_only=True)
            if isinstance(d, dict) and "refiner_video_latent" in d and d["refiner_video_latent"] is not None:
                sid = str(d["sample_id"])
                if (args.emb_dir / f"{sid}.pt").is_file():
                    pair_files.append(tf)
        assert pair_files, f"No *_latents.pt files containing 'refiner_video_latent' found in {args.traces_dir}"
        print(
            f"[f1-refiner-train] Loaded magi2_refiner in {t_load:.2f}s | pairs={len(pair_files)} "
            f"steps={args.steps} radius=({rt},{rh},{rw}) sigma_ref={sigma_ref:.5f} "
            f"lora={ctrl.param_summary()}",
            flush=True,
        )

    ctrl.set_trainable_modes(["student_low"])
    ctrl.set_mode("student_low")
    opt = OffloadedAdamW(ctrl.adapter_parameters("student_low"), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    empty_audio = torch.zeros((1, 0, 64), dtype=torch.float32, device=device)
    empty_ref_audio = torch.zeros((1, 0, 64), dtype=torch.float32, device=device)
    zero_len = torch.tensor([0], device=device)

    def _sync_grads() -> float:
        sq = 0.0
        for p in ctrl.adapter_parameters("student_low"):
            if not p.requires_grad:
                continue
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            dist.all_reduce(g, op=dist.ReduceOp.AVG)
            p.grad = g
            gn = float(g.float().norm().item())
            sq += gn * gn
        return sq ** 0.5

    rng = random.Random(args.seed)
    metrics_log: list[dict[str, Any]] = []

    for step in range(args.steps):
        torch.cuda.reset_peak_memory_stats()
        ts0 = time.perf_counter()

        if rank == 0:
            tf = pair_files[rng.randrange(len(pair_files))]
            pay = torch.load(tf, map_location="cpu", weights_only=True)
            sid = str(pay["sample_id"])
            base_v_c = pay["video_latent"].float()
            ref_x0_c = pay["refiner_video_latent"].float()
            txt_c = torch.load(args.emb_dir / f"{sid}.pt", map_location="cpu", weights_only=True).to(torch.float32)
            r_seed = int(pay.get("refiner_seed", int(pay.get("seed", 42)) + 100000))
            use_rand = 1 if (args.random_noise_prob > 0.0 and rng.random() < args.random_noise_prob) else 0
            seed_meta = torch.tensor([r_seed, use_rand], dtype=torch.int64, device=device)
        else:
            base_v_c = ref_x0_c = txt_c = None
            sid = ""
            seed_meta = torch.zeros(2, dtype=torch.int64, device=device)

        dist.broadcast(seed_meta, src=0)
        r_seed = int(seed_meta[0].item())
        use_rand = int(seed_meta[1].item()) == 1

        base_v = _broadcast_tensor(base_v_c, device, torch.float32)
        ref_x0 = _broadcast_tensor(ref_x0_c, device, torch.float32)
        txt_emb = _broadcast_tensor(txt_c, device, torch.float32)

        # Exact upstream trilinear upsample + noise mix
        target_t, target_h, target_w = int(ref_x0.shape[2]), int(ref_x0.shape[3]), int(ref_x0.shape[4])
        lowres_up = F.interpolate(
            base_v,
            size=(target_t, target_h, target_w),
            mode="trilinear",
            align_corners=True,
        )
        if rank == 0:
            if not use_rand:
                torch.manual_seed(r_seed)
                torch.cuda.manual_seed_all(r_seed)
            noise_r0 = torch.randn_like(lowres_up, device=device)
        else:
            noise_r0 = None
        noise = _broadcast_tensor(noise_r0, device, torch.float32)
        x_init = lowres_up * sigma_ref + noise * noise_coeff

        cur_lr = _cosine_lr(step, args.steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        eval_input = EvalInput(
            x_t=x_init,
            audio_x_t=empty_audio,
            audio_feat_len=zero_len,
            txt_feat=txt_emb,
            txt_feat_len=torch.tensor([int(txt_emb.shape[1])], device=device),
            ref_audio_feat=empty_ref_audio,
            ref_audio_feat_len=zero_len,
            ref_video_feat=torch.empty_like(x_init),
            ref_video_feat_len=zero_len,
        )
        model_input = refiner_proxy.process_input(eval_input)
        model_output = model(*model_input)
        v_pred, _ = refiner_proxy.process_output(model_output)

        # Direct 1-step CFG=1 rectified-flow prediction: sigma_0=1.0 -> sigma_1=0.0 => x0_pred = x_init - v_pred
        x0_pred = x_init - v_pred.float()
        loss_mse = F.mse_loss(x0_pred, ref_x0)
        loss_l1 = F.l1_loss(x0_pred, ref_x0)
        loss = loss_mse + float(args.l1_weight) * loss_l1

        loss.backward()
        gnorm = _sync_grads()
        torch.nn.utils.clip_grad_norm_(ctrl.adapter_parameters("student_low"), 1.0)
        opt.step()

        _sync()
        rec = {
            "step": step,
            "sample_id": sid,
            "lr": round(cur_lr, 7),
            "loss_total": round(float(loss.detach().item()), 6),
            "loss_mse": round(float(loss_mse.detach().item()), 6),
            "loss_l1": round(float(loss_l1.detach().item()), 6),
            "gnorm": round(gnorm, 4),
            "step_s": round(time.perf_counter() - ts0, 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        }
        metrics_log.append(rec)
        if rank == 0:
            if step < 6 or (step + 1) % 10 == 0 or step == args.steps - 1:
                print(f"[f1-refiner-train {step + 1}/{args.steps}] {rec}", flush=True)
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            ckpt_path = args.save_dir / f"adapters_refiner_step{step + 1:05d}.pt"
            ctrl.save_adapters_distributed(ckpt_path)
            if rank == 0:
                (args.save_dir / "train_log_refiner.json").write_text(
                    json.dumps(metrics_log, indent=2) + "\n", encoding="utf-8"
                )
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
