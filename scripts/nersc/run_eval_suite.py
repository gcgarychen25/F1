#!/usr/bin/env python3
"""Batch evaluator for multi-arm F1 experiments (W1-T4a, W1-T2/T3-dev, W1-T5).

Scores every candidate arm directory under ``--exp-root`` against ``--ref-arm`` using BOTH:
  - Paired Teacher-parity metrics (LPIPS, PSNR, SSIM, sharpness/motion ratios, latent cos/rel-L2,
    stereo log-mel/MFCC cos, onset cross-correlation lag in ms)
  - Public community metrics (VBench temporal flickering, DINO subject consistency, CLIP
    background consistency & T2V alignment, VABench CLAP T2A alignment)

Also joins per-arm timing receipts from ``batch_profile_*.json`` and outputs a unified
``eval_summary.json`` + Markdown table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1.eval.public_benchmarks import run_suite_evaluation


def _load_timing_by_arm(exp_root: Path) -> dict[str, dict[str, float]]:
    arm_times: dict[str, dict[str, list[float]]] = {}
    for pfile in sorted(exp_root.glob("batch_profile*.json")):
        data = json.loads(pfile.read_text(encoding="utf-8"))
        for arm_name, arm_info in data.get("arms", {}).items():
            b = arm_times.setdefault(arm_name, {"base": [], "refiner": [], "vae": [], "total": []})
            for srec in arm_info.get("samples", {}).values():
                if "T_base_dit_s" in srec:
                    b["base"].append(float(srec["T_base_dit_s"]))
                if "T_refiner_s" in srec:
                    b["refiner"].append(float(srec["T_refiner_s"]))
                if "T_vae_parallel_s" in srec:
                    b["vae"].append(float(srec["T_vae_parallel_s"]))
                if "T_total_warm_est_s" in srec:
                    b["total"].append(float(srec["T_total_warm_est_s"]))
    out: dict[str, dict[str, float]] = {}
    for arm_name, b in arm_times.items():
        out[arm_name] = {
            k: round(sum(v) / len(v), 2) if v else 0.0 for k, v in b.items()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument("--ref-dir", type=Path, required=True, help="Reference 100-step arm directory")
    parser.add_argument("--arms", type=str, default="", help="Comma-separated arm names (default: all subdirs)")
    parser.add_argument("--cache-dir", type=Path, default=Path(os.path.expandvars("$PSCRATCH/f1/cache/hf_eval")))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.arms.strip():
        arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arm_names = sorted(
            d.name for d in args.exp_root.iterdir() if d.is_dir() and list(d.glob("eval_*.mp4"))
        )

    timing = _load_timing_by_arm(args.exp_root)
    results: dict[str, Any] = {}
    for arm in arm_names:
        cand_dir = args.exp_root / arm
        is_self = cand_dir.resolve() == args.ref_dir.resolve()
        rep = run_suite_evaluation(
            prompts_json=args.prompts_json,
            cand_dir=cand_dir,
            ref_dir=None if is_self else args.ref_dir,
            output_json=args.exp_root / f"eval_{arm}.json",
            cache_dir=args.cache_dir,
            offline=True,
        )
        results[arm] = {
            "num_samples": rep["num_samples"],
            "timing_mean_s": timing.get(arm, {}),
            "summary_mean": rep["summary_mean"],
        }

    out_path = args.out_json or (args.exp_root / "eval_summary.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Print crisp Markdown summary table
    cols = [
        "Arm", "Base(s)", "Ref(s)", "Tot(s)",
        "VidLatCos", "AudLatCos", "LPIPS↓", "PSNR↑", "SSIM↑",
        "MelCos↑", "Lag(ms)", "DINO↑", "CLIP-T2V↑", "CLAP-T2A↑",
    ]
    print("\n| " + " | ".join(cols) + " |")
    print("| " + " | ".join(["---"] * len(cols)) + " |")
    for arm, info in results.items():
        t = info["timing_mean_s"]
        m = info["summary_mean"]
        row = [
            arm,
            f"{t.get('base', 0):.1f}",
            f"{t.get('refiner', 0):.1f}",
            f"{t.get('total', 0):.1f}",
            f"{m.get('latent_parity.video_latent_cos', 1.0):.4f}",
            f"{m.get('latent_parity.audio_latent_cos', 1.0):.4f}",
            f"{m.get('visual_parity.lpips_alex', 0.0):.4f}",
            f"{m.get('visual_parity.psnr_db', 99.9):.2f}",
            f"{m.get('visual_parity.ssim', 1.0):.4f}",
            f"{m.get('audio_metrics.audio_logmel_cos', 1.0):.4f}",
            f"{m.get('audio_metrics.audio_onset_lag_ms', 0.0):.1f}",
            f"{m.get('public_metrics.vbench_dino_subject_consistency', 0.0):.4f}",
            f"{m.get('public_metrics.clip_text_video_alignment', 0.0):.4f}",
            f"{m.get('public_metrics.vabench_clap_text_audio_alignment', 0.0):.4f}",
        ]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
