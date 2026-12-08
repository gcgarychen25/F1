#!/usr/bin/env python3
"""Compare W1-T4 B=2 (P=1) vs B=4 (P=2) packed Teacher trace parity & speedup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def _tensor_diff(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    diff = (af - bf).abs()
    return {
        "cosine": round(cos, 6),
        "mae": round(float(diff.mean().item()), 6),
        "max_abs": round(float(diff.max().item()), 6),
        "rel_l2": round(float(torch.linalg.norm(af - bf) / torch.linalg.norm(af).clamp_min(1e-8)), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ref-arm", type=str, default="parity_p1_b2")
    parser.add_argument("--cand-arm", type=str, default="parity_p2_b4")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    ref_dir = args.root / args.ref_arm
    cand_dir = args.root / args.cand_arm
    ref_files = sorted(ref_dir.glob("*_latents.pt"))
    assert ref_files, f"No ref latents in {ref_dir}"

    report: dict = {"ref_arm": args.ref_arm, "cand_arm": args.cand_arm, "samples": {}}
    for rf in ref_files:
        cf = cand_dir / rf.name
        if not cf.is_file():
            continue
        r = torch.load(rf, map_location="cpu", weights_only=True)
        c = torch.load(cf, map_location="cpu", weights_only=True)
        sid = str(r["sample_id"])
        srep = {
            "init_noise_exact_v": bool(torch.equal(r["init_video_noise"], c["init_video_noise"])),
            "init_noise_exact_a": bool(torch.equal(r["init_audio_noise"], c["init_audio_noise"])),
            "video_latent": _tensor_diff(r["video_latent"], c["video_latent"]),
            "audio_latent": _tensor_diff(r["audio_latent"], c["audio_latent"]),
            "ref_health": r.get("latent_health"),
            "cand_health": c.get("latent_health"),
        }
        if "mid_video_latent" in r and "mid_video_latent" in c:
            srep["mid_t"] = r.get("mid_t")
            srep["mid_video_latent"] = _tensor_diff(r["mid_video_latent"], c["mid_video_latent"])
            srep["mid_audio_latent"] = _tensor_diff(r["mid_audio_latent"], c["mid_audio_latent"])
        report["samples"][sid] = srep

    # Attach timing comparison from latest batch_profile_*.json
    profs = sorted(args.root.glob("batch_profile_*.json"))
    if profs:
        p = json.loads(profs[-1].read_text(encoding="utf-8"))
        for arm_key in (args.ref_arm, args.cand_arm):
            if arm_key in p.get("arms", {}):
                sams = p["arms"][arm_key]["samples"]
                times = [v["T_base_dit_s"] for v in sams.values() if "T_base_dit_s" in v]
                peaks = [v["base_peak_gb"] for v in sams.values() if "base_peak_gb" in v]
                report[f"{arm_key}_timing"] = {
                    "mean_s_per_trace": round(sum(times) / max(1, len(times)), 3),
                    "times": {k: v["T_base_dit_s"] for k, v in sams.items()},
                    "peak_vram_gb": max(peaks) if peaks else 0.0,
                }
        if f"{args.ref_arm}_timing" in report and f"{args.cand_arm}_timing" in report:
            t_ref = report[f"{args.ref_arm}_timing"]["mean_s_per_trace"]
            t_cand = report[f"{args.cand_arm}_timing"]["mean_s_per_trace"]
            report["speedup_vs_ref"] = round(t_ref / max(1e-6, t_cand), 4)

    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out_json is not None:
        args.out_json.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
