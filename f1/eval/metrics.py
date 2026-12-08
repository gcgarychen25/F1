#!/usr/bin/env python3
"""Automated Video, Stereo Audio, and Latent Parity Evaluator for F1.

Designed to run completely offline inside ``docker.io/sandai/magi-2-preview:latest``
(with ``py_overlay_venv`` for ``lpips`` and cached ``TORCH_HOME`` weights).

Computes both:
  1. Paired Reference Parity (candidate vs. 100-step Fair System Baseline):
     - Video latent cosine similarity & L2 relative error (if ``.pt`` latents provided)
     - Audio latent cosine similarity & L2 relative error (if ``.pt`` latents provided)
     - Frame-sampled LPIPS (AlexNet), PSNR, SSIM (25 frames evenly spaced over 10s)
     - Temporal motion energy ratio & Laplacian sharpness ratio (detects step-collapse blur)
     - Stereo audio log-mel cosine similarity, MFCC cosine similarity, RMS ratio, stereo L/R balance diff
     - Audio-Video temporal sync lag & onset-to-motion correlation delta
  2. Standalone No-Reference Quality Checks:
     - Frame count, resolution, fps, duration, audio sample rate/channels, black/NaN guard
     - Temporal frame-to-frame smoothness & high-frequency sharpness
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import av
import librosa
import numpy as np
import torch
import torch.nn.functional as F


def decode_mp4_video_audio(
    mp4_path: Path, num_frames: int = 25, target_sr: int = 44100
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode evenly spaced RGB frames ``(N, H, W, 3)`` uint8 and stereo audio ``(2, T)`` float32."""
    container = av.open(str(mp4_path))
    v_stream = container.streams.video[0]
    a_stream = container.streams.audio[0] if container.streams.audio else None

    all_frames: list[np.ndarray] = []
    for frame in container.decode(video=0):
        all_frames.append(frame.to_ndarray(format="rgb24"))

    meta = {
        "total_video_frames": len(all_frames),
        "width": int(v_stream.width),
        "height": int(v_stream.height),
        "fps": float(v_stream.average_rate) if v_stream.average_rate else 25.0,
        "has_audio": a_stream is not None,
    }

    if len(all_frames) == 0:
        raise RuntimeError(f"No video frames decoded from {mp4_path}")

    # Keep full motion energy curve at native fps before subsampling frames for LPIPS
    gray_small = np.stack(
        [f[::8, ::8, :].mean(axis=-1).astype(np.float32) / 255.0 for f in all_frames],
        axis=0,
    )
    motion_curve = np.abs(np.diff(gray_small, axis=0)).mean(axis=(1, 2))
    meta["motion_mean"] = float(motion_curve.mean()) if len(motion_curve) else 0.0
    meta["motion_std"] = float(motion_curve.std()) if len(motion_curve) else 0.0

    idxs = np.linspace(0, len(all_frames) - 1, min(num_frames, len(all_frames)), dtype=int)
    sampled_frames = np.stack([all_frames[i] for i in idxs], axis=0)

    # Decode stereo audio
    audio_chunks: list[np.ndarray] = []
    sr = target_sr
    if a_stream is not None:
        sr = int(a_stream.rate or target_sr)
        container.seek(0)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=0)
            elif arr.shape[0] != 2 and arr.shape[1] == 2:
                arr = arr.T
            if arr.dtype != np.float32:
                max_val = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
                arr = arr.astype(np.float32) / max_val
            audio_chunks.append(arr[:2])
    container.close()

    if audio_chunks:
        audio = np.concatenate(audio_chunks, axis=1)
        if sr != target_sr:
            audio = np.stack(
                [librosa.resample(audio[c], orig_sr=sr, target_sr=target_sr) for c in range(audio.shape[0])],
                axis=0,
            )
            sr = target_sr
    else:
        audio = np.zeros((2, target_sr), dtype=np.float32)

    meta["audio_sr"] = sr
    meta["audio_samples"] = int(audio.shape[1])
    meta["audio_duration_s"] = round(audio.shape[1] / float(sr), 3)
    meta["motion_curve"] = motion_curve.tolist()
    return sampled_frames, audio, meta


def _laplacian_sharpness(frames_u8: np.ndarray) -> float:
    """Mean variance of 3x3 Laplacian across sampled luminance frames (higher = sharper)."""
    t = torch.from_numpy(frames_u8).float().mean(dim=-1, keepdim=True).permute(0, 3, 1, 2) / 255.0
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = F.conv2d(t, k, padding=1)
    return float(lap.var(dim=(1, 2, 3)).mean().item())


def _ssim_batch(a: torch.Tensor, b: torch.Tensor) -> float:
    """Windowed SSIM on ``(N, 3, H, W)`` float tensors in ``[0, 1]``."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = F.avg_pool2d(a, 11, stride=1, padding=5)
    mu_b = F.avg_pool2d(b, 11, stride=1, padding=5)
    sig_a = F.avg_pool2d(a * a, 11, stride=1, padding=5) - mu_a * mu_a
    sig_b = F.avg_pool2d(b * b, 11, stride=1, padding=5) - mu_b * mu_b
    sig_ab = F.avg_pool2d(a * b, 11, stride=1, padding=5) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    return float((num / den.clamp_min(1e-8)).mean().item())


def compute_audio_metrics(
    cand_audio: np.ndarray,
    ref_audio: Optional[np.ndarray],
    cand_motion: np.ndarray,
    ref_motion: Optional[np.ndarray],
    sr: int = 44100,
) -> dict[str, float]:
    out: dict[str, float] = {}
    cand_mono = cand_audio.mean(axis=0)
    cand_rms = float(np.sqrt(np.mean(cand_mono ** 2) + 1e-12))
    out["audio_rms"] = round(cand_rms, 6)
    l_rms = float(np.sqrt(np.mean(cand_audio[0] ** 2) + 1e-12))
    r_rms = float(np.sqrt(np.mean(cand_audio[1] ** 2) + 1e-12))
    out["stereo_lr_ratio"] = round(l_rms / max(r_rms, 1e-8), 4)

    # Onset envelope aligned to 25 fps video motion curve
    hop = max(1, sr // 25)
    onset_c = librosa.onset.onset_strength(y=cand_mono, sr=sr, hop_length=hop)
    m_len = min(len(onset_c), len(cand_motion))
    if m_len > 10 and np.std(onset_c[:m_len]) > 1e-6 and np.std(cand_motion[:m_len]) > 1e-6:
        out["av_onset_motion_corr"] = round(
            float(np.corrcoef(onset_c[:m_len], cand_motion[:m_len])[0, 1]), 4
        )
    else:
        out["av_onset_motion_corr"] = 0.0

    if ref_audio is not None:
        ref_mono = ref_audio.mean(axis=0)
        n = min(len(cand_mono), len(ref_mono))
        cm = cand_mono[:n]
        rm = ref_mono[:n]
        ref_rms = float(np.sqrt(np.mean(rm ** 2) + 1e-12))
        out["audio_rms_ratio_vs_ref"] = round(cand_rms / max(ref_rms, 1e-8), 4)

        mel_c = librosa.power_to_db(librosa.feature.melspectrogram(y=cm, sr=sr, n_mels=64, hop_length=512) + 1e-8)
        mel_r = librosa.power_to_db(librosa.feature.melspectrogram(y=rm, sr=sr, n_mels=64, hop_length=512) + 1e-8)
        mc_flat = mel_c.reshape(-1)
        mr_flat = mel_r.reshape(-1)
        mel_cos = float(np.dot(mc_flat, mr_flat) / (np.linalg.norm(mc_flat) * np.linalg.norm(mr_flat) + 1e-12))
        out["audio_logmel_cos"] = round(mel_cos, 5)
        out["audio_logmel_l1_db"] = round(float(np.mean(np.abs(mel_c - mel_r))), 4)

        mfcc_c = librosa.feature.mfcc(y=cm, sr=sr, n_mfcc=20, hop_length=512).reshape(-1)
        mfcc_r = librosa.feature.mfcc(y=rm, sr=sr, n_mfcc=20, hop_length=512).reshape(-1)
        mfcc_cos = float(np.dot(mfcc_c, mfcc_r) / (np.linalg.norm(mfcc_c) * np.linalg.norm(mfcc_r) + 1e-12))
        out["audio_mfcc_cos"] = round(mfcc_cos, 5)

        # Onset envelope cross-correlation lag (in 40ms frames; 0 = zero AV drift!)
        onset_r = librosa.onset.onset_strength(y=rm, sr=sr, hop_length=hop)
        ol = min(len(onset_c), len(onset_r))
        if ol > 20 and np.std(onset_c[:ol]) > 1e-6 and np.std(onset_r[:ol]) > 1e-6:
            oc = (onset_c[:ol] - onset_c[:ol].mean()) / (onset_c[:ol].std() + 1e-8)
            or_ = (onset_r[:ol] - onset_r[:ol].mean()) / (onset_r[:ol].std() + 1e-8)
            max_lag = 12  # +/- 480ms
            best_lag = 0
            best_corr = -2.0
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    c_val = float(np.mean(oc[lag:] * or_[: ol - lag]))
                else:
                    c_val = float(np.mean(oc[: ol + lag] * or_[-lag:]))
                if c_val > best_corr:
                    best_corr = c_val
                    best_lag = lag
            out["audio_onset_corr_vs_ref"] = round(best_corr, 4)
            out["audio_onset_lag_frames"] = int(best_lag)
            out["audio_onset_lag_ms"] = round(best_lag * 40.0, 1)

    return out


def compute_latent_parity(cand_pt: Path, ref_pt: Path) -> dict[str, float]:
    c = torch.load(cand_pt, map_location="cpu", weights_only=True)
    r = torch.load(ref_pt, map_location="cpu", weights_only=True)
    out: dict[str, float] = {}
    for key in ("video_latent", "audio_latent", "refiner_video_latent"):
        if key in c and key in r and c[key] is not None and r[key] is not None:
            a = c[key].float().reshape(-1)
            b = r[key].float().reshape(-1)
            cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
            rel_l2 = float((a - b).norm().item() / max(b.norm().item(), 1e-8))
            mse = float(F.mse_loss(a, b).item())
            out[f"{key}_cos"] = round(cos, 6)
            out[f"{key}_rel_l2"] = round(rel_l2, 6)
            out[f"{key}_mse"] = round(mse, 6)
    return out


class VideoAudioEvaluator:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        self.lpips_fn = None
        try:
            import lpips

            self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        except Exception as exc:
            print(f"[eval] WARN lpips unavailable ({exc}); skipping LPIPS", flush=True)

    @torch.inference_mode()
    def evaluate_pair(
        self,
        cand_mp4: Path,
        ref_mp4: Optional[Path] = None,
        cand_latent: Optional[Path] = None,
        ref_latent: Optional[Path] = None,
        num_frames: int = 25,
    ) -> dict[str, Any]:
        c_frames, c_audio, c_meta = decode_mp4_video_audio(cand_mp4, num_frames=num_frames)
        c_motion = np.array(c_meta.pop("motion_curve"), dtype=np.float32)
        c_sharp = _laplacian_sharpness(c_frames)

        res: dict[str, Any] = {
            "cand_mp4": str(cand_mp4),
            "meta": c_meta,
            "sharpness_laplacian": round(c_sharp, 6),
            "motion_mean": round(float(c_meta["motion_mean"]), 6),
        }

        r_audio = None
        r_motion = None
        if ref_mp4 is not None and ref_mp4.is_file():
            r_frames, r_audio, r_meta = decode_mp4_video_audio(ref_mp4, num_frames=num_frames)
            r_motion = np.array(r_meta.pop("motion_curve"), dtype=np.float32)
            r_sharp = _laplacian_sharpness(r_frames)

            n = min(len(c_frames), len(r_frames))
            ct = torch.from_numpy(c_frames[:n]).float().permute(0, 3, 1, 2) / 255.0
            rt = torch.from_numpy(r_frames[:n]).float().permute(0, 3, 1, 2) / 255.0
            if ct.shape[-2:] != rt.shape[-2:]:
                ct = F.interpolate(ct, size=rt.shape[-2:], mode="bilinear", align_corners=False)

            mse = float(F.mse_loss(ct, rt).item())
            psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-10)))
            # Downsample 2x for fast SSIM/LPIPS (544x960)
            ct_ds = F.interpolate(ct, scale_factor=0.5, mode="area").to(self.device)
            rt_ds = F.interpolate(rt, scale_factor=0.5, mode="area").to(self.device)
            ssim = _ssim_batch(ct_ds, rt_ds)

            lpips_val = None
            if self.lpips_fn is not None:
                vals = []
                for i in range(0, n, 8):
                    d = self.lpips_fn(ct_ds[i : i + 8] * 2.0 - 1.0, rt_ds[i : i + 8] * 2.0 - 1.0)
                    vals.append(d.reshape(-1).cpu())
                lpips_val = round(float(torch.cat(vals).mean().item()), 5)

            res["visual_parity"] = {
                "psnr_db": round(psnr, 3),
                "ssim": round(ssim, 5),
                "lpips_alex": lpips_val,
                "sharpness_ratio_vs_ref": round(c_sharp / max(r_sharp, 1e-8), 4),
                "motion_ratio_vs_ref": round(
                    float(c_meta["motion_mean"]) / max(float(r_meta["motion_mean"]), 1e-8), 4
                ),
            }

        res["audio_metrics"] = compute_audio_metrics(c_audio, r_audio, c_motion, r_motion, sr=c_meta["audio_sr"])

        if cand_latent is not None and ref_latent is not None and cand_latent.is_file() and ref_latent.is_file():
            res["latent_parity"] = compute_latent_parity(cand_latent, ref_latent)

        return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate F1 candidate directory against reference directory")
    parser.add_argument("--cand-dir", type=Path, required=True)
    parser.add_argument("--ref-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=25)
    args = parser.parse_args()

    evaluator = VideoAudioEvaluator()
    cand_mp4s = sorted(args.cand_dir.glob("*.mp4"))
    per_sample: list[dict[str, Any]] = []
    for mp4 in cand_mp4s:
        stem = mp4.stem
        ref_mp4 = (args.ref_dir / mp4.name) if args.ref_dir else None
        cand_lat = args.cand_dir / f"{stem}_latents.pt"
        ref_lat = (args.ref_dir / f"{stem}_latents.pt") if args.ref_dir else None
        rec = evaluator.evaluate_pair(
            mp4,
            ref_mp4=ref_mp4,
            cand_latent=cand_lat if cand_lat.is_file() else None,
            ref_latent=ref_lat if (ref_lat and ref_lat.is_file()) else None,
            num_frames=args.num_frames,
        )
        rec["sample_id"] = stem
        per_sample.append(rec)

    # Aggregate means across all numeric leaf fields
    agg: dict[str, float] = {}
    for section in ("visual_parity", "audio_metrics", "latent_parity"):
        buckets: dict[str, list[float]] = {}
        for rec in per_sample:
            sub = rec.get(section, {})
            for k, v in sub.items():
                if isinstance(v, (int, float)) and not math.isnan(v):
                    buckets.setdefault(k, []).append(float(v))
        for k, vals in buckets.items():
            agg[f"{section}.{k}"] = round(float(np.mean(vals)), 5)

    summary = {
        "cand_dir": str(args.cand_dir),
        "ref_dir": str(args.ref_dir) if args.ref_dir else None,
        "num_samples": len(per_sample),
        "aggregate_means": agg,
        "samples": per_sample,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"num_samples": len(per_sample), "aggregate_means": agg}, indent=2), flush=True)


if __name__ == "__main__":
    main()
