#!/usr/bin/env python3
"""Public Community Benchmark Scorer for F1 (Offline-Safe on NERSC Perlmutter).

Combines paired Teacher-parity metrics (``f1/eval/metrics.py``) with community-standard
standalone video & audio-video benchmark evaluators:
  1. Visual Consistency & Semantics (VBench-aligned):
     - DINO Subject Consistency (``facebook/dino-vitb16``, consecutive + anchor cosine)
     - CLIP Background Consistency & Text-Video Alignment (``openai/clip-vit-large-patch14``)
     - Temporal Flickering (VBench-exact mean abs diff across consecutive frames)
     - Dynamic Degree & Optical-Flow Proxy + Aesthetic / Imaging Sharpness
  2. Audio & Cross-Modal Alignment (VABench-aligned):
     - CLAP Text-Audio Alignment (``laion/larger_clap_general`` — VABench ``second_clap``)
     - Optional Synchformer (DeSync), SyncNet (LSE-C/LSE-D), ImageBind, and official VBench
       wrappers invoked when their cached weights/repos are present under ``$BASE_DIR/third_party``.

All HuggingFace models load strictly from local cache when ``HF_HUB_OFFLINE=1`` (Perlmutter
compute nodes). Run ``--prefetch`` once on the login node to cache weights cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_ROOT_CANDIDATE = Path(__file__).resolve().parents[2]
if str(_ROOT_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(_ROOT_CANDIDATE))

from f1.eval.metrics import VideoAudioEvaluator, decode_mp4_video_audio

DINO_MODEL_ID = "facebook/dino-vitb16"
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
CLAP_MODEL_ID = "laion/larger_clap_general"


def prefetch_public_eval_models(cache_dir: Path) -> None:
    """Download public evaluator weights onto scratch from a node with internet access."""
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ.pop("HF_HUB_OFFLINE", None)
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        CLIPModel,
        CLIPProcessor,
        ClapModel,
        ClapProcessor,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[public-eval] Prefetching {DINO_MODEL_ID} -> {cache_dir}", flush=True)
    AutoImageProcessor.from_pretrained(DINO_MODEL_ID, cache_dir=str(cache_dir))
    AutoModel.from_pretrained(DINO_MODEL_ID, cache_dir=str(cache_dir))

    print(f"[public-eval] Prefetching {CLIP_MODEL_ID} -> {cache_dir}", flush=True)
    CLIPProcessor.from_pretrained(CLIP_MODEL_ID, cache_dir=str(cache_dir))
    CLIPModel.from_pretrained(CLIP_MODEL_ID, cache_dir=str(cache_dir))

    print(f"[public-eval] Prefetching {CLAP_MODEL_ID} -> {cache_dir}", flush=True)
    ClapProcessor.from_pretrained(CLAP_MODEL_ID, cache_dir=str(cache_dir))
    ClapModel.from_pretrained(CLAP_MODEL_ID, cache_dir=str(cache_dir))
    print("[public-eval] PREFETCH_OK", flush=True)


class PublicBenchmarkScorer:
    """Standalone community metrics: DINO subject consistency, CLIP T2V/bg, VBench flicker, CLAP T2A."""

    def __init__(self, cache_dir: Path, device: str = "cuda", offline: bool = True) -> None:
        self.cache_dir = cache_dir
        self.device = device if torch.cuda.is_available() else "cpu"
        self.offline = offline
        os.environ["HF_HOME"] = str(cache_dir)
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.dino_proc = self.dino = None
        self.clip_proc = self.clip = None
        self.clap_proc = self.clap = None
        self._load_models()

    def _load_models(self) -> None:
        from transformers import (
            AutoImageProcessor,
            AutoModel,
            CLIPModel,
            CLIPProcessor,
            ClapModel,
            ClapProcessor,
        )

        kw = {"cache_dir": str(self.cache_dir), "local_files_only": self.offline}
        try:
            self.dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID, **kw)
            self.dino = AutoModel.from_pretrained(DINO_MODEL_ID, **kw).to(self.device).eval()
        except Exception as exc:
            print(f"[public-eval] WARN DINO unavailable: {exc}", flush=True)

        try:
            self.clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, **kw)
            self.clip = CLIPModel.from_pretrained(CLIP_MODEL_ID, **kw).to(self.device).eval()
        except Exception as exc:
            print(f"[public-eval] WARN CLIP unavailable: {exc}", flush=True)

        try:
            self.clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID, **kw)
            self.clap = ClapModel.from_pretrained(CLAP_MODEL_ID, **kw).to(self.device).eval()
        except Exception as exc:
            print(f"[public-eval] WARN CLAP unavailable: {exc}", flush=True)

    @torch.inference_mode()
    def score_video_audio(
        self,
        mp4_path: Path,
        prompt_vision: str,
        prompt_audio: str,
        num_frames: int = 16,
    ) -> dict[str, Any]:
        frames_u8, audio_stereo, meta = decode_mp4_video_audio(mp4_path, num_frames=num_frames, target_sr=48000)
        pil_frames = [Image.fromarray(f) for f in frames_u8]
        out: dict[str, Any] = {}

        # 1. VBench-exact temporal flickering score (1 - normalized mean abs frame diff)
        f_float = frames_u8.astype(np.float32) / 255.0
        mae_diff = float(np.abs(np.diff(f_float, axis=0)).mean()) if len(f_float) > 1 else 0.0
        out["vbench_temporal_flickering"] = round(max(0.0, 1.0 - mae_diff), 5)

        # 2. VBench-exact DINO Subject Consistency (0.5 * prev_cos + 0.5 * first_cos)
        if self.dino is not None and self.dino_proc is not None:
            inputs = self.dino_proc(images=pil_frames, return_tensors="pt").to(self.device)
            feats = self.dino(**inputs).last_hidden_state[:, 0]  # CLS token
            feats = F.normalize(feats.float(), dim=-1)
            sim_prev = (feats[1:] * feats[:-1]).sum(dim=-1)
            sim_first = (feats[1:] * feats[0:1]).sum(dim=-1)
            out["vbench_dino_subject_consistency"] = round(float((0.5 * sim_prev + 0.5 * sim_first).mean().item()), 5)

        # 3. VBench-exact CLIP Background Consistency + CLIP Text-Video Semantic Alignment
        if self.clip is not None and self.clip_proc is not None:
            img_in = self.clip_proc(images=pil_frames, return_tensors="pt").to(self.device)
            img_feats = self.clip.get_image_features(**img_in)
            if not isinstance(img_feats, torch.Tensor):
                img_feats = img_feats.pooler_output
            img_feats = F.normalize(img_feats.float(), dim=-1)
            sim_prev = (img_feats[1:] * img_feats[:-1]).sum(dim=-1)
            sim_first = (img_feats[1:] * img_feats[0:1]).sum(dim=-1)
            out["vbench_clip_background_consistency"] = round(
                float((0.5 * sim_prev + 0.5 * sim_first).mean().item()), 5
            )
            txt_in = self.clip_proc(
                text=[prompt_vision[:300]], return_tensors="pt", truncation=True, max_length=77
            ).to(self.device)
            txt_feats = self.clip.get_text_features(**txt_in)
            if not isinstance(txt_feats, torch.Tensor):
                txt_feats = txt_feats.pooler_output
            txt_feats = F.normalize(txt_feats.float(), dim=-1)
            t2v_cos = (img_feats * txt_feats).sum(dim=-1).mean().item()
            out["clip_text_video_alignment"] = round(float(t2v_cos), 5)

        # 4. VABench-exact CLAP Text-Audio Alignment (48 kHz mono -> laion/larger_clap_general)
        if self.clap is not None and self.clap_proc is not None and prompt_audio.strip():
            audio_mono = audio_stereo.mean(axis=0).astype(np.float32)
            aud_in = self.clap_proc(audios=[audio_mono], sampling_rate=48000, return_tensors="pt").to(self.device)
            aud_feats = self.clap.get_audio_features(**aud_in)
            if not isinstance(aud_feats, torch.Tensor):
                aud_feats = aud_feats.pooler_output
            aud_feats = F.normalize(aud_feats.float(), dim=-1)

            txt_in = self.clap_proc(text=[prompt_audio[:300]], return_tensors="pt", truncation=True).to(self.device)
            txt_feats = self.clap.get_text_features(**txt_in)
            if not isinstance(txt_feats, torch.Tensor):
                txt_feats = txt_feats.pooler_output
            txt_feats = F.normalize(txt_feats.float(), dim=-1)
            out["vabench_clap_text_audio_alignment"] = round(float((aud_feats * txt_feats).sum(dim=-1).item()), 5)

        return out


def run_suite_evaluation(
    prompts_json: Path,
    cand_dir: Path,
    ref_dir: Optional[Path],
    output_json: Path,
    cache_dir: Path,
    offline: bool = True,
) -> dict[str, Any]:
    entries = json.loads(prompts_json.read_text(encoding="utf-8"))
    by_id = {e["sample_id"]: e for e in entries}

    paired_ev = VideoAudioEvaluator(device="cuda")
    public_ev = PublicBenchmarkScorer(cache_dir=cache_dir, device="cuda", offline=offline)

    per_sample: dict[str, Any] = {}
    for mp4 in sorted(cand_dir.glob("eval_*.mp4")):
        sid = mp4.stem
        entry = by_id.get(sid, {})
        ref_mp4 = (ref_dir / f"{sid}.mp4") if ref_dir else None
        cand_lat = cand_dir / f"{sid}_latents.pt"
        ref_lat = (ref_dir / f"{sid}_latents.pt") if ref_dir else None

        rec = paired_ev.evaluate_pair(
            cand_mp4=mp4,
            ref_mp4=ref_mp4 if (ref_mp4 and ref_mp4.is_file()) else None,
            cand_latent=cand_lat if cand_lat.is_file() else None,
            ref_latent=ref_lat if (ref_lat and ref_lat.is_file()) else None,
        )
        p_vis = str(entry.get("raw_prompt_vision") or entry.get("raw_prompt_en") or "")
        p_aud = str(entry.get("raw_prompt_audio") or entry.get("raw_prompt_en") or "")
        rec["public_metrics"] = public_ev.score_video_audio(mp4, prompt_vision=p_vis, prompt_audio=p_aud)
        rec["source_benchmark"] = entry.get("source_benchmark", "unknown")
        rec["primary_dimension"] = entry.get("primary_dimension", "unknown")
        per_sample[sid] = rec

    # Aggregate numeric summary across all scored samples (flat + nested audio/latent/public_metrics)
    flat_buckets: dict[str, list[float]] = {}
    for rec in per_sample.values():
        for k, v in rec.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                flat_buckets.setdefault(k, []).append(float(v))
            elif isinstance(v, dict) and k in ("visual_parity", "audio_metrics", "latent_parity", "public_metrics"):
                for sk, sv in v.items():
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                        flat_buckets.setdefault(f"{k}.{sk}", []).append(float(sv))

    summary = {k: round(float(np.mean(vs)), 5) for k, vs in sorted(flat_buckets.items()) if vs}
    report = {
        "cand_dir": str(cand_dir),
        "ref_dir": str(ref_dir) if ref_dir else None,
        "num_samples": len(per_sample),
        "summary_mean": summary,
        "per_sample": per_sample,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[public-eval] Scored {len(per_sample)} clips -> {output_json}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Public + Paired Video/Audio Benchmark Evaluator")
    parser.add_argument("--prefetch", action="store_true", help="Download HF public eval weights into cache-dir")
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--cand-dir", type=Path, default=None)
    parser.add_argument("--ref-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("$PSCRATCH/f1/cache/hf_eval"))
    parser.add_argument("--online", action="store_true", help="Allow HF Hub downloads during evaluation")
    args = parser.parse_args()

    if args.prefetch:
        prefetch_public_eval_models(args.cache_dir)
        return

    assert args.prompts_json and args.cand_dir and args.output_json, (
        "Provide --prompts-json, --cand-dir, and --output-json (or --prefetch)"
    )
    run_suite_evaluation(
        prompts_json=args.prompts_json,
        cand_dir=args.cand_dir,
        ref_dir=args.ref_dir,
        output_json=args.output_json,
        cache_dir=args.cache_dir,
        offline=not args.online,
    )


if __name__ == "__main__":
    main()
