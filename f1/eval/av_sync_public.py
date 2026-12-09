#!/usr/bin/env python3
"""Official Synchformer (DeSync) & SyncNet2 (Lip-Sync) Public AV-Sync Evaluator for F1.

Runs completely offline inside ``docker.io/sandai/magi-2-preview:latest`` with
``$PSCRATCH/f1/eval_venv`` and cached weights in
``$PSCRATCH/f1/cache/vabench_cache/{synchformer,syncnet2}``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf
import torch


def _install_torchaudio_compat_shim() -> None:
    """Install a minimal librosa/soundfile-backed torchaudio shim if torchaudio is absent."""
    try:
        import torchaudio  # noqa: F401
        return
    except ImportError:
        pass

    import importlib.machinery

    ta = types.ModuleType("torchaudio")
    ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    ta.__version__ = "2.9.0"
    transforms = types.ModuleType("torchaudio.transforms")
    transforms.__spec__ = importlib.machinery.ModuleSpec("torchaudio.transforms", None)

    def _load(path: str, *args: Any, **kwargs: Any):
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns (T, C); torchaudio returns (C, T)
        return torch.from_numpy(wav.T.copy()), int(sr)

    class _Resample(torch.nn.Module):
        def __init__(self, orig_freq: int, new_freq: int) -> None:
            super().__init__()
            self.orig_freq = int(orig_freq)
            self.new_freq = int(new_freq)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.orig_freq == self.new_freq:
                return x
            arr = x.detach().cpu().numpy()
            if arr.ndim == 1:
                y = librosa.resample(arr, orig_sr=self.orig_freq, target_sr=self.new_freq)
                return torch.from_numpy(y.astype(np.float32)).to(x.device)
            ys = [librosa.resample(arr[c], orig_sr=self.orig_freq, target_sr=self.new_freq) for c in range(arr.shape[0])]
            return torch.from_numpy(np.stack(ys, axis=0).astype(np.float32)).to(x.device)

    class _MelSpectrogram(torch.nn.Module):
        def __init__(
            self,
            sample_rate: int = 16000,
            n_fft: int = 400,
            win_length: Optional[int] = None,
            hop_length: Optional[int] = None,
            n_mels: int = 128,
            f_min: float = 0.0,
            f_max: Optional[float] = None,
            power: float = 2.0,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            self.sample_rate = sample_rate
            self.n_fft = n_fft
            self.win_length = win_length or n_fft
            self.hop_length = hop_length or (self.win_length // 2)
            self.n_mels = n_mels
            self.f_min = f_min
            self.f_max = f_max
            self.power = power

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            arr = x.detach().cpu().numpy()
            squeeze = False
            if arr.ndim == 1:
                arr = arr[None, :]
                squeeze = True
            mels = [
                librosa.feature.melspectrogram(
                    y=arr[c],
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    win_length=self.win_length,
                    hop_length=self.hop_length,
                    n_mels=self.n_mels,
                    fmin=self.f_min,
                    fmax=self.f_max,
                    power=self.power,
                    htk=True,
                    norm=None,
                )
                for c in range(arr.shape[0])
            ]
            out = torch.from_numpy(np.stack(mels, axis=0).astype(np.float32)).to(x.device)
            return out.squeeze(0) if squeeze else out

    ta.load = _load  # type: ignore[attr-defined]
    transforms.Resample = _Resample  # type: ignore[attr-defined]
    transforms.MelSpectrogram = _MelSpectrogram  # type: ignore[attr-defined]
    ta.transforms = transforms  # type: ignore[attr-defined]
    sys.modules["torchaudio"] = ta
    sys.modules["torchaudio.transforms"] = transforms

    # transformers 5.x removed legacy head-pruning/head_mask helpers imported by Synchformer's vendored AST
    import transformers.modeling_utils as _tmu
    import transformers.pytorch_utils as _tpu

    if not hasattr(_tpu, "find_pruneable_heads_and_indices"):
        _tpu.find_pruneable_heads_and_indices = lambda heads, n_heads, head_size, already_pruned: (set(), torch.arange(n_heads * head_size))
    if not hasattr(_tpu, "prune_linear_layer"):
        _tpu.prune_linear_layer = lambda layer, index, dim=0: layer
    if not hasattr(_tmu.PreTrainedModel, "get_head_mask"):
        _tmu.PreTrainedModel.get_head_mask = lambda self, head_mask, num_hidden_layers, is_attention_chunked=False: (
            [None] * num_hidden_layers if head_mask is None else head_mask
        )


def _extract_wav_from_mp4(mp4_path: Path, wav_path: Path, sr: int = 16000) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "wav",
            str(wav_path),
            "-loglevel",
            "error",
        ],
        check=True,
    )


def score_desync_synchformer(
    mp4_paths: list[Path],
    vabench_root: Path,
    cache_dir: Path,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute official VABench Synchformer DeSync (abs offset seconds, lower=better)."""
    _install_torchaudio_compat_shim()
    if str(vabench_root) not in sys.path:
        sys.path.insert(0, str(vabench_root))
    os.environ["VABENCH_CACHE_DIR"] = str(cache_dir)

    from vabench.second_desync import _evaluate_desync_direct, _load_synchformer_model

    cfg_path = cache_dir / "synchformer/configs/cfg-24-01-04T16-39-21.yaml"
    ckpt_path = cache_dir / "synchformer/checkpoints/24-01-04T16-39-21.pt"
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model, cfg = _load_synchformer_model(str(cfg_path), str(ckpt_path), dev)

    scores: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="f1_desync_") as td:
        for mp4 in mp4_paths:
            wav = Path(td) / f"{mp4.stem}.wav"
            try:
                _extract_wav_from_mp4(mp4, wav, sr=16000)
                val = float(_evaluate_desync_direct(str(mp4), str(wav), model, cfg, dev))
                scores[mp4.stem] = round(val, 5)
            except Exception as exc:
                print(f"[av-sync] WARN Synchformer failed on {mp4.name}: {exc}", flush=True)
    return scores


def score_syncnet2_lipsync(
    mp4_paths: list[Path],
    vabench_root: Path,
    cache_dir: Path,
    device: str = "cuda",
) -> dict[str, dict[str, float]]:
    """Compute official SyncNet2 Lip-Sync (LSE-C conf, LSE-D dist, AV offset frames) on talking clips."""
    if str(vabench_root) not in sys.path:
        sys.path.insert(0, str(vabench_root))
    os.environ["VABENCH_CACHE_DIR"] = str(cache_dir)

    from third_party.syncnet_eval.syncnet_detect import SyncNetDetector
    from third_party.syncnet_eval.syncnet_eval import SyncNetEval

    ckpt = cache_dir / "syncnet2/syncnet_v2.model"
    dev = device if torch.cuda.is_available() else "cpu"
    syncnet = SyncNetEval(device=dev)
    syncnet.loadParameters(str(ckpt))

    results: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory(prefix="f1_syncnet_") as td:
        det_dir = Path(td) / "detect"
        tmp_dir = Path(td) / "tmp"
        detector = SyncNetDetector(device=dev, detect_results_dir=str(det_dir))
        for mp4 in mp4_paths:
            try:
                crop_dir = det_dir / "crop"
                if crop_dir.exists():
                    for f in crop_dir.iterdir():
                        f.unlink()
                detector(video_path=str(mp4), min_track=25)
                crops = sorted(crop_dir.glob("*.mp4")) if crop_dir.exists() else []
                if not crops:
                    continue
                offs, dists, confs = [], [], []
                for c in crops:
                    av_off, min_dist, conf = syncnet.evaluate(video_path=str(c), temp_dir=str(tmp_dir))
                    offs.append(float(av_off))
                    dists.append(float(min_dist))
                    confs.append(float(conf))
                results[mp4.stem] = {
                    "lse_c_conf": round(float(np.mean(confs)), 4),
                    "lse_d_dist": round(float(np.mean(dists)), 4),
                    "av_offset_frames": round(float(np.mean(offs)), 2),
                }
            except Exception as exc:
                print(f"[av-sync] WARN SyncNet2 skipped {mp4.name}: {exc}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Official Synchformer DeSync & SyncNet2 Evaluator")
    parser.add_argument("--cand-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--vabench-root", type=Path, default=Path(os.path.expandvars("$PSCRATCH/f1/third_party/VABench")))
    parser.add_argument("--cache-dir", type=Path, default=Path(os.path.expandvars("$PSCRATCH/f1/cache/vabench_cache")))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--glob", type=str, default="*.mp4")
    parser.add_argument("--run-syncnet", action="store_true")
    args = parser.parse_args()

    mp4s = sorted(args.cand_dir.glob(args.glob))
    assert mp4s, f"No MP4 files matched {args.cand_dir}/{args.glob}"
    desync = score_desync_synchformer(mp4s, args.vabench_root, args.cache_dir, device=args.device)
    mean_desync = round(float(np.mean(list(desync.values()))), 5) if desync else None
    syncnet_res: dict[str, dict[str, float]] = {}
    if args.run_syncnet:
        try:
            syncnet_res = score_syncnet2_lipsync(mp4s, args.vabench_root, args.cache_dir, device=args.device)
        except Exception as exc:
            print(f"[av-sync] WARN SyncNet2 unavailable: {exc}", flush=True)
    mean_lsec = (
        round(float(np.mean([v["lse_c_conf"] for v in syncnet_res.values()])), 4) if syncnet_res else None
    )
    mean_lsed = (
        round(float(np.mean([v["lse_d_dist"] for v in syncnet_res.values()])), 4) if syncnet_res else None
    )
    rep = {
        "cand_dir": str(args.cand_dir),
        "num_scored": len(desync),
        "mean_synchformer_desync_s": mean_desync,
        "per_sample_desync_s": desync,
        "syncnet2_mean_lse_c": mean_lsec,
        "syncnet2_mean_lse_d": mean_lsed,
        "per_sample_syncnet2": syncnet_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        "SYNCHFORMER_DESYNC_OK:",
        json.dumps(
            {
                "num_scored": len(desync),
                "mean_desync_s": mean_desync,
                "syncnet2_faces": len(syncnet_res),
                "lse_c": mean_lsec,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
