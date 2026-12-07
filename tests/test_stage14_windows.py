"""Unit tests verifying F1 Stage 4 TurboVAED temporal window decomposition matches upstream."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1.patches.stage14_fast_patch import _compute_window_specs


def _upstream_reference_windows(num_frames: int, first_chunk_size: int = 7, step: int = 7, t_ratio: int = 4):
    overlap = 1 * t_ratio
    pad = 0
    if num_frames < first_chunk_size:
        pad = first_chunk_size - num_frames
    elif (num_frames - first_chunk_size) % step != 0:
        pad = step - (num_frames - first_chunk_size) % step
    padded = num_frames + pad
    windows = []
    if padded == first_chunk_size:
        windows.append((0, first_chunk_size, True, 0, 0))
    else:
        windows.append((0, first_chunk_size + 1, True, 0, overlap))
        for i in range(first_chunk_size, padded, step):
            is_last = i + step == padded
            left = i - 1
            right = i + step + 1 if not is_last else i + step
            windows.append((left, right, False, overlap, 0 if is_last else overlap))
    return pad, windows


def test_window_specs_match_upstream_across_lengths():
    for num_frames in (1, 5, 7, 8, 14, 32, 63, 64, 70, 100):
        got_pad, got_specs = _compute_window_specs(num_frames, 7, 7, 4)
        exp_pad, exp_specs = _upstream_reference_windows(num_frames, 7, 7, 4)
        assert got_pad == exp_pad
        assert got_specs == exp_specs

    # Specifically verify MAGI-2-preview 10s 1080p latent (T=63 -> 9 independent chunks, 0 padding)
    pad_63, specs_63 = _compute_window_specs(63, 7, 7, 4)
    assert pad_63 == 0
    assert len(specs_63) == 9
    assert specs_63[0] == (0, 8, True, 0, 4)
    assert specs_63[-1] == (55, 63, False, 4, 0)
