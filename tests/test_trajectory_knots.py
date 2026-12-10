"""Unit tests for rich W1-T4 multi-knot trajectory selection and weights_only=True schema parity."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_run_f1_batch_module():
    spec = importlib.util.spec_from_file_location("run_f1_batch_mod", ROOT / "scripts/nersc/run_f1_batch.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_trajectory_knot_indices_shifted_50() -> None:
    mod = _load_run_f1_batch_module()
    # Exact MAGI-2 shift=7.0 50-step schedule: t(u) = 7u / (1 + 6u)
    t_norms = [(7.0 * (1.0 - k / 50.0)) / (1.0 + 6.0 * (1.0 - k / 50.0)) for k in range(50)]
    knots = mod._select_trajectory_knot_indices(t_norms, 10)
    assert knots[0] == 0
    assert knots == sorted(set(knots))
    # Must include exact midpoint closest to t=0.5 (k=44, t=0.488) and quarter-step milestones
    mid_idx = min(range(50), key=lambda k: abs(t_norms[k] - 0.5))
    assert mid_idx in knots
    assert 12 in knots and 25 in knots and 38 in knots
    # Covers low-t region near end of shifted schedule too
    assert t_norms[knots[-1]] < 0.20
    assert 10 <= len(knots) <= 15
    assert mod._select_trajectory_knot_indices(t_norms, 0) == []


def test_rich_trace_payload_weights_only_roundtrip(tmp_path: Path) -> None:
    """Confirm traj_schema_version=2 payloads remain 100% compatible with torch.load(..., weights_only=True)."""
    payload = {
        "sample_id": "train_00000",
        "seed": 42,
        "arm": "clean50_cfg350",
        "init_video_noise": torch.randn(1, 4, 2, 2, 2, dtype=torch.bfloat16),
        "init_audio_noise": torch.randn(1, 8, 4, dtype=torch.bfloat16),
        "mid_t": 0.48837,
        "mid_video_latent": torch.randn(1, 4, 2, 2, 2, dtype=torch.bfloat16),
        "mid_audio_latent": torch.randn(1, 8, 4, dtype=torch.bfloat16),
        "video_latent": torch.randn(1, 4, 2, 2, 2, dtype=torch.bfloat16),
        "audio_latent": torch.randn(1, 8, 4, dtype=torch.bfloat16),
        "latent_health": {"video_temporal_std": 0.41, "audio_rms": 0.72},
        "traj_schema_version": 2,
        "teacher_timesteps": torch.linspace(1000.0, 20.0, 50),
        "traj_step_indices": [12, 25, 38, 44, 48, 49],
        "traj_t": [0.958, 0.875, 0.692, 0.488, 0.226, 0.125],
        "traj_video_latents": torch.randn(6, 4, 2, 2, 2, dtype=torch.bfloat16),
        "traj_audio_latents": torch.randn(6, 8, 4, dtype=torch.bfloat16),
        "traj_vel_step_indices": [0, 12, 25, 38, 44, 48, 49],
        "traj_vel_t": [1.0, 0.958, 0.875, 0.692, 0.488, 0.226, 0.125],
        "traj_video_velocities": torch.randn(7, 4, 2, 2, 2, dtype=torch.bfloat16),
        "traj_audio_velocities": torch.randn(7, 8, 4, dtype=torch.bfloat16),
        "refiner_seed": 100042,
        "refiner_radius": "1,1,1",
        "refiner_mid_step_idx": 2,
        "refiner_mid_t": 0.6,
        "refiner_mid_video_latent": torch.randn(1, 4, 3, 4, 4, dtype=torch.bfloat16),
        "refiner_video_latent": torch.randn(1, 4, 3, 4, 4, dtype=torch.bfloat16),
        "metadata": {
            "raw_prompt_en": "A golden retriever runs along a beach.",
            "source_dataset": "MiraData",
            "category": "visual_dynamics_physics",
            "director_format": "rich",
            "teacher_steps": 50,
            "teacher_shift": 7.0,
            "cfg_drop_t": 350.0,
            "video_cfg": 5.0,
            "audio_cfg": 7.0,
            "prompt_json": {"global_layer": {"description": "test", "tags": ["a", "b"]}},
        },
    }
    pt_path = tmp_path / "train_00000_latents.pt"
    torch.save(payload, pt_path)
    loaded = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert loaded["traj_schema_version"] == 2
    assert loaded["traj_video_latents"].shape[0] == 6
    assert loaded["traj_video_velocities"].shape[0] == 7
    assert loaded["refiner_mid_video_latent"].shape == (1, 4, 3, 4, 4)
    assert loaded["metadata"]["teacher_steps"] == 50
    assert torch.equal(loaded["video_latent"], payload["video_latent"])
