#!/usr/bin/env python3
"""Unit tests for F1 HPC training safety, OffloadedAdamW checkpointing, and atomic rolling saves."""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1.training.hpc_safety import (
    SENTINEL_NAME,
    Step10ETAChecker,
    TrainingDivergenceError,
    WallClockGuard,
    atomic_relative_symlink,
    atomic_torch_save,
    check_divergence,
    commit_checkpoint_dir,
    find_latest_complete_checkpoint,
    gather_offloaded_adamw_state,
    load_offloaded_adamw_state,
    prepare_tmp_checkpoint_dir,
    prune_old_checkpoints,
)
from f1.training.shared_base_lora import OffloadedAdamW


@pytest.mark.parametrize("beta1,beta2,wd", [(0.0, 0.999, 0.0), (0.9, 0.95, 0.01)])
def test_offloaded_adamw_state_dict_exact_parity(
    tmp_path: Path, beta1: float, beta2: float, wd: float
) -> None:
    """Verify exact numerical parity across save/load for both beta1=0 and beta1=0.9."""
    torch.manual_seed(1234)
    p_ref = [nn.Parameter(torch.randn(16, 12)), nn.Parameter(torch.randn(8))]
    p_res = [nn.Parameter(p.detach().clone()) for p in p_ref]

    opt_ref = OffloadedAdamW(p_ref, lr=1e-3, betas=(beta1, beta2), weight_decay=wd)
    opt_res = OffloadedAdamW(p_res, lr=1e-3, betas=(beta1, beta2), weight_decay=wd)

    grads = [
        [torch.randn_like(p) for p in p_ref]
        for _ in range(10)
    ]

    # Run first 5 steps on both
    for step_idx in range(5):
        for p, g in zip(p_ref, grads[step_idx]):
            p.grad = g.clone()
        for p, g in zip(p_res, grads[step_idx]):
            p.grad = g.clone()
        opt_ref.step()
        opt_res.step()

    # Save optimizer state + weights at step 5
    sd = opt_res.state_dict()
    assert len(sd["state"]) == 2
    for idx in (0, 1):
        assert sd["state"][idx]["step"] == 5
        assert sd["state"][idx]["v"].device.type == "cpu"
        if beta1 == 0.0:
            assert "m" not in sd["state"][idx]
        else:
            assert "m" in sd["state"][idx]
            assert sd["state"][idx]["m"].device.type == "cpu"

    ckpt_file = tmp_path / f"opt_b1_{beta1}.pt"
    atomic_torch_save(
        {"params": [p.detach().cpu().clone() for p in p_res], "opt": sd},
        ckpt_file,
    )

    # Fresh parameters and optimizer resumed from disk
    loaded = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    p_fresh = [nn.Parameter(t.clone()) for t in loaded["params"]]
    opt_fresh = OffloadedAdamW(p_fresh, lr=9e-9, betas=(0.5, 0.5), weight_decay=0.5)
    opt_fresh.load_state_dict(loaded["opt"])

    # Continue steps 5..9 and compare against uninterrupted reference
    for step_idx in range(5, 10):
        for p, g in zip(p_ref, grads[step_idx]):
            p.grad = g.clone()
        for p, g in zip(p_fresh, grads[step_idx]):
            p.grad = g.clone()
        opt_ref.step()
        opt_fresh.step()

    for pr, pf in zip(p_ref, p_fresh):
        assert torch.equal(pr, pf), f"Max diff: {(pr - pf).abs().max().item()}"
    sd_ref = opt_ref.state_dict()
    sd_fresh = opt_fresh.state_dict()
    for idx in (0, 1):
        assert sd_ref["state"][idx]["step"] == 10
        assert sd_fresh["state"][idx]["step"] == 10
        assert torch.equal(sd_ref["state"][idx]["v"], sd_fresh["state"][idx]["v"])
        if beta1 > 0.0:
            assert torch.equal(sd_ref["state"][idx]["m"], sd_fresh["state"][idx]["m"])


def test_distributed_named_offloaded_adamw_router_roundtrip() -> None:
    """Verify EP-router-aware named gather/load handles both router and dummy EP ranks."""
    torch.manual_seed(7)

    class _MockModel(nn.Module):
        def __init__(self, with_router: bool) -> None:
            super().__init__()
            self.proj_lora_A = nn.Parameter(torch.randn(4, 8))
            if with_router:
                self.f1_router_lora_A = nn.Parameter(torch.randn(2, 8))

    m_ep0 = _MockModel(with_router=True)
    opt_ep0 = OffloadedAdamW(list(m_ep0.parameters()), lr=1e-3, betas=(0.9, 0.999))
    for p in m_ep0.parameters():
        p.grad = torch.ones_like(p) * 0.25
    opt_ep0.step()

    saved = gather_offloaded_adamw_state(opt_ep0, m_ep0, dist_mod=None, rank=0)
    assert saved is not None
    assert "proj_lora_A" in saved["replicated_state"]
    assert "f1_router_lora_A" in saved["ep_router_state"][0]

    # Restore on rank 0 (has router)
    m_ep0_res = _MockModel(with_router=True)
    opt_ep0_res = OffloadedAdamW(list(m_ep0_res.parameters()), lr=1e-3, betas=(0.9, 0.999))
    info0 = load_offloaded_adamw_state(opt_ep0_res, m_ep0_res, saved, rank=0)
    assert info0 == {"restored_params": 2, "router_params": 1}

    # Restore on dummy EP rank 6 (no router param -> still restores replicated params cleanly!)
    m_ep6 = _MockModel(with_router=False)
    opt_ep6 = OffloadedAdamW(list(m_ep6.parameters()), lr=1e-3, betas=(0.9, 0.999))
    info6 = load_offloaded_adamw_state(opt_ep6, m_ep6, saved, rank=6)
    assert info6 == {"restored_params": 1, "router_params": 0}


def test_atomic_checkpoint_discovery_and_pruning(tmp_path: Path) -> None:
    """Verify .tmp -> COMPLETE.json -> rename, corrupt/incomplete filtering, and max_checkpoints pruning."""
    save_dir = tmp_path / "run_w1_t6"

    def _make_ckpt(step: int, loss: float) -> Path:
        tmp_dir, final_dir = prepare_tmp_checkpoint_dir(save_dir, step, rank=0)
        atomic_torch_save({"step": step}, tmp_dir / "adapters.pt")
        atomic_torch_save({"next_step": step}, tmp_dir / "trainer_state.pt")
        commit_checkpoint_dir(
            tmp_dir,
            final_dir,
            step=step,
            stage="warmstart",
            files=["adapters.pt", "trainer_state.pt"],
            metrics={"loss_total": loss},
            rank=0,
        )
        atomic_relative_symlink(
            f"{final_dir.name}/adapters.pt",
            save_dir / f"adapters_warmstart_step{step:05d}.pt",
        )
        return final_dir

    c10 = _make_ckpt(10, 1.0)
    c20 = _make_ckpt(20, 0.8)
    c30 = _make_ckpt(30, 0.6)
    assert not (save_dir / "ckpt_step000030.tmp").exists()
    assert (c30 / SENTINEL_NAME).is_file()

    # Re-committing an existing step must swap cleanly without ENOTEMPTY
    c30_again = _make_ckpt(30, 0.55)
    assert c30_again == c30
    assert not (save_dir / "ckpt_step000030.old").exists()

    # Create non-checkpoint files that must NEVER be pruned
    final_ptr = save_dir / "adapters_warmstart_final.pt"
    atomic_relative_symlink("ckpt_step000030/adapters.pt", final_ptr)
    log_file = save_dir / "train_log_warmstart.json"
    log_file.write_text("[]\n", encoding="utf-8")

    # Create corrupt / incomplete higher-step dirs that discovery MUST ignore
    tmp_incomplete = save_dir / "ckpt_step000099.tmp"
    tmp_incomplete.mkdir()
    (tmp_incomplete / "adapters.pt").write_bytes(b"partial")

    no_sentinel = save_dir / "ckpt_step000050"
    no_sentinel.mkdir()
    (no_sentinel / "adapters.pt").write_bytes(b"no-sentinel")

    corrupt_json = save_dir / "ckpt_step000060"
    corrupt_json.mkdir()
    (corrupt_json / SENTINEL_NAME).write_text("{broken json", encoding="utf-8")

    missing_file_ckpt = save_dir / "ckpt_step000070"
    missing_file_ckpt.mkdir()
    (missing_file_ckpt / "adapters.pt").write_bytes(b"only-one-file")
    (missing_file_ckpt / SENTINEL_NAME).write_text(
        json.dumps(
            {
                "complete": True,
                "step": 70,
                "stage": "warmstart",
                "files": ["adapters.pt", "trainer_state.pt"],
            }
        ),
        encoding="utf-8",
    )

    # Latest valid checkpoint MUST still be step 30
    latest = find_latest_complete_checkpoint(save_dir, stage="warmstart")
    assert latest is not None
    latest_dir, latest_meta = latest
    assert latest_dir == c30
    assert latest_meta["step"] == 30
    assert latest_meta["metrics"]["loss_total"] == 0.55

    # Stage filter ignores unrelated stage
    assert find_latest_complete_checkpoint(save_dir, stage="dmd2") is None

    # Add step 40 and prune with max_checkpoints=2 -> removes 10 and 20, keeps 30 and 40
    c40 = _make_ckpt(40, 0.4)
    atomic_relative_symlink("ckpt_step000040/adapters.pt", final_ptr)
    pruned = prune_old_checkpoints(save_dir, max_checkpoints=2, stage="warmstart")
    assert pruned == [c10, c20]
    assert not c10.exists() and not c20.exists()
    assert c30.is_dir() and c40.is_dir()
    # Legacy symlinks for pruned steps cleaned up; active symlinks + final ptr + logs preserved!
    assert not (save_dir / "adapters_warmstart_step00010.pt").exists()
    assert not (save_dir / "adapters_warmstart_step00020.pt").exists()
    assert (save_dir / "adapters_warmstart_step00030.pt").is_file()
    assert (save_dir / "adapters_warmstart_step00040.pt").is_file()
    assert final_ptr.is_file()
    assert log_file.is_file()


def test_wall_clock_guard_margin_deadline_signal_and_distributed() -> None:
    """Verify SLURM_JOB_END_TIME threshold, dynamic margin formula, SIGUSR1, and all_reduce(MAX)."""
    clock = [1_700_000_000.0]

    guard = WallClockGuard(
        min_margin_seconds=600.0,
        install_signals=False,
        now_fn=lambda: clock[0],
        env={"SLURM_JOB_END_TIME": str(int(clock[0] + 1000))},
    )
    # Initially 1000s remaining > 600s min margin -> do not exit
    assert guard.safety_margin_seconds() == pytest.approx(600.0)
    assert guard.local_should_exit()[0] is False

    # Dynamic margin formula: 2.5 * last_save_s + 3.0 * steady_step_s
    guard.record_save(200.0)
    guard.record_step(100.0)
    # 2.5 * 200 + 3.0 * 100 = 800s > 600s
    assert guard.safety_margin_seconds() == pytest.approx(800.0)
    assert guard.local_should_exit()[0] is False

    # Advance clock so remaining = 790s <= 800s -> triggers wall-clock early exit
    clock[0] += 210.0
    should_exit, reason = guard.local_should_exit()
    assert should_exit is True
    assert "wall_clock" in reason

    # Test real SIGUSR1 handler delivery (and restore cleanly)
    sig_guard = WallClockGuard(
        min_margin_seconds=600.0,
        install_signals=True,
        now_fn=lambda: clock[0],
        env={},
    )
    try:
        assert sig_guard.local_should_exit()[0] is False
        os.kill(os.getpid(), signal.SIGUSR1)
        ex, rsn = sig_guard.local_should_exit()
        assert ex is True
        assert sig_guard.signal_received == int(signal.SIGUSR1)
        assert f"signal:{int(signal.SIGUSR1)}" == rsn
    finally:
        sig_guard.restore_signal_handlers()

    # Test distributed lockstep all_reduce(MAX) when peer rank triggers exit
    class _FakeDist:
        class ReduceOp:
            MAX = "MAX"

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def get_world_size() -> int:
            return 8

        @staticmethod
        def get_backend() -> str:
            return "gloo"

        @staticmethod
        def all_reduce(t: torch.Tensor, op: Any = None) -> None:
            assert op == _FakeDist.ReduceOp.MAX
            t.fill_(1)

    peer_guard = WallClockGuard(install_signals=False, now_fn=lambda: clock[0], env={})
    assert peer_guard.local_should_exit()[0] is False
    g_exit, g_reason = peer_guard.should_exit_distributed(_FakeDist(), device=torch.device("cpu"))
    assert g_exit is True
    assert g_reason == "peer_rank_early_exit"


def test_step10_eta_checker_and_divergence_guard() -> None:
    """Verify Step-10 ETA chaining detection and check_divergence NaN/Inf/explosion rules."""
    now = 1_700_000_000.0
    # 100 total steps, steady 60s/step -> at step 10, 90 steps remain = 5400s
    checker = Step10ETAChecker(start_step=0, total_steps=100, now_fn=lambda: now)
    deadline_tight = now + 5000.0  # 5000 - 900 = 4100 < 5400 -> needs chaining!
    rep = None
    for s in range(10):
        step_s = 120.0 if s < 2 else 60.0  # warmup spikes ignored
        rep = checker.update(step=s, step_s=step_s, deadline=deadline_tight)
        if s < 9:
            assert rep is None
    assert rep is not None
    assert rep["checked_at_step"] == 10
    assert rep["steady_step_s"] == pytest.approx(60.0)
    assert rep["needs_chaining"] is True
    assert "WARNING" in rep["message"]
    # Does not re-trigger on subsequent steps
    assert checker.update(step=10, step_s=60.0, deadline=deadline_tight) is None

    # Comfortable deadline -> needs_chaining is False
    checker_ok = Step10ETAChecker(start_step=20, total_steps=100, now_fn=lambda: now)
    rep_ok = None
    for s in range(20, 30):
        rep_ok = checker_ok.update(step=s, step_s=18.0, deadline=now + 10_000.0)
    assert rep_ok is not None
    assert rep_ok["checked_at_step"] == 30
    assert rep_ok["needs_chaining"] is False

    # check_divergence: normal values pass
    assert check_divergence(0.5, 0.2, step=0, init_loss=0.5) is None
    assert check_divergence(10.0, 1.0, step=25, init_loss=0.1) is None  # >50x but <=20.0
    assert check_divergence(30.0, 1.0, step=25, init_loss=1.0) is None  # >20.0 but <=50x

    # NaN / Inf abort immediately at any step
    with pytest.raises(TrainingDivergenceError):
        check_divergence(float("nan"), 0.5, step=0, init_loss=0.5)
    with pytest.raises(TrainingDivergenceError):
        check_divergence(0.5, float("inf"), step=3, init_loss=0.5)
    with pytest.raises(TrainingDivergenceError):
        check_divergence(float("-inf"), 0.5, step=1, init_loss=0.5)

    # Explosion (> 50x init_loss AND > 20.0) aborts
    with pytest.raises(TrainingDivergenceError):
        check_divergence(60.0, 2.0, step=25, init_loss=1.0)

    # Escape hatch (abort=False) returns warning string without raising
    warn_msg = check_divergence(60.0, 2.0, step=25, init_loss=1.0, abort=False)
    assert warn_msg is not None and "Loss explosion" in warn_msg
