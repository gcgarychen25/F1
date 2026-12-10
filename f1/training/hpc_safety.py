"""HPC GPU Training Safety, Wall-Clock Guard, and Atomic Rolling Checkpoint Utilities.

Designed for multi-node Slurm/Perlmutter training runs (8x A100-80GB, CP=8/EP=8):
  1. ``WallClockGuard``: reads ``SLURM_JOB_END_TIME`` and/or ``--wall-budget-seconds``,
     installs ``SIGUSR1``/``SIGTERM`` handlers, computes dynamic safety reserve
     ``max(min_margin_s, 2.5 * last_save_s + 3.0 * steady_step_s)``, and synchronizes
     early-exit decisions across all ranks via ``dist.all_reduce(..., op=MAX)`` to
     prevent NCCL deadlocks during distributed checkpointing.
  2. Atomic rolling checkpoints: writes into ``ckpt_step<NNNNNN>.tmp/``, fsyncs all
     files + ``COMPLETE.json`` sentinel, atomically swaps into ``ckpt_step<NNNNNN>/``
     on rank 0 after ``dist.barrier()``, discovers the latest verified checkpoint while
     ignoring incomplete/corrupted dirs, and prunes old rolling dirs beyond
     ``max_checkpoints`` without touching final pointers or logs.
  3. ``Step10ETAChecker``: recalibrates steady-state ``sec/step`` post-warmup (at
     ``start_step + 10``) against ``SLURM_JOB_END_TIME - 15 min`` and warns clearly if
     job chaining will be required.
  4. ``check_divergence``: immediate abort on NaN/Inf at any step and loss-explosion
     guard (``> 50x init_loss`` and ``> 20.0``) by step 25.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

CKPT_DIR_PREFIX = "ckpt_step"
CKPT_DIR_RE = re.compile(r"^ckpt_step(\d+)$")
SENTINEL_NAME = "COMPLETE.json"


class TrainingDivergenceError(RuntimeError):
    """Raised when training loss or gradient norm becomes non-finite or explodes."""


def _is_dist_active(dist_mod: Any = None) -> bool:
    dm = dist if dist_mod is None else dist_mod
    if dm is None:
        return False
    try:
        return bool(dm.is_available() and dm.is_initialized() and dm.get_world_size() > 1)
    except Exception:
        return False


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(path.parent)


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Save PyTorch object to ``path`` via sibling temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    _fsync_file(tmp_path)
    os.replace(tmp_path, path)


def atomic_relative_symlink(target_rel: str, link_path: Path) -> None:
    """Atomically create or update a relative symlink at ``link_path``."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.with_name(f".{link_path.name}.tmp.{os.getpid()}")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(target_rel, tmp_link)
    os.replace(tmp_link, link_path)


def checkpoint_dir_name(step: int) -> str:
    return f"{CKPT_DIR_PREFIX}{int(step):06d}"


def prepare_tmp_checkpoint_dir(save_dir: Path, step: int, rank: int = 0) -> tuple[Path, Path]:
    """Return ``(tmp_dir, final_dir)`` and initialize a clean ``tmp_dir`` on rank 0."""
    final_dir = save_dir / checkpoint_dir_name(step)
    tmp_dir = save_dir / f"{checkpoint_dir_name(step)}.tmp"
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir, final_dir


def commit_checkpoint_dir(
    tmp_dir: Path,
    final_dir: Path,
    *,
    step: int,
    stage: str,
    files: list[str],
    metrics: Optional[dict[str, Any]] = None,
    extra_meta: Optional[dict[str, Any]] = None,
    dist_mod: Any = None,
    rank: int = 0,
) -> dict[str, Any]:
    """Fsync all artifacts, write ``COMPLETE.json``, and atomically swap ``tmp_dir -> final_dir``.

    All distributed ranks barrier BEFORE rank 0 writes the sentinel and renames the directory,
    and barrier again AFTER commit so every rank observes a consistent filesystem state.
    """
    dm = dist if dist_mod is None else dist_mod
    active_dist = _is_dist_active(dm)
    if active_dist:
        dm.barrier()

    sentinel: dict[str, Any] = {}
    if rank == 0:
        for fname in files:
            fpath = tmp_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Expected checkpoint artifact missing before commit: {fpath}")
            _fsync_file(fpath)

        sentinel = {
            "version": 1,
            "complete": True,
            "step": int(step),
            "stage": str(stage),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": list(files),
            "metrics": dict(metrics or {}),
        }
        if extra_meta:
            sentinel["meta"] = dict(extra_meta)

        sentinel_path = tmp_dir / SENTINEL_NAME
        with open(sentinel_path, "w", encoding="utf-8") as f:
            json.dump(sentinel, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir(tmp_dir)

        old_dir: Optional[Path] = None
        if final_dir.exists():
            old_dir = final_dir.with_name(f"{final_dir.name}.old")
            if old_dir.exists():
                shutil.rmtree(old_dir)
            os.replace(final_dir, old_dir)

        os.replace(tmp_dir, final_dir)
        _fsync_dir(final_dir.parent)

        if old_dir is not None and old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)

    if active_dist:
        dm.barrier()
    return sentinel


def validate_checkpoint_dir(ckpt_dir: Path) -> Optional[dict[str, Any]]:
    """Return parsed ``COMPLETE.json`` if ``ckpt_dir`` is a verified complete checkpoint, else ``None``."""
    if not ckpt_dir.is_dir():
        return None
    if ckpt_dir.name.endswith(".tmp") or ckpt_dir.name.endswith(".old"):
        return None
    sentinel_path = ckpt_dir / SENTINEL_NAME
    if not sentinel_path.is_file():
        return None
    try:
        data = json.loads(sentinel_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("complete") is not True:
        return None
    if not isinstance(data.get("step"), int) or data["step"] < 0:
        return None
    files = data.get("files", [])
    if not isinstance(files, list):
        return None
    for fname in files:
        fpath = ckpt_dir / str(fname)
        if not fpath.is_file() or fpath.stat().st_size == 0:
            return None
    return data


def list_complete_checkpoints(
    save_dir: Path,
    stage: Optional[str] = None,
) -> list[tuple[int, Path, dict[str, Any]]]:
    """List verified ``ckpt_step*`` directories sorted ascending by step."""
    if not save_dir.is_dir():
        return []
    found: list[tuple[int, Path, dict[str, Any]]] = []
    for entry in save_dir.iterdir():
        if not entry.is_dir():
            continue
        m = CKPT_DIR_RE.match(entry.name)
        if m is None:
            continue
        meta = validate_checkpoint_dir(entry)
        if meta is None:
            continue
        if stage is not None and meta.get("stage") != stage:
            continue
        found.append((int(meta["step"]), entry, meta))
    found.sort(key=lambda item: (item[0], item[1].name))
    return found


def find_latest_complete_checkpoint(
    save_dir: Path,
    stage: Optional[str] = None,
) -> Optional[tuple[Path, dict[str, Any]]]:
    """Return ``(ckpt_dir, sentinel_meta)`` for the newest verified checkpoint, ignoring ``.tmp``/corrupt dirs."""
    valid = list_complete_checkpoints(save_dir, stage=stage)
    if not valid:
        return None
    _, latest_dir, latest_meta = valid[-1]
    return latest_dir, latest_meta


def prune_old_checkpoints(
    save_dir: Path,
    max_checkpoints: int = 2,
    stage: Optional[str] = None,
    keep_steps: Optional[Iterable[int]] = None,
    cleanup_legacy_symlinks: bool = True,
) -> list[Path]:
    """Remove oldest verified ``ckpt_step*`` directories beyond ``max_checkpoints``.

    Never removes non-``ckpt_step*`` files (e.g. ``adapters_*_final.pt``, ``train_log_*.json``)
    or steps explicitly pinned via ``keep_steps``.
    """
    keep_n = max(1, int(max_checkpoints))
    pinned = {int(s) for s in (keep_steps or ())}
    valid = list_complete_checkpoints(save_dir, stage=stage)
    if len(valid) <= keep_n:
        return []

    to_keep_dirs = {d for _, d, _ in valid[-keep_n:]}
    pruned: list[Path] = []
    pruned_names: set[str] = set()
    for step, ckpt_dir, _ in valid[:-keep_n]:
        if step in pinned or ckpt_dir in to_keep_dirs:
            continue
        shutil.rmtree(ckpt_dir, ignore_errors=False)
        pruned.append(ckpt_dir)
        pruned_names.add(ckpt_dir.name)

    if cleanup_legacy_symlinks and pruned_names and save_dir.is_dir():
        for entry in save_dir.iterdir():
            if not entry.is_symlink():
                continue
            if entry.name.endswith("_final.pt"):
                continue
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            first_part = target.split("/", 1)[0]
            if first_part in pruned_names:
                try:
                    entry.unlink()
                except OSError:
                    pass

    return pruned


class WallClockGuard:
    """Slurm wall-clock & signal early-exit guard with distributed lockstep agreement."""

    def __init__(
        self,
        wall_budget_seconds: float = 0.0,
        min_margin_seconds: float = 600.0,
        install_signals: bool = True,
        now_fn: Optional[Callable[[], float]] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._now = time.time if now_fn is None else now_fn
        self._env = os.environ if env is None else env
        self.start_time = float(self._now())
        self.min_margin_seconds = max(0.0, float(min_margin_seconds))
        self.last_save_s: float = 0.0
        self.steady_step_s: float = 0.0
        self._step_samples: int = 0
        self._signal_received: Optional[int] = None
        self._prev_handlers: dict[int, Any] = {}

        deadlines: list[float] = []
        slurm_end_raw = str(self._env.get("SLURM_JOB_END_TIME", "")).strip()
        if slurm_end_raw:
            try:
                slurm_end = float(slurm_end_raw)
                if math.isfinite(slurm_end) and slurm_end > 0.0:
                    deadlines.append(slurm_end)
            except ValueError:
                pass
        if float(wall_budget_seconds) > 0.0:
            deadlines.append(self.start_time + float(wall_budget_seconds))

        self.deadline: Optional[float] = min(deadlines) if deadlines else None

        if install_signals:
            self.install_signal_handlers()

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._signal_received = int(signum)

    def install_signal_handlers(self) -> None:
        sigs = [signal.SIGTERM]
        if hasattr(signal, "SIGUSR1"):
            sigs.append(signal.SIGUSR1)
        for sig in sigs:
            try:
                prev = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)
                self._prev_handlers[int(sig)] = prev
            except (ValueError, OSError):
                # Not running on main thread or signal unsupported
                pass

    def restore_signal_handlers(self) -> None:
        for sig_num, prev in list(self._prev_handlers.items()):
            try:
                signal.signal(sig_num, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()

    @property
    def signal_received(self) -> Optional[int]:
        return self._signal_received

    def record_step(self, step_s: float, warmup: bool = False) -> None:
        val = max(0.0, float(step_s))
        if warmup and self._step_samples > 0:
            return
        self._step_samples += 1
        if self.steady_step_s <= 0.0 or warmup:
            self.steady_step_s = val
        else:
            self.steady_step_s = 0.75 * self.steady_step_s + 0.25 * val

    def record_save(self, save_s: float) -> None:
        self.last_save_s = max(0.0, float(save_s))

    def safety_margin_seconds(self) -> float:
        return max(
            self.min_margin_seconds,
            2.5 * self.last_save_s + 3.0 * self.steady_step_s,
        )

    def time_remaining(self) -> Optional[float]:
        if self.deadline is None:
            return None
        return self.deadline - float(self._now())

    def local_should_exit(self) -> tuple[bool, str]:
        if self._signal_received is not None:
            return True, f"signal:{self._signal_received}"
        rem = self.time_remaining()
        if rem is not None:
            margin = self.safety_margin_seconds()
            if rem <= margin:
                return True, f"wall_clock:remaining={rem:.1f}s<=margin={margin:.1f}s"
        return False, ""

    def should_exit_distributed(
        self,
        dist_mod: Any = None,
        device: Optional[torch.device] = None,
    ) -> tuple[bool, str]:
        """Synchronize early-exit decision across all ranks via ``all_reduce(MAX)``."""
        local_exit, reason = self.local_should_exit()
        dm = dist if dist_mod is None else dist_mod
        if not _is_dist_active(dm):
            return local_exit, reason

        t_dev = device
        if t_dev is None:
            backend = ""
            try:
                backend = str(dm.get_backend())
            except Exception:
                backend = ""
            t_dev = torch.device("cuda" if (backend == "nccl" and torch.cuda.is_available()) else "cpu")

        flag_t = torch.tensor([1 if local_exit else 0], dtype=torch.int64, device=t_dev)
        dm.all_reduce(flag_t, op=dm.ReduceOp.MAX)
        global_exit = int(flag_t.item()) > 0
        if global_exit and not local_exit:
            reason = "peer_rank_early_exit"
        return global_exit, reason

    def summary(self) -> str:
        if self.deadline is None:
            return f"deadline=none min_margin={self.min_margin_seconds:.0f}s"
        dl_utc = datetime.fromtimestamp(self.deadline, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rem = self.time_remaining() or 0.0
        return f"deadline={dl_utc} remaining={rem / 60.0:.1f}m min_margin={self.min_margin_seconds:.0f}s"


class Step10ETAChecker:
    """Recalibrates steady ``sec/step`` post-warmup (at ``start_step + 10``) vs wall deadline."""

    def __init__(
        self,
        start_step: int,
        total_steps: int,
        check_offset: int = 10,
        warmup_skip: int = 2,
        export_buffer_seconds: float = 900.0,
        now_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.start_step = int(start_step)
        self.total_steps = int(total_steps)
        self.check_offset = max(1, int(check_offset))
        self.warmup_skip = max(0, int(warmup_skip))
        self.export_buffer_seconds = max(0.0, float(export_buffer_seconds))
        self._now = time.time if now_fn is None else now_fn
        self._durations: list[float] = []
        self._checked = False

    @property
    def checked(self) -> bool:
        return self._checked

    def update(
        self,
        step: int,
        step_s: float,
        deadline: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Record completed 0-indexed ``step`` duration; returns ETA report once at ``start_step + 10``."""
        if self._checked:
            return None
        completed_in_run = (int(step) - self.start_step) + 1
        if completed_in_run > self.warmup_skip:
            self._durations.append(max(0.0, float(step_s)))
        elif self.check_offset <= self.warmup_skip:
            self._durations.append(max(0.0, float(step_s)))

        if completed_in_run < self.check_offset:
            return None

        self._checked = True
        steady_s = float(statistics.median(self._durations)) if self._durations else float(step_s)
        completed_total = int(step) + 1
        remaining_steps = max(0, self.total_steps - completed_total)
        proj_rem_s = remaining_steps * steady_s
        now = float(self._now())
        proj_finish = now + proj_rem_s
        proj_finish_utc = datetime.fromtimestamp(proj_finish, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        deadline_utc: Optional[str] = None
        headroom_s: Optional[float] = None
        needs_chaining = False
        if deadline is not None:
            safe_deadline = float(deadline) - self.export_buffer_seconds
            deadline_utc = datetime.fromtimestamp(float(deadline), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            headroom_s = safe_deadline - proj_finish
            needs_chaining = headroom_s < 0.0

        if needs_chaining:
            msg = (
                f"[hpc-safety][Step-10 ETA WARNING] step={completed_total}/{self.total_steps} "
                f"steady={steady_s:.2f}s/step rem={proj_rem_s / 60.0:.1f}m "
                f"proj_finish={proj_finish_utc} exceeds deadline-15m (deadline={deadline_utc}, "
                f"shortfall={-headroom_s / 60.0:.1f}m) -> job chaining WILL be needed "
                f"(WallClockGuard will save atomic checkpoint before exit)."
            )
        else:
            hd_str = f", headroom={headroom_s / 60.0:.1f}m vs deadline-15m ({deadline_utc})" if headroom_s is not None else ""
            msg = (
                f"[hpc-safety][Step-10 ETA] step={completed_total}/{self.total_steps} "
                f"steady={steady_s:.2f}s/step rem={proj_rem_s / 60.0:.1f}m "
                f"proj_finish={proj_finish_utc}{hd_str}"
            )

        return {
            "checked_at_step": completed_total,
            "steady_step_s": round(steady_s, 3),
            "remaining_steps": remaining_steps,
            "projected_remaining_s": round(proj_rem_s, 1),
            "projected_finish_utc": proj_finish_utc,
            "deadline_utc": deadline_utc,
            "headroom_s": round(headroom_s, 1) if headroom_s is not None else None,
            "needs_chaining": needs_chaining,
            "message": msg,
        }


def check_divergence(
    loss_val: float,
    gnorm_val: float,
    step: int,
    init_loss: Optional[float],
    *,
    explosion_ratio: float = 50.0,
    explosion_abs_floor: float = 20.0,
    abort: bool = True,
) -> Optional[str]:
    """Detect NaN/Inf at any step and loss explosion (> 50x init_loss and > 20.0).

    Raises ``TrainingDivergenceError`` when ``abort=True``, otherwise returns the warning reason.
    """
    loss_f = float(loss_val)
    gnorm_f = float(gnorm_val)

    reason: Optional[str] = None
    if not math.isfinite(loss_f) or not math.isfinite(gnorm_f):
        reason = f"Non-finite training metric at step {step}: loss={loss_f}, gnorm={gnorm_f}"
    elif (
        int(step) >= 1
        and init_loss is not None
        and math.isfinite(float(init_loss))
        and float(init_loss) > 0.0
        and loss_f > float(explosion_ratio) * float(init_loss)
        and loss_f > float(explosion_abs_floor)
    ):
        reason = (
            f"Loss explosion detected at step {step}: loss={loss_f:.4f} > "
            f"{explosion_ratio:.1f}x init_loss ({float(init_loss):.4f}) and > {explosion_abs_floor:.1f}"
        )

    if reason is not None and abort:
        raise TrainingDivergenceError(reason)
    return reason


# -----------------------------------------------------------------------------
# Distributed OffloadedAdamW State Gather & Restore (EP-Router Aware)
# -----------------------------------------------------------------------------


def gather_offloaded_adamw_state(
    opt: Any,
    model: nn.Module,
    *,
    dist_mod: Any = None,
    rank: int = 0,
) -> Optional[dict[str, Any]]:
    """Gather OffloadedAdamW state across EP ranks without duplicating replicated LoRA moments.

    Saves replicated LoRA parameter states once (from rank 0) and gathers only rank-local
    ``f1_router_lora`` parameter states (~1-2 MB/rank) via ``dist.gather_object``.
    """
    dm = dist if dist_mod is None else dist_mod
    id_to_name = {id(p): name for name, p in model.named_parameters()}
    sd = opt.state_dict()

    idx_to_name: dict[int, str] = {}
    for cur_pg, saved_pg in zip(opt.param_groups, sd["param_groups"]):
        for p, idx in zip(cur_pg["params"], saved_pg["params"]):
            idx_to_name[int(idx)] = id_to_name[id(p)]

    replicated_state: dict[str, dict[str, Any]] = {}
    router_state: dict[str, dict[str, Any]] = {}
    for idx, st in sd["state"].items():
        pname = idx_to_name[int(idx)]
        if "f1_router_lora" in pname:
            router_state[pname] = st
        elif rank == 0:
            replicated_state[pname] = st

    if _is_dist_active(dm):
        world = dm.get_world_size()
        gathered: Optional[list[dict[str, dict[str, Any]]]] = [None] * world if rank == 0 else None  # type: ignore[list-item]
        dm.gather_object(router_state, gathered, dst=0)
        if rank != 0:
            return None
        assert gathered is not None
        ep_router_state = {r: d for r, d in enumerate(gathered) if d}
    else:
        ep_router_state = {0: router_state} if router_state else {}

    pg_meta = [
        {k: v for k, v in pg.items() if k != "params"}
        for pg in sd["param_groups"]
    ]
    return {
        "format": "named_distributed_v1",
        "param_groups_meta": pg_meta,
        "replicated_state": replicated_state,
        "ep_router_state": ep_router_state,
    }


def load_offloaded_adamw_state(
    opt: Any,
    model: nn.Module,
    saved: dict[str, Any],
    *,
    rank: int = 0,
) -> dict[str, int]:
    """Restore OffloadedAdamW state on this rank (supporting EP-sharded router LoRAs)."""
    if saved.get("format") != "named_distributed_v1":
        opt.load_state_dict(saved)
        return {"restored_params": len(saved.get("state", {})), "router_params": 0}

    id_to_name = {id(p): name for name, p in model.named_parameters()}
    replicated_state: dict[str, dict[str, Any]] = saved.get("replicated_state", {})
    ep_router_all: dict[Any, dict[str, dict[str, Any]]] = saved.get("ep_router_state", {})
    my_router_state: dict[str, dict[str, Any]] = (
        ep_router_all.get(rank) or ep_router_all.get(str(rank)) or {}
    )
    pg_meta_list = saved.get("param_groups_meta", [])

    local_groups: list[dict[str, Any]] = []
    local_state: dict[int, dict[str, Any]] = {}
    next_idx = 0
    router_restored = 0
    for g_idx, cur_pg in enumerate(opt.param_groups):
        meta = pg_meta_list[g_idx] if g_idx < len(pg_meta_list) else {}
        idxs: list[int] = []
        for p in cur_pg["params"]:
            idx = next_idx
            next_idx += 1
            idxs.append(idx)
            pname = id_to_name[id(p)]
            if "f1_router_lora" in pname:
                st = my_router_state.get(pname)
                if st is not None:
                    local_state[idx] = st
                    router_restored += 1
            else:
                st = replicated_state.get(pname)
                if st is not None:
                    local_state[idx] = st
        local_groups.append(
            {
                "lr": float(meta.get("lr", cur_pg["lr"])),
                "betas": tuple(meta.get("betas", cur_pg["betas"])),
                "weight_decay": float(meta.get("weight_decay", cur_pg["weight_decay"])),
                "eps": float(meta.get("eps", cur_pg["eps"])),
                "params": idxs,
            }
        )

    opt.load_state_dict({"state": local_state, "param_groups": local_groups})
    return {"restored_params": len(local_state), "router_params": router_restored}
