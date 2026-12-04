"""Object-graph Checkpointer, atomic .pt/.csv persistence, SHA-256 registry, and trial tracking."""

from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from madgan.core.io import atomic_write_file, sha256_file
from madgan.core.seed import get_rng_state, set_rng_state
from madgan.core.types import TrainState

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

CHECKPOINT_CSV_FIELDS = [
    "checkpoint_id",
    "run_id",
    "model_type",
    "split_regime",
    "seed",
    "drive_rel_path",
    "sha256",
    "val_metric_name",
    "val_metric_value",
    "created_utc",
]


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required to save or load .pt checkpoints.")


def get_run_paths(run_dir: str | Path) -> dict[str, Path]:
    """Return the standard 4 artifact paths inside one run's folder."""
    run_path = Path(run_dir)
    return {
        "run_dir": run_path,
        "last_pt": run_path / "last.pt",
        "best_pt": run_path / "best.pt",
        "history_csv": run_path / "history.csv",
        "done_json": run_path / "done.json",
    }


def check_run_status(run_dir: str | Path) -> tuple[str, Any]:
    """Decide on startup whether to skip ('done'), resume ('resume'), or start fresh ('fresh')."""
    paths = get_run_paths(run_dir)
    if paths["done_json"].exists():
        summary = json.loads(paths["done_json"].read_text(encoding="utf-8"))
        return "done", summary
    if paths["last_pt"].exists():
        return "resume", paths["last_pt"]
    return "fresh", None


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically save a PyTorch checkpoint dict to disk with fsync."""
    _require_torch()

    def _write(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    atomic_write_file(path, _write)


def load_checkpoint(
    path: str | Path,
    map_location: str | Any = "cpu",
) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely across PyTorch 2.x versions."""
    _require_torch()
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def write_history_csv(csv_path: str | Path, history: list[dict[str, Any]]) -> None:
    """Rewrite ``history.csv`` atomically from the full history list (prevents duplicate rows)."""
    if not history:
        return
    fieldnames = list(history[0].keys())
    for row in history[1:]:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    def _write(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    atomic_write_file(csv_path, _write)


def mark_run_done(run_dir: str | Path, summary: dict[str, Any]) -> Path:
    """Atomically write ``done.json`` once training finishes."""
    paths = get_run_paths(run_dir)
    atomic_write_file(
        paths["done_json"],
        lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
    )
    return paths["done_json"]


def register_checkpoint(csv_path: str | Path, row_dict: dict[str, Any]) -> dict[str, str]:
    """Atomically upsert a checkpoint record by ``checkpoint_id`` in ``checkpoints.csv``."""
    path = Path(csv_path)
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    normalized: dict[str, str] = {field: "" for field in CHECKPOINT_CSV_FIELDS}
    for field in CHECKPOINT_CSV_FIELDS:
        if field in row_dict and row_dict[field] is not None:
            normalized[field] = str(row_dict[field])
    if not normalized["created_utc"]:
        normalized["created_utc"] = datetime.now(timezone.utc).isoformat()
    if not normalized["checkpoint_id"]:
        raise ValueError("checkpoint_id is required when registering a checkpoint.")

    updated_rows: list[dict[str, str]] = []
    replaced = False
    for row in existing_rows:
        if (row.get("checkpoint_id") or "").strip() == normalized["checkpoint_id"]:
            updated_rows.append(normalized)
            replaced = True
        else:
            updated_rows.append({k: str(row.get(k, "")) for k in CHECKPOINT_CSV_FIELDS})
    if not replaced:
        updated_rows.append(normalized)

    def _write(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CHECKPOINT_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(updated_rows)

    atomic_write_file(path, _write)
    return normalized


def lookup_checkpoint(csv_path: str | Path, checkpoint_id: str) -> dict[str, str] | None:
    """Look up a checkpoint row by ``checkpoint_id`` in ``checkpoints.csv``."""
    path = Path(csv_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("checkpoint_id") or "").strip() == checkpoint_id:
                return row
    return None


def verify_checkpoint_sha256(ckpt_path: str | Path, expected_sha256: str) -> bool:
    """Verify a checkpoint file's live SHA-256 matches ``expected_sha256``."""
    return sha256_file(ckpt_path) == str(expected_sha256).strip()


def get_current_peak_gpu_bytes(device: Any = None) -> int:
    """Return peak GPU memory allocated in bytes during this session (0 on CPU)."""
    if torch is None or not torch.cuda.is_available():
        return 0
    if device is not None and getattr(device, "type", None) != "cuda":
        return 0
    return int(torch.cuda.max_memory_allocated(device))


def update_peak_gpu_bytes(prev_peak_bytes: int = 0, device: Any = None) -> int:
    """Keep the running maximum of peak GPU memory across crash/resume sessions."""
    return max(int(prev_peak_bytes), get_current_peak_gpu_bytes(device=device))


def load_completed_trial_ids(trials_csv_path: str | Path) -> set[str]:
    """Return the set of ``trial_id`` values already saved in ``trials.csv``."""
    path = Path(trials_csv_path)
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = (row.get("trial_id") or "").strip()
            if tid:
                completed.add(tid)
    return completed


def append_trial_row(trials_csv_path: str | Path, row_dict: dict[str, Any]) -> None:
    """Immediately append one finished hyperparameter trial to ``trials.csv`` atomically."""
    path = Path(trials_csv_path)
    rows: list[dict[str, Any]] = []
    fieldnames = list(row_dict.keys())

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                for key in row_dict.keys():
                    if key not in fieldnames:
                        fieldnames.append(key)
            rows = list(reader)

    rows.append(row_dict)

    def _write(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write_file(path, _write)


class Checkpointer:
    """TF-style object-graph checkpointer saving model, multi-optimizers, schedulers, callbacks, and RNG."""

    def __init__(
        self,
        run_dir: str | Path,
        checkpoints_csv: str | Path | None = None,
        results_root: str | Path | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.checkpoints_csv = Path(checkpoints_csv) if checkpoints_csv is not None else None
        self.results_root = Path(results_root) if results_root is not None else None

    def _relative_to_results(self, path: Path) -> str:
        if self.results_root is not None:
            try:
                return str(path.resolve().relative_to(self.results_root.resolve()))
            except ValueError:
                return str(path)
        return str(path)

    def save(
        self,
        *,
        model: Any,
        optimizers: dict[str, Any],
        schedulers: dict[str, Any],
        callbacks: list[Any],
        state: TrainState,
        train_loader: Any = None,
        is_best: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Persist ``last.pt``, ``history.csv``, and optional ``best.pt`` atomically."""
        paths = get_run_paths(self.run_dir)
        paths["run_dir"].mkdir(parents=True, exist_ok=True)

        cb_states: dict[str, dict[str, Any]] = {}
        for cb in callbacks:
            if hasattr(cb, "state_dict"):
                cb_state = cb.state_dict()
                if cb_state:
                    cb_states[str(cb.state_key)] = cb_state

        model_cls = type(model)
        model_config = model.get_config() if hasattr(model, "get_config") else {}

        payload: dict[str, Any] = {
            "model_class": f"{model_cls.__module__}.{model_cls.__qualname__}",
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
            "schedulers": {
                name: sched.state_dict()
                for name, sched in schedulers.items()
                if sched is not None
            },
            "callbacks": cb_states,
            "train_state": {
                "epoch": int(state.epoch),
                "global_step": int(state.global_step),
                "best_metric": float(state.best_metric),
                "monitor_name": str(state.monitor_name),
                "monitor_mode": str(state.monitor_mode),
                "no_improve_evals": int(state.no_improve_evals),
                "history": list(state.history),
                "total_train_time_sec": float(state.total_train_time_sec),
                "peak_gpu_bytes": int(state.peak_gpu_bytes),
            },
            "rng_state": get_rng_state(),
            "extra": dict(extra) if extra else {},
        }

        gen = getattr(train_loader, "generator", None)
        if gen is not None:
            payload["train_loader_generator_state"] = gen.get_state()

        save_checkpoint(paths["last_pt"], payload)
        write_history_csv(paths["history_csv"], state.history)

        is_finite_best = math.isfinite(float(state.best_metric))
        if is_finite_best and (is_best or not paths["best_pt"].exists()):
            save_checkpoint(paths["best_pt"], payload)

        return paths["last_pt"]

    def restore(
        self,
        *,
        model: Any,
        optimizers: dict[str, Any],
        schedulers: dict[str, Any],
        callbacks: list[Any],
        state: TrainState,
        train_loader: Any = None,
    ) -> dict[str, Any]:
        """Restore full object graph from ``last.pt``."""
        paths = get_run_paths(self.run_dir)
        ckpt = load_checkpoint(paths["last_pt"], map_location="cpu")

        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        opt_states = ckpt.get("optimizers", {})
        for name, opt in optimizers.items():
            if name in opt_states:
                opt.load_state_dict(opt_states[name])

        sched_states = ckpt.get("schedulers", {})
        for name, sched in schedulers.items():
            if sched is not None and name in sched_states:
                sched.load_state_dict(sched_states[name])

        cb_states = ckpt.get("callbacks", {})
        for cb in callbacks:
            key = getattr(cb, "state_key", type(cb).__name__)
            if key in cb_states and hasattr(cb, "load_state_dict"):
                cb.load_state_dict(cb_states[key])

        ts = ckpt.get("train_state", {})
        state.epoch = int(ts.get("epoch", 0))
        state.global_step = int(ts.get("global_step", 0))
        state.best_metric = float(ts.get("best_metric", float("inf")))
        state.monitor_name = str(ts.get("monitor_name", state.monitor_name))
        state.monitor_mode = str(ts.get("monitor_mode", state.monitor_mode))
        state.no_improve_evals = int(ts.get("no_improve_evals", 0))
        state.history = list(ts.get("history", []))
        state.total_train_time_sec = float(ts.get("total_train_time_sec", 0.0))
        state.peak_gpu_bytes = int(ts.get("peak_gpu_bytes", 0))

        set_rng_state(ckpt.get("rng_state"))
        gen = getattr(train_loader, "generator", None)
        gen_state = ckpt.get("train_loader_generator_state")
        if gen is not None and gen_state is not None:
            gen.set_state(gen_state)

        return ckpt

    def load_best_weights(self, model: Any) -> Path | None:
        """Load ``best.pt`` weights onto ``model`` if ``best.pt`` exists."""
        best_pt = get_run_paths(self.run_dir)["best_pt"]
        if best_pt.exists():
            ckpt = load_checkpoint(best_pt, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            return best_pt
        return None

    def register_best(
        self,
        *,
        checkpoint_id: str,
        run_id: str,
        model_type: str,
        split_regime: str,
        seed: int,
        val_metric_name: str,
        val_metric_value: float,
    ) -> tuple[str | None, str | None]:
        """Compute SHA-256 of ``best.pt`` and upsert into ``checkpoints.csv``."""
        best_pt = get_run_paths(self.run_dir)["best_pt"]
        if not best_pt.exists():
            return None, None
        digest = sha256_file(best_pt)
        if self.checkpoints_csv is not None:
            rel_path = self._relative_to_results(best_pt)
            register_checkpoint(
                self.checkpoints_csv,
                {
                    "checkpoint_id": checkpoint_id,
                    "run_id": run_id,
                    "model_type": model_type,
                    "split_regime": split_regime,
                    "seed": seed,
                    "drive_rel_path": rel_path,
                    "sha256": digest,
                    "val_metric_name": val_metric_name,
                    "val_metric_value": round(float(val_metric_value), 6),
                },
            )
        return str(best_pt), digest


__all__ = [
    "CHECKPOINT_CSV_FIELDS",
    "Checkpointer",
    "append_trial_row",
    "check_run_status",
    "get_current_peak_gpu_bytes",
    "get_run_paths",
    "load_checkpoint",
    "load_completed_trial_ids",
    "lookup_checkpoint",
    "mark_run_done",
    "register_checkpoint",
    "save_checkpoint",
    "update_peak_gpu_bytes",
    "verify_checkpoint_sha256",
    "write_history_csv",
]
