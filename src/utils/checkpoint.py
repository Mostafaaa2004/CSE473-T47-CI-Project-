"""Crash-proof atomic checkpointing, resuming, history logging, SHA-256 registry, and trial tracking."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.seed import get_rng_state

# Allow testing non-PyTorch helpers locally while enabling full .pt saves in Colab.
try:
    import torch
except ImportError:
    torch = None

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


def atomic_write_file(target_path, write_fn):
    """Write to a temp file in the same folder, then swap into target_path atomically."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def sha256_file(path: str | Path) -> str:
    """Compute a chunked SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_checkpoint(csv_path: str | Path, row_dict: dict[str, Any]) -> dict[str, str]:
    """Atomically upsert a checkpoint record by ``checkpoint_id`` in ``results/checkpoints.csv``."""
    path = Path(csv_path)
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)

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
    """Look up a checkpoint row by ``checkpoint_id`` in ``results/checkpoints.csv``."""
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


def get_run_paths(run_dir):
    """Return the standard 4 artifact paths inside one run's folder."""
    run_path = Path(run_dir)
    return {
        "run_dir": run_path,
        "last_pt": run_path / "last.pt",
        "best_pt": run_path / "best.pt",
        "history_csv": run_path / "history.csv",
        "done_json": run_path / "done.json",
    }


def check_run_status(run_dir):
    """Decide on startup whether to skip ('done'), resume ('resume'), or start fresh."""
    paths = get_run_paths(run_dir)
    if paths["done_json"].exists():
        summary = json.loads(paths["done_json"].read_text(encoding="utf-8"))
        return "done", summary
    if paths["last_pt"].exists():
        return "resume", paths["last_pt"]
    return "fresh", None


def _require_torch():
    if torch is None:
        raise ImportError("PyTorch is required to save or load .pt checkpoints.")


def save_checkpoint(path, payload):
    """Atomically save a PyTorch checkpoint dict to disk."""
    _require_torch()

    def _write(tmp_path):
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    atomic_write_file(path, _write)


def load_checkpoint(path):
    """Load a PyTorch checkpoint onto CPU safely across PyTorch 2.x versions."""
    _require_torch()
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def build_checkpoint_payload(
    model,
    optimizer,
    epoch,
    global_step,
    best_val,
    no_improve_epochs,
    history,
    total_train_time_sec,
    peak_gpu_mem_bytes,
    scheduler=None,
    extra=None,
):
    """Pack every required training state and RNG snapshot into one dict."""
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val": float(best_val),
        "no_improve_epochs": int(no_improve_epochs),
        "history": list(history),
        "total_train_time_sec": float(total_train_time_sec),
        "peak_gpu_mem_bytes": int(peak_gpu_mem_bytes),
        "rng_state": get_rng_state(),
    }
    if extra is not None:
        payload["extra"] = extra
    return payload


def write_history_csv(csv_path, history):
    """Rewrite history.csv atomically from the full history list (prevents duplicate rows)."""
    if not history:
        return
    fieldnames = list(history[0].keys())

    def _write(tmp_path):
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    atomic_write_file(csv_path, _write)


def save_epoch_state(run_dir, payload, is_best=False):
    """Save last.pt + history.csv at end of checkpoint interval, and best.pt when VAL improves."""
    paths = get_run_paths(run_dir)
    paths["run_dir"].mkdir(parents=True, exist_ok=True)
    save_checkpoint(paths["last_pt"], payload)
    write_history_csv(paths["history_csv"], payload["history"])
    if is_best:
        save_checkpoint(paths["best_pt"], payload)


def mark_run_done(run_dir, summary):
    """Atomically write done.json once training finishes."""
    paths = get_run_paths(run_dir)
    atomic_write_file(
        paths["done_json"],
        lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
    )


def get_current_peak_gpu_bytes(device=None):
    """Return peak GPU memory allocated in bytes during this session (0 on CPU)."""
    if torch is None or not torch.cuda.is_available():
        return 0
    if device is not None and getattr(device, "type", None) != "cuda":
        return 0
    return int(torch.cuda.max_memory_allocated(device))


def update_peak_gpu_bytes(prev_peak_bytes=0, device=None):
    """Keep the running maximum of peak GPU memory across crash/resume sessions."""
    return max(int(prev_peak_bytes), get_current_peak_gpu_bytes(device=device))


def load_completed_trial_ids(trials_csv_path):
    """Return the set of trial_id values already saved in trials.csv."""
    path = Path(trials_csv_path)
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = (row.get("trial_id") or "").strip()
            if tid:
                completed.add(tid)
    return completed


def append_trial_row(trials_csv_path, row_dict):
    """Immediately append one finished hyperparameter trial to trials.csv atomically."""
    path = Path(trials_csv_path)
    rows = []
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

    def _write(tmp_path):
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write_file(path, _write)
