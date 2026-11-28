# Crash-proof atomic checkpointing, resuming, history logging, and trial tracking.

import csv
import json
import os
import tempfile
from pathlib import Path

from src.utils.seed import get_rng_state

# Allow testing non-PyTorch helpers locally while enabling full .pt saves in Colab.
try:
    import torch
except ImportError:
    torch = None


def atomic_write_file(target_path, write_fn):
    """Write to a temp file in the same folder, then swap into target_path atomically.

    If Colab disconnects mid-write, target_path stays untouched instead of corrupting.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        os.replace(str(tmp_path), str(target))
    finally:
        # Remove leftover temp file if writing raised an error before os.replace.
        if tmp_path.exists():
            tmp_path.unlink()


def get_run_paths(run_dir):
    """Return the standard 4 artifact paths inside one run's folder on Drive."""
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
        # Run already finished completely; return saved summary so caller skips retraining.
        summary = json.loads(paths["done_json"].read_text(encoding="ascii"))
        return "done", summary
    if paths["last_pt"].exists():
        # Interrupted mid-run; return last.pt path so caller resumes from last saved epoch.
        return "resume", paths["last_pt"]
    return "fresh", None


def _require_torch():
    if torch is None:
        raise ImportError("PyTorch is required to save or load .pt checkpoints.")


def save_checkpoint(path, payload):
    """Atomically save a PyTorch checkpoint dict to disk."""
    _require_torch()

    def _write(tmp_path):
        # Write via an open binary handle so torch.save never alters the temp filename.
        with tmp_path.open("wb") as f:
            torch.save(payload, f)

    atomic_write_file(path, _write)


def load_checkpoint(path):
    """Load a PyTorch checkpoint onto CPU safely across PyTorch 2.x versions."""
    _require_torch()
    try:
        # PyTorch 2.6+ defaults to weights_only=True, which blocks NumPy RNG state arrays.
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        # Older PyTorch releases (<1.13) do not accept the weights_only keyword.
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
        with tmp_path.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    atomic_write_file(csv_path, _write)


def save_epoch_state(run_dir, payload, is_best=False):
    """Save last.pt + history.csv at end of every epoch, and best.pt when VAL improves."""
    paths = get_run_paths(run_dir)
    paths["run_dir"].mkdir(parents=True, exist_ok=True)
    save_checkpoint(paths["last_pt"], payload)
    write_history_csv(paths["history_csv"], payload["history"])
    if is_best:
        save_checkpoint(paths["best_pt"], payload)


def mark_run_done(run_dir, summary):
    """Atomically write done.json once all epochs (or early stopping) finish."""
    paths = get_run_paths(run_dir)
    atomic_write_file(
        paths["done_json"],
        lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="ascii"),
    )


def get_current_peak_gpu_bytes():
    """Return peak GPU memory allocated in bytes during this session (0 on CPU)."""
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def update_peak_gpu_bytes(prev_peak_bytes=0):
    """Keep the running maximum of peak GPU memory across crash/resume sessions."""
    return max(int(prev_peak_bytes), get_current_peak_gpu_bytes())


def load_completed_trial_ids(trials_csv_path):
    """Return the set of trial_id values already saved in trials.csv."""
    path = Path(trials_csv_path)
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="ascii", newline="") as f:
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
        with path.open("r", encoding="ascii", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                for key in row_dict.keys():
                    if key not in fieldnames:
                        fieldnames.append(key)
            rows = list(reader)

    rows.append(row_dict)

    def _write(tmp_path):
        with tmp_path.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write_file(path, _write)
