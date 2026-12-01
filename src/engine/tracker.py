"""JSON run telemetry tracker writing/updating ``results/runs/<run_id>.json``."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.checkpoint import atomic_write_file


def _resolve_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root}", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _resolve_member(member: str | None, repo_root: Path) -> str:
    if member:
        return member
    env_member = os.environ.get("TEAM_MEMBER")
    if env_member:
        return env_member
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root}", "config", "user.name"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if out.strip():
            return out.strip()
    except Exception:
        pass
    return "unknown"


class RunTracker:
    """Manages atomic JSON run records in ``results/runs/<run_id>.json``."""

    def __init__(
        self,
        run_id: str,
        task: str,
        config: dict[str, Any],
        runs_dir: str | Path,
        member: str | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.run_id = run_id
        self.runs_dir = Path(runs_dir)
        self.json_path = self.runs_dir / f"{run_id}.json"
        root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent.parent

        if self.json_path.exists():
            self.record: dict[str, Any] = json.loads(
                self.json_path.read_text(encoding="utf-8")
            )
            self.record["git_commit"] = _resolve_git_commit(root)
        else:
            self.record = {
                "run_id": run_id,
                "task": task,
                "status": "initialized",
                "member": _resolve_member(member, root),
                "git_commit": _resolve_git_commit(root),
                "config": config,
                "seed": config.get("seed"),
                "gpu_name": "unknown",
                "hardware": "unknown",
                "num_params": None,
                "total_train_time_sec": 0.0,
                "peak_gpu_mem_mb": 0.0,
                "inference_ms_per_img": None,
                "best_checkpoint_path": None,
                "best_checkpoint_sha256": None,
                "val_metrics": None,
                "test_metrics": None,
                "error": None,
                "updated_utc": None,
            }

    def _flush(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.record["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_file(
            self.json_path,
            lambda tmp: tmp.write_text(json.dumps(self.record, indent=2), encoding="utf-8"),
        )

    def start(self, hardware_info: dict[str, Any] | None = None, num_params: int | None = None) -> None:
        self.record["status"] = "running"
        if hardware_info:
            self.record.update(hardware_info)
        if num_params is not None:
            self.record["num_params"] = int(num_params)
        self._flush()

    def update(self, **fields: Any) -> None:
        self.record.update(fields)
        self._flush()

    def finish(self, **fields: Any) -> None:
        self.record["status"] = "completed"
        self.record.update(fields)
        self._flush()

    def fail(self, error: BaseException | str) -> None:
        self.record["status"] = "failed"
        self.record["error"] = repr(error)
        self._flush()
