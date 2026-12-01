"""YAML configuration loader, validator, and project path helpers."""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


@lru_cache(maxsize=4)
def load_base_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the shared base configuration from ``configs/base.yaml``."""
    cfg_path = Path(path).expanduser().resolve() if path else DEFAULT_BASE_CONFIG_PATH
    cfg = _read_yaml(cfg_path)
    for section in ("dataset", "splits", "augmentation", "protocol", "paths"):
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {cfg_path}")
    return cfg


def validate_config(cfg: dict[str, Any], source_path: Path | None = None) -> None:
    """Validate experiment config invariants (required sections and trial caps)."""
    src_label = str(source_path) if source_path else "<config>"
    if "run_id" not in cfg or not cfg["run_id"]:
        raise ValueError(f"Config {src_label} must define a non-empty 'run_id'")
    if "task" not in cfg or not cfg["task"]:
        raise ValueError(f"Config {src_label} must define 'task'")
    if "model" not in cfg or not isinstance(cfg["model"], dict) or "type" not in cfg["model"]:
        raise ValueError(f"Config {src_label} must define 'model.type'")

    max_trials = int(cfg["protocol"]["max_trials_per_model"])
    trials = cfg.get("trials")
    if trials is not None:
        if not isinstance(trials, list) or len(trials) == 0:
            raise ValueError(f"Config {src_label} 'trials' must be a non-empty list")
        if len(trials) > max_trials:
            raise ValueError(
                f"Config {src_label} defines {len(trials)} trials, exceeding max_trials_per_model={max_trials}"
            )
        seen_ids: set[str] = set()
        for trial in trials:
            tid = trial.get("trial_id")
            if not tid:
                raise ValueError(f"Every trial in {src_label} must define 'trial_id'")
            if tid in seen_ids:
                raise ValueError(f"Duplicate trial_id '{tid}' in {src_label}")
            seen_ids.add(tid)


def load_config(
    yaml_path: str | Path,
    overrides: dict[str, Any] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load an experiment or sweep YAML merged onto ``configs/base.yaml``."""
    exp_path = Path(yaml_path).expanduser().resolve()
    exp_cfg = _read_yaml(exp_path)

    base_ref = exp_cfg.get("base_config")
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (PROJECT_ROOT / base_path).resolve()
        base_cfg = load_base_config(base_path)
    else:
        base_cfg = load_base_config()

    merged = deep_merge(base_cfg, exp_cfg)
    if overrides:
        merged = deep_merge(merged, overrides)

    if validate and ("trials" in merged or "task" in exp_cfg):
        validate_config(merged, source_path=exp_path)

    merged["_config_path"] = str(exp_path)
    return merged


def get_classes(base_cfg: dict[str, Any] | None = None) -> list[tuple[int, str, str]]:
    """Return ``[(label, synset, name), ...]`` from ``configs/base.yaml``."""
    cfg = base_cfg if base_cfg is not None else load_base_config()
    return [
        (int(item["label"]), str(item["synset"]), str(item["name"]))
        for item in cfg["dataset"]["classes"]
    ]


def get_synset_maps(
    base_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, int], dict[int, str], dict[int, str]]:
    """Return ``(SYNSET_TO_LABEL, LABEL_TO_SYNSET, LABEL_TO_NAME)``."""
    classes = get_classes(base_cfg)
    synset_to_label = {synset: label for label, synset, _name in classes}
    label_to_synset = {label: synset for label, synset, _name in classes}
    label_to_name = {label: name for label, _synset, name in classes}
    return synset_to_label, label_to_synset, label_to_name


def get_paths(project_root: str | Path | None = None) -> dict[str, Path]:
    """Return standard project paths for local, Kaggle, or Google Drive execution."""
    base_cfg = load_base_config()
    npz_filename = str(base_cfg["dataset"]["npz_filename"])

    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
    elif os.environ.get("CI_PROJECT_ROOT"):
        root = Path(os.environ["CI_PROJECT_ROOT"]).expanduser().resolve()
    else:
        root = PROJECT_ROOT

    data_dir = root / "data"
    results_dir = root / "results"

    return {
        "root": root,
        "configs_dir": root / "configs",
        "data_dir": data_dir,
        "results_dir": results_dir,
        "runs_dir": results_dir / "runs",
        "tables_dir": results_dir / "tables",
        "figures_dir": results_dir / "figures",
        "checkpoints_csv": results_dir / "checkpoints.csv",
        "predictions_md": results_dir / "predictions.md",
        "npz_path": data_dir / npz_filename,
        "splits_json_path": data_dir / "splits.json",
        "meta_json_path": data_dir / "dataset_meta.json",
        "checksum_path": data_dir / "checksums.json",
        "train_idx_path": data_dir / "train_indices.npy",
        "val_idx_path": data_dir / "val_indices.npy",
        "test_idx_path": data_dir / "test_indices.npy",
        "train_10pct_idx_path": data_dir / "train_10pct_indices.npy",
    }
