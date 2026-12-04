"""Zero-import-time YAML config loader, override normalizer, collision guard, and paths."""

from __future__ import annotations

import copy
import hashlib
import importlib.resources
import json
import os
import warnings
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
_REQUIRED_BASE_SECTIONS = ("dataset", "splits", "augmentation", "protocol", "paths")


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


def _validate_base_config(cfg: dict[str, Any], source_label: str) -> dict[str, Any]:
    for section in _REQUIRED_BASE_SECTIONS:
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {source_label}")
    return copy.deepcopy(cfg)


def load_packaged_defaults() -> dict[str, Any]:
    """Load the bundled ``madgan/core/defaults.yaml`` fallback config."""
    resource = importlib.resources.files("madgan.core").joinpath("defaults.yaml")
    data = yaml.safe_load(resource.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Packaged defaults.yaml must parse to a mapping.")
    return _validate_base_config(data, "madgan.core/defaults.yaml")


def load_base_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the base configuration with explicit > env > cwd > repo > packaged precedence."""
    if path is not None:
        cfg_path = Path(path).expanduser().resolve()
        return _validate_base_config(_read_yaml(cfg_path), str(cfg_path))

    env_path = os.environ.get("MADGAN_BASE_CONFIG")
    if env_path:
        cfg_path = Path(env_path).expanduser().resolve()
        return _validate_base_config(_read_yaml(cfg_path), str(cfg_path))

    cwd_candidate = Path.cwd() / "configs" / "base.yaml"
    if cwd_candidate.is_file():
        return _validate_base_config(_read_yaml(cwd_candidate), str(cwd_candidate))

    if DEFAULT_BASE_CONFIG_PATH.is_file():
        return _validate_base_config(
            _read_yaml(DEFAULT_BASE_CONFIG_PATH), str(DEFAULT_BASE_CONFIG_PATH)
        )

    return load_packaged_defaults()


def _set_nested_path(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p.strip() for p in dotted_key.split(".")]
    if any(not p for p in parts):
        raise ValueError(f"Invalid dotted override key: {dotted_key!r}")
    curr = target
    for part in parts[:-1]:
        existing = curr.get(part)
        if existing is None:
            curr[part] = {}
        elif not isinstance(existing, dict):
            raise ValueError(
                f"Conflicting override at {part!r} while setting {dotted_key!r}: "
                f"existing non-dict value {existing!r}."
            )
        curr = curr[part]

    leaf = parts[-1]
    existing_leaf = curr.get(leaf)
    if isinstance(existing_leaf, dict) and not isinstance(value, dict):
        raise ValueError(
            f"Conflicting override for {dotted_key!r}: cannot overwrite nested dict with {value!r}."
        )
    if isinstance(existing_leaf, dict) and isinstance(value, dict):
        curr[leaf] = deep_merge(existing_leaf, value)
    else:
        curr[leaf] = copy.deepcopy(value)


def normalize_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Expand dotted keys (e.g. ``'model.latent_dim'``) and merge nested dicts."""
    if not overrides:
        return {}
    normalized: dict[str, Any] = {}
    # Apply non-dotted keys first so nested dicts merge cleanly with dotted keys.
    for key, value in overrides.items():
        if "." not in str(key):
            if isinstance(value, dict):
                _set_nested_path(normalized, str(key), normalize_overrides(value))
            else:
                _set_nested_path(normalized, str(key), value)
    for key, value in overrides.items():
        if "." in str(key):
            val = normalize_overrides(value) if isinstance(value, dict) else value
            _set_nested_path(normalized, str(key), val)
    return normalized


def parse_cli_overrides(items: list[str] | None) -> dict[str, Any]:
    """Parse ``['key=val', ...]`` CLI strings via ``yaml.safe_load`` into nested overrides."""
    if not items:
        return {}
    raw: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must use 'key=value' format.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in override {item!r}.")
        raw[key] = yaml.safe_load(raw_val)
    return normalize_overrides(raw)


def apply_overrides(
    cfg: dict[str, Any],
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge ``overrides`` into a deep copy of ``cfg`` and record ``_applied_overrides``."""
    norm = normalize_overrides(overrides)
    if not norm:
        return copy.deepcopy(cfg)
    merged = deep_merge(cfg, norm)
    prior = cfg.get("_applied_overrides")
    if isinstance(prior, dict) and prior:
        merged["_applied_overrides"] = deep_merge(prior, norm)
    else:
        merged["_applied_overrides"] = norm
    return merged


def resolve_run_id_with_overrides(
    cfg: dict[str, Any],
    extra_overrides: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Guard canonical runs by appending ``__ov_<hash8>`` when overrides omit ``run_id``."""
    base_run_id = str(cfg.get("run_id", "")).strip()
    if not base_run_id:
        raise ValueError("Config must define a non-empty 'run_id'.")

    recorded = cfg.get("_applied_overrides")
    extra_norm = normalize_overrides(extra_overrides)
    if isinstance(recorded, dict) and recorded:
        combined = deep_merge(recorded, extra_norm) if extra_norm else copy.deepcopy(recorded)
    else:
        combined = extra_norm

    if not combined or "run_id" in combined:
        return base_run_id, False

    canonical = json.dumps(combined, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    guarded_id = f"{base_run_id}__ov_{digest}"
    warnings.warn(
        f"Overrides supplied without explicit 'run_id'; using {guarded_id!r} to protect canonical run {base_run_id!r}.",
        UserWarning,
        stacklevel=2,
    )
    return guarded_id, True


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
    base_config: str | Path | None = None,
) -> dict[str, Any]:
    """Load an experiment YAML merged onto ``base.yaml`` and apply dotted/nested overrides."""
    exp_path = Path(yaml_path).expanduser().resolve()
    exp_cfg = _read_yaml(exp_path)

    base_ref = base_config if base_config is not None else exp_cfg.get("base_config")
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (PROJECT_ROOT / base_path).resolve()
        base_cfg = load_base_config(base_path)
    else:
        base_cfg = load_base_config()

    merged = deep_merge(base_cfg, exp_cfg)
    if overrides:
        merged = apply_overrides(merged, overrides)

    if validate and ("trials" in merged or "task" in exp_cfg):
        validate_config(merged, source_path=exp_path)

    merged["_config_path"] = str(exp_path)
    return merged


def get_classes(base_cfg: dict[str, Any] | None = None) -> list[tuple[int, str, str]]:
    """Return ``[(label, synset, name), ...]`` from base configuration."""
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


__all__ = [
    "DEFAULT_BASE_CONFIG_PATH",
    "PROJECT_ROOT",
    "apply_overrides",
    "deep_merge",
    "get_classes",
    "get_paths",
    "get_synset_maps",
    "load_base_config",
    "load_config",
    "load_packaged_defaults",
    "normalize_overrides",
    "parse_cli_overrides",
    "resolve_run_id_with_overrides",
    "validate_config",
]
