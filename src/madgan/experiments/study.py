"""In-process cached sweep orchestrator, trial suite runner, and latent extractor."""

from __future__ import annotations

import copy
import csv
import json
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from madgan.core.config import (
    PROJECT_ROOT,
    deep_merge,
    normalize_overrides,
)
from madgan.core.io import atomic_write_file, sha256_file
from madgan.core.seed import set_seed
from madgan.data.datamodule import ImageNet10DataModule
from madgan.data.dataset import ImageNet10Dataset
from madgan.data.latents import LatentDataModule
from madgan.engine.callbacks import (
    Callback,
    CheckpointCallback,
    EarlyStoppingCallback,
    LiveNotebookCallback,
    ProgressCallback,
    RunRecordCallback,
    TensorBoardCallback,
)
from madgan.engine.checkpoint import (
    append_trial_row,
    load_completed_trial_ids,
    register_checkpoint,
)
from madgan.engine.trainer import Trainer, resolve_device
from madgan.experiments.runner import (
    _resolve_config_path,
    _resolve_results_root,
    build_model_from_cfg,
    build_optimizer_for_model,
    metric_mode,
    resolve_config_and_guard,
    resolve_image_datamodule,
    resolve_selection_and_monitor,
    run as run_single_or_suite,
)
from madgan.metrics.classification import summarize_repeats
from madgan.models.base import MadGanModule
from madgan.models.probes import StandardizedProbe
from madgan.models.registry import build_model
import yaml

_TOP_LEVEL_SECTIONS = {
    "model",
    "optimizer",
    "scheduler",
    "loss",
    "train",
    "protocol",
    "splits",
    "dataset",
    "augmentation",
    "seed",
    "run_id",
    "task",
}
_OPTIMIZER_SHORTHAND_KEYS = {"lr", "weight_decay", "momentum", "betas", "eps", "amsgrad"}
_MODEL_SHORTHAND_KEYS = {
    "dropout",
    "hidden_dim",
    "stem_mode",
    "head_type",
    "latent_dim",
    "latent_activation",
    "freeze_encoder",
    "encoder_channels",
    "decoder_channels",
    "beta",
}
_TRAIN_SHORTHAND_KEYS = {
    "batch_size",
    "backbone_lr_scale",
    "max_steps",
    "epochs",
    "noise_std",
    "eval_every_steps",
    "eval_every_epochs",
    "early_stopping_patience_evals",
    "early_stopping_min_delta",
    "augment_train",
}


def apply_trial_overrides(
    base_cfg: dict[str, Any],
    trial_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Merge arbitrary dotted, nested, or legacy shorthand trial params into ``base_cfg``."""
    raw_override: dict[str, Any] = {}
    for key, val in trial_cfg.items():
        if key == "trial_id":
            continue
        if "." in str(key) or key in _TOP_LEVEL_SECTIONS or isinstance(val, dict):
            raw_override[key] = val
        elif key in _OPTIMIZER_SHORTHAND_KEYS:
            raw_override[f"optimizer.{key}"] = val
        elif key in _MODEL_SHORTHAND_KEYS:
            raw_override[f"model.{key}"] = val
        elif key in _TRAIN_SHORTHAND_KEYS:
            raw_override[f"train.{key}"] = val
        else:
            raw_override[f"train.{key}"] = val

    norm = normalize_overrides(raw_override)
    merged = deep_merge(base_cfg, norm)
    if "_applied_overrides" in base_cfg:
        merged["_applied_overrides"] = copy.deepcopy(base_cfg["_applied_overrides"])
    return merged


def encode_image_split(
    ae_model: torch.nn.Module,
    npz_data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode un-augmented images once using ``ae_model.extract_features(x)``."""
    ds = ImageNet10Dataset(npz_data["images"], npz_data["labels"], indices, transform=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            z = ae_model.extract_features(x_batch.to(device))
            feats.append(z.detach().cpu().numpy().astype(np.float32))
            labels.append(y_batch.numpy().astype(np.int64))

    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def extract_and_cache_latents(
    ae_checkpoint: str | Path,
    data: ImageNet10DataModule | dict[str, np.ndarray],
    output_npz_path: str | Path,
    *,
    batch_size: int = 256,
    num_workers: int = 0,
    device: str | torch.device = "auto",
) -> Path:
    """Freeze an AE/VAE checkpoint, encode un-augmented splits once, and cache atomically."""
    out_path = Path(output_npz_path)
    if out_path.exists():
        return out_path

    npz_data = data.npz_data if isinstance(data, ImageNet10DataModule) else data
    dev = resolve_device(device)

    ae = MadGanModule.load_checkpoint(ae_checkpoint, map_location="cpu").to(dev)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False

    z_tr, y_tr = encode_image_split(
        ae, npz_data, npz_data["train_idx"], dev, batch_size=batch_size, num_workers=num_workers
    )
    z_tr10, y_tr10 = encode_image_split(
        ae, npz_data, npz_data["train_10pct_idx"], dev, batch_size=batch_size, num_workers=num_workers
    )
    z_va, y_va = encode_image_split(
        ae, npz_data, npz_data["val_idx"], dev, batch_size=batch_size, num_workers=num_workers
    )
    z_te, y_te = encode_image_split(
        ae, npz_data, npz_data["test_idx"], dev, batch_size=batch_size, num_workers=num_workers
    )
    latent_dim = int(z_tr.shape[1])

    def _save(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            np.savez_compressed(
                f,
                latent_dim=np.array([latent_dim], dtype=np.int64),
                z_train=z_tr,
                y_train=y_tr,
                z_train_10pct=z_tr10,
                y_train_10pct=y_tr10,
                z_val=z_va,
                y_val=y_va,
                z_test=z_te,
                y_test=y_te,
            )

    atomic_write_file(out_path, _save)
    return out_path


def _run_one_suite_job(
    *,
    base_cfg: dict[str, Any],
    trial_cfg: dict[str, Any],
    base_dm: Any,
    suite_id: str,
    run_id: str,
    run_dir: Path,
    res_root: Path,
    label_mode: str,
    seed: int,
    study_role: str,
    is_ceiling: bool,
    selection_metric: str,
    selection_mode: str,
    monitor_metric: str,
    monitor_mode: str,
    latents_npz_path: Path | None,
    ae_checkpoint: str | Path | None,
    member: str | None,
    device: torch.device,
    register_ckpt: bool,
    verbose: bool,
    enable_tensorboard: bool,
) -> dict[str, Any]:
    job_cfg = apply_trial_overrides(base_cfg, trial_cfg)
    job_cfg["seed"] = int(seed)
    if ae_checkpoint is not None and job_cfg["model"].get("type") == "encoder_classifier":
        job_cfg["model"]["pretrained_ae_checkpoint"] = str(ae_checkpoint)

    set_seed(seed)
    task = str(job_cfg["task"]).lower()
    train_cfg = job_cfg.get("train", {}) or {}
    protocol_cfg = job_cfg.get("protocol", {}) or {}
    ckpt_extra: dict[str, Any] = {
        "run_id": run_id,
        "task": task,
        "model_type": str(job_cfg["model"]["type"]),
        "split_regime": label_mode,
        "trial_cfg": dict(trial_cfg),
    }

    if task == "probe":
        if latents_npz_path is None:
            raise ValueError("latents_npz_path is required for probe training.")
        raw_dm = LatentDataModule(
            latents_npz_path,
            batch_size=int(train_cfg.get("batch_size", 256)),
            label_fraction=0.1 if label_mode == "10pct" else 1.0,
            seed=seed,
            standardize=True,
        ).setup()
        job_cfg["model"]["latent_dim"] = int(raw_dm.latent_dim)
        base_probe = build_model(job_cfg["model"])
        model: MadGanModule = StandardizedProbe.from_scaler(base_probe, raw_dm.scaler)  # type: ignore[arg-type]
        # StandardizedProbe normalizes internally using its buffers; pass raw latents.
        job_dm: Any = LatentDataModule(
            raw_dm._raw,  # type: ignore[arg-type]
            batch_size=int(train_cfg.get("batch_size", 256)),
            label_fraction=0.1 if label_mode == "10pct" else 1.0,
            seed=seed,
            standardize=False,
        )
        ckpt_extra["latents_npz"] = str(latents_npz_path)
        if ae_checkpoint is not None:
            ckpt_extra["ae_checkpoint"] = str(ae_checkpoint)
        assert raw_dm.scaler.mean_ is not None and raw_dm.scaler.std_ is not None
        ckpt_extra["latent_norm_mean"] = [float(v) for v in raw_dm.scaler.mean_]
        ckpt_extra["latent_norm_std"] = [float(v) for v in raw_dm.scaler.std_]
    else:
        model = build_model_from_cfg(job_cfg, ae_checkpoint=ae_checkpoint)
        job_dm = resolve_image_datamodule(
            job_cfg,
            data=base_dm,
            label_fraction=0.1 if label_mode == "10pct" else 1.0,
            augment_train=bool(train_cfg.get("augment_train", True)),
            seed=seed,
        )
        if ae_checkpoint is not None:
            ckpt_extra["ae_checkpoint"] = str(ae_checkpoint)

    max_steps = int(
        train_cfg.get("max_steps") or protocol_cfg.get("max_classifier_steps", 4000)
    )
    eval_every_steps = int(
        train_cfg.get("eval_every_steps") or protocol_cfg.get("eval_every_steps", 100)
    )
    patience = int(
        train_cfg.get(
            "early_stopping_patience_evals",
            protocol_cfg.get("early_stopping_patience_evals", 7),
        )
    )
    min_delta = float(
        train_cfg.get(
            "early_stopping_min_delta",
            protocol_cfg.get("early_stopping_min_delta", 1e-4),
        )
    )

    optimizer = build_optimizer_for_model(model, job_cfg)
    model_type = str(job_cfg["model"]["type"])

    callbacks: list[Callback] = [
        CheckpointCallback(
            run_dir,
            monitor=monitor_metric,
            mode=monitor_mode,
            checkpoints_csv=res_root / "checkpoints.csv",
            results_root=res_root,
            split_regime=label_mode,
            checkpoint_id=f"{suite_id}_{label_mode}_seed{seed}" if register_ckpt else None,
            run_id=run_id,
            model_type=model_type,
            seed=seed,
            register_on_done=register_ckpt,
            extra=ckpt_extra,
        ),
        EarlyStoppingCallback(
            monitor=monitor_metric,
            mode=monitor_mode,
            patience_evals=patience,
            min_delta=min_delta,
        ),
        RunRecordCallback(
            res_root / "runs",
            run_id=run_id,
            task=task,
            config=job_cfg,
            member=member,
            model_type=model_type,
            suite_id=suite_id,
            split_regime=label_mode,
            study_role=study_role,
            is_ceiling=is_ceiling,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
        ),
        ProgressCallback(verbose=verbose, run_id=run_id),
    ]
    if enable_tensorboard:
        callbacks.append(TensorBoardCallback(res_root / "tensorboard" / run_id))

    trainer = Trainer(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        optimizer=optimizer,
        scheduler=job_cfg.get("scheduler"),
        loss=job_cfg.get("loss", {"type": "cross_entropy"}),
        callbacks=callbacks,
        run_dir=run_dir,
        device=device,
        seed=seed,
    )
    result = trainer.fit(model, job_dm)
    summary = dict(result.summary or {})
    if not summary:
        summary = {
            "run_id": run_id,
            "num_params": int(model.num_parameters()),
            "total_train_time_sec": 0.0,
            "val_metrics": dict(result.metrics),
        }
    summary.setdefault("val_metrics", dict(result.metrics))
    for k, v in (summary.get("val_metrics") or {}).items():
        if k not in summary and k != "confusion_matrix":
            summary[k] = v
    summary["trial_cfg"] = dict(trial_cfg)
    summary["best_checkpoint_path"] = summary.get("best_checkpoint_path") or result.checkpoint_path
    summary["best_checkpoint_sha256"] = (
        summary.get("best_checkpoint_sha256") or result.checkpoint_sha256
    )
    return summary


def run_classifier_suite(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    ae_checkpoint: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
    enforce_trial_cap: bool = True,
    verbose: bool = True,
    enable_tensorboard: bool = False,
) -> dict[str, Any]:
    """Run 100%-label hyperparameter trials (VAL-only), select winner, and run 10% repeats."""
    cfg, _ = resolve_config_and_guard(
        cfg_or_path,
        overrides=overrides,
        validate=enforce_trial_cap,
    )
    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    dev = resolve_device(device)
    suite_id = str(cfg["run_id"])
    suite_dir = res_root / "artifacts" / suite_id
    trials_csv = suite_dir / f"{suite_id}_trials.csv"
    done_trials = load_completed_trial_ids(trials_csv)

    trials = list(cfg.get("trials") or [])
    if not trials:
        raise ValueError(f"Suite '{suite_id}' must define a non-empty 'trials' list.")
    max_trials = int(cfg["protocol"]["max_trials_per_model"])
    if enforce_trial_cap and len(trials) > max_trials:
        raise ValueError(
            f"{suite_id} has {len(trials)} trials, exceeding max_trials_per_model={max_trials}."
        )

    base_dm = resolve_image_datamodule(cfg, data=data, data_root=data_root)
    if isinstance(base_dm, ImageNet10DataModule):
        base_dm.setup()

    effective_ae_ckpt = ae_checkpoint or cfg["model"].get("pretrained_ae_checkpoint")
    latents_npz_path: Path | None = None
    if str(cfg["task"]).lower() == "probe":
        if not effective_ae_ckpt:
            raise ValueError(
                f"Probe suite '{suite_id}' requires ae_checkpoint or model.pretrained_ae_checkpoint."
            )
        ckpt_path = Path(str(effective_ae_ckpt)).expanduser().resolve()
        ckpt_tag = ckpt_path.parent.name or "ae"
        ckpt_hash = sha256_file(ckpt_path)[:8]
        latents_npz_path = res_root / "cache" / f"{ckpt_tag}_{ckpt_hash}_latents.npz"
        extract_and_cache_latents(
            ckpt_path,
            base_dm,
            latents_npz_path,
            num_workers=int(cfg.get("train", {}).get("num_workers", 0)),
            device=dev,
        )

    selection_metric, selection_mode, monitor_metric, monitor_mode = resolve_selection_and_monitor(cfg)
    is_ceiling = bool((cfg.get("train") or {}).get("is_ceiling_test_only", False))
    base_seed = int(cfg.get("seed", cfg["splits"]["base_train_seed"]))

    trial_summaries: list[dict[str, Any]] = []
    for trial_cfg in trials:
        tid = str(trial_cfg["trial_id"])
        trial_run_id = f"{suite_id}_{tid}"
        summary = _run_one_suite_job(
            base_cfg=cfg,
            trial_cfg=trial_cfg,
            base_dm=base_dm,
            suite_id=suite_id,
            run_id=trial_run_id,
            run_dir=suite_dir / "trials_100pct" / tid,
            res_root=res_root,
            label_mode="100pct",
            seed=base_seed,
            study_role="trial",
            is_ceiling=is_ceiling,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
            monitor_metric=monitor_metric,
            monitor_mode=monitor_mode,
            latents_npz_path=latents_npz_path,
            ae_checkpoint=effective_ae_ckpt,
            member=member,
            device=dev,
            register_ckpt=False,
            verbose=verbose,
            enable_tensorboard=enable_tensorboard,
        )
        trial_summaries.append(summary)

        if tid not in done_trials:
            flat_row: dict[str, Any] = {"trial_id": tid}
            for tk, tv in trial_cfg.items():
                if tk != "trial_id" and not isinstance(tv, (dict, list)):
                    flat_row[tk] = tv
            flat_row.update(
                {
                    "val_loss": round(float(summary.get("val_loss", 0.0)), 6),
                    "val_top1_acc": round(float(summary.get("val_top1_acc", 0.0)), 6),
                    "val_macro_f1": round(float(summary.get("val_macro_f1", 0.0)), 6),
                    "train_time_sec": summary.get("total_train_time_sec", 0.0),
                    "num_params": summary.get("num_params", 0),
                }
            )
            append_trial_row(trials_csv, flat_row)
            done_trials.add(tid)

    # Strictly select best trial on VAL metric (never TEST).
    sign = 1.0 if selection_mode == "max" else -1.0
    best_100 = max(
        trial_summaries,
        key=lambda r: (
            sign * float(r.get(selection_metric, (r.get("val_metrics") or {}).get(selection_metric, 0.0))),
            -float(r.get("val_loss", (r.get("val_metrics") or {}).get("val_loss", 0.0))),
        ),
    )
    winning_cfg = best_100["trial_cfg"]

    # Tag winning 100% run JSON with study_role='best_100pct'.
    win_run_json = res_root / "runs" / f"{best_100['run_id']}.json"
    if win_run_json.exists():
        win_rec = json.loads(win_run_json.read_text(encoding="utf-8"))
        win_rec["study_role"] = "best_100pct"
        atomic_write_file(
            win_run_json,
            lambda tmp: tmp.write_text(json.dumps(win_rec, indent=2), encoding="utf-8"),
        )

    win_ckpt = best_100.get("best_checkpoint_path")
    if win_ckpt and Path(win_ckpt).exists():
        rel_win = str(Path(win_ckpt).resolve().relative_to(res_root))
        best_val = float(
            best_100.get(
                selection_metric,
                (best_100.get("val_metrics") or {}).get(selection_metric, 0.0),
            )
        )
        register_checkpoint(
            res_root / "checkpoints.csv",
            {
                "checkpoint_id": f"{suite_id}_100pct_seed{base_seed}",
                "run_id": best_100["run_id"],
                "model_type": cfg["model"]["type"],
                "split_regime": "100pct",
                "seed": base_seed,
                "drive_rel_path": rel_win,
                "sha256": best_100.get("best_checkpoint_sha256") or sha256_file(win_ckpt),
                "val_metric_name": selection_metric,
                "val_metric_value": round(best_val, 6),
            },
        )

    runs_10pct: list[dict[str, Any]] = []
    summary_10pct: dict[str, Any] | None = None
    if bool((cfg.get("train") or {}).get("run_10pct_repeats", False)):
        seeds_10pct = [int(s) for s in cfg["splits"]["ten_percent_seeds"]]
        for seed in seeds_10pct:
            rep_run_id = f"{suite_id}_10pct_seed{seed}"
            rep_summary = _run_one_suite_job(
                base_cfg=cfg,
                trial_cfg=winning_cfg,
                base_dm=base_dm,
                suite_id=suite_id,
                run_id=rep_run_id,
                run_dir=suite_dir / "repeats_10pct" / f"seed_{seed}",
                res_root=res_root,
                label_mode="10pct",
                seed=seed,
                study_role="repeat_10pct",
                is_ceiling=is_ceiling,
                selection_metric=selection_metric,
                selection_mode=selection_mode,
                monitor_metric=monitor_metric,
                monitor_mode=monitor_mode,
                latents_npz_path=latents_npz_path,
                ae_checkpoint=effective_ae_ckpt,
                member=member,
                device=dev,
                register_ckpt=True,
                verbose=verbose,
                enable_tensorboard=enable_tensorboard,
            )
            runs_10pct.append(rep_summary)

        summary_10pct = {
            "val_top1_acc": summarize_repeats([r["val_top1_acc"] for r in runs_10pct]),
            "val_macro_f1": summarize_repeats([r["val_macro_f1"] for r in runs_10pct]),
            "train_time_sec": summarize_repeats(
                [r["total_train_time_sec"] for r in runs_10pct]
            ),
            "num_params": int(best_100["num_params"]),
        }

    report = {
        "run_id": suite_id,
        "task": cfg["task"],
        "model_type": cfg["model"]["type"],
        "selection_metric": selection_metric,
        "num_trials": len(trial_summaries),
        "best_100pct": best_100,
        "all_trials_100pct": trial_summaries,
        "runs_10pct": runs_10pct,
        "summary_10pct": summary_10pct,
    }
    atomic_write_file(
        suite_dir / f"{suite_id}_summary.json",
        lambda tmp: tmp.write_text(json.dumps(report, indent=2), encoding="utf-8"),
    )
    return report


def _load_sweep_spec(sweep_or_path: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(sweep_or_path, dict):
        return copy.deepcopy(sweep_or_path)
    s_path = _resolve_config_path(sweep_or_path)
    if not s_path.exists():
        raise FileNotFoundError(f"Sweep YAML not found: {s_path}")
    data = yaml.safe_load(s_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Sweep YAML must parse to a mapping: {s_path}")
    return data


def _filter_sweep_runs(runs: list[Any], only: str | Iterable[str] | None) -> list[Any]:
    if only is None:
        return list(runs)
    filters = [only] if isinstance(only, str) else list(only)
    if not filters:
        return list(runs)

    matched: list[Any] = []
    matched_filters: set[str] = set()
    for entry in runs:
        if isinstance(entry, dict):
            eid = str(entry.get("run_id", ""))
            for flt in filters:
                if flt == eid:
                    matched.append(entry)
                    matched_filters.add(flt)
                    break
            continue

        cfg_rel = str(entry)
        p = Path(cfg_rel)
        cfg_file = _resolve_config_path(cfg_rel)
        yaml_rid = ""
        if cfg_file.is_file():
            cfg_data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            yaml_rid = str(cfg_data.get("run_id", ""))
        for flt in filters:
            norm_flt = Path(flt).as_posix()
            if flt in (cfg_rel, p.name, p.stem, yaml_rid) or p.as_posix() == norm_flt:
                matched.append(entry)
                matched_filters.add(flt)
                break

    unmatched = [flt for flt in filters if flt not in matched_filters]
    if unmatched:
        raise ValueError(
            f"only={unmatched!r} did not match any run in sweep ({runs})."
        )
    return matched


def summarize_sweep(
    sweep_or_path: str | Path | dict[str, Any],
    *,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
    partial: bool = False,
    probe_scores: dict[str, float] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize completed runs in a sweep (allowing subsets when ``partial=True``)."""
    sweep = _load_sweep_spec(sweep_or_path)
    sweep_id = str(sweep["sweep_id"])
    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    all_runs = list(sweep.get("runs") or [])

    completed_runs: list[dict[str, Any]] = []
    missing_runs: list[str] = []

    for entry in all_runs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg, _ = resolve_config_and_guard(entry, overrides=overrides, validate=False)
        rid = str(cfg["run_id"])
        art_dir = res_root / "artifacts" / rid
        done_json = art_dir / "done.json"
        suite_json = art_dir / f"{rid}_summary.json"
        if done_json.exists():
            completed_runs.append(json.loads(done_json.read_text(encoding="utf-8")))
        elif suite_json.exists():
            completed_runs.append(json.loads(suite_json.read_text(encoding="utf-8")))
        else:
            missing_runs.append(rid)

    if missing_runs and not partial:
        raise FileNotFoundError(
            f"Sweep '{sweep_id}' is incomplete (missing runs: {missing_runs}). "
            "Pass partial=True to summarize available runs."
        )

    sel_cfg = sweep.get("selection") or {}
    sel_metric = str(sel_cfg.get("metric", "val_mse"))
    if sel_metric.startswith("test_"):
        raise ValueError(f"Sweep selection metric must not use TEST split: {sel_metric!r}")

    winner: dict[str, Any] | None = None
    if completed_runs:
        if sel_metric == "manual_run_id":
            manual_id = sel_cfg.get("manual_run_id")
            if not manual_id:
                raise ValueError("selection.metric='manual_run_id' requires selection.manual_run_id.")
            matches = [r for r in completed_runs if r.get("run_id") == manual_id]
            if not matches:
                raise ValueError(
                    f"manual_run_id={manual_id!r} not found among completed runs."
                )
            winner = matches[0]
        elif sel_metric == "val_probe_macro_f1":
            if not probe_scores:
                raise ValueError(
                    "selection.metric='val_probe_macro_f1' requires probe_scores={run_id: macro_f1}."
                )
            winner = max(
                completed_runs,
                key=lambda r: float(probe_scores.get(r["run_id"], float("-inf"))),
            )
        else:
            mode = metric_mode(sel_metric)

            def _score(rec: dict[str, Any]) -> float:
                if sel_metric in rec:
                    return float(rec[sel_metric])
                val_m = rec.get("val_metrics") or {}
                if sel_metric in val_m:
                    return float(val_m[sel_metric])
                if sel_metric == "val_mse" and "best_val_mse" in rec:
                    return float(rec["best_val_mse"])
                return float("-inf") if mode == "max" else float("inf")

            winner = (
                max(completed_runs, key=_score)
                if mode == "max"
                else min(completed_runs, key=_score)
            )

    summary = {
        "sweep_id": sweep_id,
        "selection_metric": sel_metric,
        "num_runs": len(completed_runs),
        "total_runs": len(all_runs),
        "is_partial": bool(missing_runs),
        "missing_runs": missing_runs,
        "runs": completed_runs,
        "winner": winner,
    }
    summary_path = res_root / "artifacts" / sweep_id / f"{sweep_id}_summary.json"
    atomic_write_file(
        summary_path,
        lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
    )
    return summary


def _load_history_rows(history_csv: Path) -> list[dict[str, Any]]:
    if not history_csv.exists():
        return []
    rows: list[dict[str, Any]] = []
    with history_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                if v in ("", None):
                    continue
                try:
                    fv = float(v)
                    parsed[k] = int(fv) if k in ("epoch", "global_step", "active_units", "latent_dim") else fv
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


def run_study(
    sweep_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    partial: bool = False,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    ae_checkpoint: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    live_plot: bool = True,
    enable_tensorboard: bool = True,
    verbose: bool = True,
    data: Any = None,
    enforce_trial_cap: bool = True,
    recon_every: int = 5,
    probe_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute all (or ``only=``-filtered) runs of a sweep in-process sharing RAM cache."""
    sweep = _load_sweep_spec(sweep_or_path)
    sweep_id = str(sweep["sweep_id"])
    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    dev = resolve_device(device)

    selected_runs = _filter_sweep_runs(list(sweep.get("runs") or []), only)
    if not selected_runs:
        raise ValueError(f"No runs selected for sweep '{sweep_id}'.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        first_cfg, _ = resolve_config_and_guard(
            selected_runs[0], overrides=overrides, validate=enforce_trial_cap
        )
    shared_dm = resolve_image_datamodule(first_cfg, data=data, data_root=data_root)
    if isinstance(shared_dm, ImageNet10DataModule):
        shared_dm.setup()

    live_cb = LiveNotebookCallback() if live_plot else None

    for run_entry in selected_runs:
        result = run_single_or_suite(
            run_entry,
            overrides=overrides,
            data_root=data_root,
            results_root=res_root,
            member=member,
            device=dev,
            live_plot=False,
            live_callback=live_cb,
            enable_tensorboard=enable_tensorboard,
            verbose=verbose,
            data=shared_dm,
            ae_checkpoint=ae_checkpoint,
            suite_id=sweep_id,
            enforce_trial_cap=enforce_trial_cap,
            recon_every=recon_every,
        )
        if live_cb is not None and result.run_id not in live_cb.completed_histories:
            hist_rows = _load_history_rows(
                res_root / "artifacts" / result.run_id / "history.csv"
            )
            if hist_rows:
                live_cb.register_completed_run(
                    result.run_id,
                    hist_rows,
                    latent_dim=(result.summary or {}).get("latent_dim"),
                )

        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    effective_partial = bool(partial or (only is not None))
    return summarize_sweep(
        sweep,
        results_root=res_root,
        data_root=data_root,
        partial=effective_partial,
        probe_scores=probe_scores,
        overrides=overrides,
    )


__all__ = [
    "apply_trial_overrides",
    "encode_image_split",
    "extract_and_cache_latents",
    "run_classifier_suite",
    "run_study",
    "summarize_sweep",
]
