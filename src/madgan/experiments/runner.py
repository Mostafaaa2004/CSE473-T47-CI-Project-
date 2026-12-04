"""Level-1 experiment runner, run status inspector, and manual run finalizer."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any

import torch

from madgan.core.config import (
    PROJECT_ROOT,
    apply_overrides,
    deep_merge,
    get_paths,
    load_base_config,
    load_config,
    resolve_run_id_with_overrides,
)
from madgan.core.io import atomic_write_file
from madgan.core.display import DisplayTable
from madgan.core.seed import set_seed
from madgan.core.types import LatentOutput, RunResult
from madgan.data.datamodule import ImageNet10DataModule
from madgan.data.dataset import ensure_local_npz
from madgan.engine.callbacks import (
    Callback,
    CheckpointCallback,
    EarlyStoppingCallback,
    KLWarmupCallback,
    LiveNotebookCallback,
    ProgressCallback,
    ReconGridArtifactCallback,
    RunRecordCallback,
    TensorBoardCallback,
)
from madgan.engine.callbacks.viz import (
    _collect_val_class_batch,
    _is_notebook_environment,
    save_loss_curves_png,
    stitch_recon_grid,
)
from madgan.engine.checkpoint import (
    Checkpointer,
    get_run_paths,
    load_checkpoint,
    mark_run_done,
    save_checkpoint,
    write_history_csv,
)
from madgan.engine.tracker import RunTracker
from madgan.engine.trainer import Trainer, resolve_device
from madgan.metrics.base import METRIC_SPECS
from madgan.models.base import MadGanModule
from madgan.models.registry import build_model
from madgan.optim.factories import build_optimizer


def _resolve_results_root(
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> Path:
    if results_root is not None:
        return Path(results_root).expanduser().resolve()
    return get_paths(data_root)["results_dir"]


def _resolve_config_path(cfg_path: str | Path) -> Path:
    p = Path(cfg_path).expanduser()
    if not p.exists() and not p.is_absolute():
        candidate = PROJECT_ROOT / p
        if candidate.exists():
            p = candidate
    return p.resolve()


def resolve_config_and_guard(
    cfg_or_path: str | Path | dict[str, Any],
    overrides: dict[str, Any] | None = None,
    *,
    validate: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Load config (or deep-copy dict), apply overrides, and enforce canonical run_id guard."""
    if isinstance(cfg_or_path, (str, Path)):
        cfg = load_config(
            _resolve_config_path(cfg_or_path),
            overrides=overrides,
            validate=validate,
        )
    elif isinstance(cfg_or_path, dict):
        raw = copy.deepcopy(cfg_or_path)
        if "protocol" not in raw or "splits" not in raw or "dataset" not in raw:
            base = load_base_config()
            applied = raw.get("_applied_overrides")
            raw = deep_merge(base, raw)
            if applied is not None:
                raw["_applied_overrides"] = copy.deepcopy(applied)
        cfg = apply_overrides(raw, overrides) if overrides else raw
    else:
        raise TypeError(
            f"Expected config path or dict, got {type(cfg_or_path).__name__}"
        )

    resolved_run_id, was_guarded = resolve_run_id_with_overrides(cfg)
    cfg["run_id"] = resolved_run_id
    return cfg, was_guarded


def metric_mode(metric_name: str) -> str:
    """Return ``'min'`` or ``'max'`` for a metric name via ``METRIC_SPECS``."""
    spec = METRIC_SPECS.get(metric_name)
    if spec is not None:
        return "max" if spec.higher_is_better else "min"
    lower = str(metric_name).lower()
    if any(tok in lower for tok in ("loss", "mse", "kl", "neg_elbo", "fid", "kid", "error")):
        return "min"
    return "max"


def resolve_selection_and_monitor(cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    """Resolve ``(selection_metric, selection_mode, monitor_metric, monitor_mode)``."""
    task = str(cfg.get("task", "")).lower()
    train_cfg = cfg.get("train", {}) or {}

    if train_cfg.get("selection_metric"):
        selection_metric = str(train_cfg["selection_metric"])
    elif task == "ae":
        selection_metric = "val_mse"
    elif task == "vae":
        selection_metric = "val_neg_elbo_beta1"
    elif task in ("classifier", "probe"):
        selection_metric = "val_macro_f1"
    else:
        selection_metric = "val_loss"
    selection_mode = metric_mode(selection_metric)

    if train_cfg.get("monitor"):
        monitor_metric = str(train_cfg["monitor"])
    elif task == "ae":
        monitor_metric = "val_mse"
    elif task == "vae":
        monitor_metric = "val_neg_elbo_beta1"
    else:
        monitor_metric = "val_loss"
    monitor_mode = metric_mode(monitor_metric)
    return selection_metric, selection_mode, monitor_metric, monitor_mode


def build_model_from_cfg(
    cfg: dict[str, Any],
    *,
    ae_checkpoint: str | Path | None = None,
) -> MadGanModule:
    """Build a model from experiment config, propagating YAML ``train.noise_std`` cleanly."""
    model_cfg = copy.deepcopy(cfg["model"])
    train_cfg = cfg.get("train", {}) or {}
    applied = cfg.get("_applied_overrides", {}) or {}
    applied_model = applied.get("model", {}) if isinstance(applied.get("model"), dict) else {}
    applied_train = applied.get("train", {}) if isinstance(applied.get("train"), dict) else {}

    if "noise_std" in train_cfg and (
        "noise_std" in applied_train
        or ("noise_std" not in model_cfg and "noise_std" not in applied_model)
    ):
        model_cfg["noise_std"] = float(train_cfg["noise_std"])

    if model_cfg.get("type") == "conv_vae":
        loss_cfg = cfg.get("loss", {}) or {}
        if "beta" in loss_cfg and "beta" not in model_cfg:
            model_cfg["beta"] = float(loss_cfg["beta"])
        if "recon_type" in loss_cfg and "recon_type" not in model_cfg:
            model_cfg["recon_type"] = str(loss_cfg["recon_type"])
        if "kl_warmup_epochs" in train_cfg and "kl_warmup_epochs" not in model_cfg:
            model_cfg["kl_warmup_epochs"] = int(train_cfg["kl_warmup_epochs"])

    if ae_checkpoint is not None and model_cfg.get("type") == "encoder_classifier":
        model_cfg["pretrained_ae_checkpoint"] = str(ae_checkpoint)

    return build_model(model_cfg)  # type: ignore[return-value]


def resolve_image_datamodule(
    cfg: dict[str, Any],
    *,
    data: Any = None,
    data_root: str | Path | None = None,
    label_fraction: float = 1.0,
    augment_train: bool = False,
    batch_size: int | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
) -> Any:
    """Resolve an ``ImageNet10DataModule`` sharing RAM/``_SESSION_NPZ_CACHE`` across runs."""
    train_cfg = cfg.get("train", {}) or {}
    splits_cfg = cfg.get("splits", {}) or {}
    resolved_bs = int(batch_size if batch_size is not None else train_cfg.get("batch_size", 128))
    resolved_seed = int(
        seed if seed is not None else cfg.get("seed", splits_cfg.get("base_train_seed", 47))
    )
    resolved_nw = int(num_workers if num_workers is not None else train_cfg.get("num_workers", 2))
    aug_cfg = cfg.get("augmentation")

    if isinstance(data, ImageNet10DataModule):
        if (
            data.batch_size == resolved_bs
            and data.label_fraction == float(label_fraction)
            and data.augment_train == bool(augment_train)
            and data.seed == resolved_seed
            and data.num_workers == resolved_nw
            and data.augmentation_cfg == aug_cfg
        ):
            return data
        source: Any = data._npz_data if data._npz_data is not None else data.archive_path
        return ImageNet10DataModule(
            source,
            batch_size=resolved_bs,
            label_fraction=float(label_fraction),
            augment_train=bool(augment_train),
            seed=resolved_seed,
            num_workers=resolved_nw,
            local_cache_path=data.local_cache_path,
            cache=data.cache,
            augmentation_cfg=aug_cfg,
        )

    if isinstance(data, dict):
        if "images" in data and "labels" in data:
            return ImageNet10DataModule(
                data,
                batch_size=resolved_bs,
                label_fraction=float(label_fraction),
                augment_train=bool(augment_train),
                seed=resolved_seed,
                num_workers=resolved_nw,
                cache=False,
                augmentation_cfg=aug_cfg,
            )
        return data

    if data is not None:
        return data

    paths = get_paths(data_root)
    local_npz = ensure_local_npz(paths["npz_path"])
    return ImageNet10DataModule(
        local_npz,
        batch_size=resolved_bs,
        label_fraction=float(label_fraction),
        augment_train=bool(augment_train),
        seed=resolved_seed,
        num_workers=resolved_nw,
        cache=True,
        augmentation_cfg=aug_cfg,
    )


def build_optimizer_for_model(model: MadGanModule, cfg: dict[str, Any]) -> Any:
    """Construct optimizer from config, honoring ``model.parameter_groups`` when defined."""
    if "optimizer" not in cfg:
        return None
    opt_cfg = dict(cfg["optimizer"])
    train_cfg = cfg.get("train", {}) or {}
    base_lr = float(opt_cfg.get("lr", 1e-3))
    lr_scale = float(train_cfg.get("backbone_lr_scale", 1.0))
    if hasattr(model, "parameter_groups"):
        params = model.parameter_groups(base_lr, lr_scale)
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    return build_optimizer(params, opt_cfg)


def _resolve_budget(cfg: dict[str, Any]) -> tuple[int | None, int | None, int | None, int | None]:
    task = str(cfg.get("task", "")).lower()
    train_cfg = cfg.get("train", {}) or {}
    protocol_cfg = cfg.get("protocol", {}) or {}

    is_epoch_task = task in ("ae", "vae", "vaegan") or (
        "epochs" in train_cfg and "max_steps" not in train_cfg
    )
    if is_epoch_task:
        max_epochs = int(train_cfg.get("epochs", 40))
        max_steps = int(train_cfg["max_steps"]) if train_cfg.get("max_steps") is not None else None
        eval_every_epochs = int(train_cfg.get("eval_every_epochs", 1))
        eval_every_steps = (
            int(train_cfg["eval_every_steps"])
            if train_cfg.get("eval_every_steps") is not None
            else None
        )
        return max_epochs, max_steps, eval_every_epochs, eval_every_steps

    max_steps = int(
        train_cfg.get("max_steps") or protocol_cfg.get("max_classifier_steps", 4000)
    )
    eval_every_steps = int(
        train_cfg.get("eval_every_steps") or protocol_cfg.get("eval_every_steps", 100)
    )
    max_epochs = int(train_cfg["epochs"]) if train_cfg.get("epochs") is not None else None
    return max_epochs, max_steps, None, eval_every_steps


def run(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    live_plot: bool = True,
    enable_tensorboard: bool = True,
    verbose: bool = True,
    data: Any = None,
    live_callback: LiveNotebookCallback | None = None,
    ae_checkpoint: str | Path | None = None,
    stop_after_epoch: int | None = None,
    stop_after_steps: int | None = None,
    extra_callbacks: list[Callback] | None = None,
    suite_id: str | None = None,
    split_regime: str = "100pct",
    study_role: str | None = None,
    is_ceiling: bool | None = None,
    enforce_trial_cap: bool = True,
    recon_every: int = 5,
) -> RunResult:
    """Level-1 entry point: run or resume a single experiment config or trial suite."""
    cfg, _ = resolve_config_and_guard(
        cfg_or_path,
        overrides=overrides,
        validate=enforce_trial_cap,
    )
    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)

    if cfg.get("trials"):
        from madgan.experiments.study import run_classifier_suite

        suite_report = run_classifier_suite(
            cfg,
            data_root=data_root,
            results_root=res_root,
            ae_checkpoint=ae_checkpoint,
            member=member,
            device=device,
            data=data,
            enforce_trial_cap=enforce_trial_cap,
            verbose=verbose,
            enable_tensorboard=enable_tensorboard,
        )
        best = suite_report["best_100pct"]
        best_val = dict(best.get("val_metrics") or {})
        if not best_val:
            for k in ("val_loss", "val_top1_acc", "val_macro_f1"):
                if k in best:
                    best_val[k] = best[k]
        return RunResult(
            run_id=str(suite_report["run_id"]),
            status="completed",
            metrics=best_val,
            history=[],
            checkpoint_path=best.get("best_checkpoint_path"),
            checkpoint_sha256=best.get("best_checkpoint_sha256"),
            artifacts_dir=str(res_root / "artifacts" / str(suite_report["run_id"])),
            summary=suite_report,
        )

    run_id = str(cfg["run_id"])
    task = str(cfg["task"]).lower()
    train_cfg = cfg.get("train", {}) or {}
    protocol_cfg = cfg.get("protocol", {}) or {}
    seed = int(cfg.get("seed", cfg["splits"]["base_train_seed"]))
    set_seed(seed)

    dev = resolve_device(device)
    model = build_model_from_cfg(cfg, ae_checkpoint=ae_checkpoint)
    model_type = str(cfg["model"].get("type", type(model).__name__))

    data_obj = resolve_image_datamodule(
        cfg,
        data=data,
        data_root=data_root,
        label_fraction=0.1 if split_regime == "10pct" else 1.0,
        augment_train=bool(train_cfg.get("augment_train", False)),
        seed=seed,
    )

    max_epochs, max_steps, eval_every_epochs, eval_every_steps = _resolve_budget(cfg)
    selection_metric, selection_mode, monitor_metric, monitor_mode = resolve_selection_and_monitor(cfg)
    effective_ceiling = (
        bool(train_cfg.get("is_ceiling_test_only", False))
        if is_ceiling is None
        else bool(is_ceiling)
    )

    run_dir = res_root / "artifacts" / run_id
    checkpoints_csv = res_root / "checkpoints.csv"
    runs_dir = res_root / "runs"

    ckpt_extra: dict[str, Any] = {
        "run_id": run_id,
        "model_type": model_type,
        "task": task,
        "split_regime": split_regime,
    }
    if ae_checkpoint is not None:
        ckpt_extra["ae_checkpoint"] = str(ae_checkpoint)

    callbacks: list[Callback] = [
        CheckpointCallback(
            run_dir,
            monitor=monitor_metric,
            mode=monitor_mode,
            checkpoints_csv=checkpoints_csv,
            results_root=res_root,
            split_regime=split_regime,
            run_id=run_id,
            model_type=model_type,
            seed=seed,
            extra=ckpt_extra,
        ),
        RunRecordCallback(
            runs_dir,
            run_id=run_id,
            task=task,
            config=cfg,
            member=member,
            model_type=model_type,
            suite_id=suite_id,
            split_regime=split_regime,
            study_role=study_role,
            is_ceiling=effective_ceiling,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
        ),
        ProgressCallback(verbose=verbose, run_id=run_id),
    ]

    if task in ("ae", "vae", "vaegan") or hasattr(model, "decode"):
        callbacks.append(
            ReconGridArtifactCallback(
                recon_every=recon_every,
                run_id=run_id,
                output_dir=run_dir,
                figures_dir=res_root / "figures",
            )
        )
    if task == "vae":
        loss_cfg = cfg.get("loss") or {}
        target_beta = float(
            loss_cfg.get("beta", cfg["model"].get("beta", 1.0))
        )
        warmup_ep = int(
            train_cfg.get(
                "kl_warmup_epochs",
                cfg["model"].get("kl_warmup_epochs", 0),
            )
        )
        if warmup_ep > 0:
            callbacks.append(
                KLWarmupCallback(target_beta=target_beta, warmup_epochs=warmup_ep)
            )
    elif task in ("classifier", "probe"):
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
        callbacks.append(
            EarlyStoppingCallback(
                monitor=monitor_metric,
                mode=monitor_mode,
                patience_evals=patience,
                min_delta=min_delta,
            )
        )

    if live_callback is not None:
        live_callback.run_id = run_id
        callbacks.append(live_callback)
    elif live_plot:
        callbacks.append(LiveNotebookCallback(run_id=run_id))

    if enable_tensorboard:
        callbacks.append(
            TensorBoardCallback(
                res_root / "tensorboard" / run_id,
                recon_every=recon_every,
            )
        )

    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    optimizer = build_optimizer_for_model(model, cfg)
    trainer = Trainer(
        max_epochs=max_epochs,
        max_steps=max_steps,
        eval_every_epochs=eval_every_epochs,
        eval_every_steps=eval_every_steps,
        optimizer=optimizer,
        scheduler=cfg.get("scheduler"),
        loss=cfg.get("loss"),
        callbacks=callbacks,
        run_dir=run_dir,
        device=dev,
        stop_after_epoch=stop_after_epoch,
        stop_after_steps=stop_after_steps,
        seed=seed,
    )
    return trainer.fit(model, data_obj)


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _read_last_history_row(history_csv: Path) -> dict[str, Any]:
    if not history_csv.exists():
        return {}
    int_keys = ("epoch", "global_step", "step")
    metric_keys = (
        "val_neg_elbo_beta1",
        "val_mse",
        "val_clean_mse",
        "val_loss",
        "val_macro_f1",
        "val_top1_acc",
    )
    rows: list[dict[str, Any]] = []
    try:
        with history_csv.open("r", encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                parsed: dict[str, Any] = {}
                for k, v in raw.items():
                    if k is None or v in ("", None):
                        continue
                    try:
                        fv = float(v)
                        parsed[k] = int(fv) if k in int_keys else fv
                    except ValueError:
                        parsed[k] = v
                if parsed:
                    rows.append(parsed)
    except Exception:
        return {}

    if not rows:
        return {}

    last = dict(rows[-1])
    for mk in metric_keys:
        vals = [float(r[mk]) for r in rows if isinstance(r.get(mk), (int, float))]
        if vals:
            mode = metric_mode(mk)
            last["_best_metric_name"] = mk
            last["_best_metric_value"] = max(vals) if mode == "max" else min(vals)
            break
    return last


def _summarize_artifact_dir(run_dir: Path) -> dict[str, Any]:
    paths = get_run_paths(run_dir)
    info: dict[str, Any] = {
        "has_last_pt": paths["last_pt"].exists(),
        "has_best_pt": paths["best_pt"].exists(),
        "has_done_json": paths["done_json"].exists(),
        "run_dir": str(run_dir),
    }
    hist_last = _read_last_history_row(paths["history_csv"])
    if paths["done_json"].exists():
        done = json.loads(paths["done_json"].read_text(encoding="utf-8"))
        info.update(
            {
                "status": "completed",
                "model_type": done.get("model_type"),
                "split_regime": done.get("split_regime", "100pct"),
                "epoch": _first_not_none(done.get("epochs_completed"), hist_last.get("epoch")),
                "global_step": _first_not_none(
                    done.get("steps_completed"),
                    hist_last.get("global_step"),
                    hist_last.get("step"),
                ),
                "best_metric_name": _first_not_none(
                    done.get("best_metric_name"), hist_last.get("_best_metric_name")
                ),
                "best_metric_value": _first_not_none(
                    done.get("best_metric_value"), hist_last.get("_best_metric_value")
                ),
            }
        )
    elif paths["last_pt"].exists() or paths["best_pt"].exists() or paths["history_csv"].exists():
        info["status"] = "interrupted"
        info["epoch"] = hist_last.get("epoch")
        info["global_step"] = _first_not_none(hist_last.get("global_step"), hist_last.get("step"))
        info["best_metric_name"] = hist_last.get("_best_metric_name")
        info["best_metric_value"] = hist_last.get("_best_metric_value")

        ckpt_file = paths["last_pt"] if paths["last_pt"].exists() else (
            paths["best_pt"] if paths["best_pt"].exists() else None
        )
        if ckpt_file is not None:
            try:
                ckpt = load_checkpoint(ckpt_file, map_location="cpu")
                ts = ckpt.get("train_state", {}) or {}
                extra = ckpt.get("extra", {}) or {}
                info.update(
                    {
                        "task": extra.get("task"),
                        "model_type": extra.get("model_type") or ckpt.get("model_class"),
                        "split_regime": extra.get("split_regime", "100pct"),
                        "epoch": _first_not_none(
                            ts.get("epoch"), ckpt.get("epoch"), hist_last.get("epoch")
                        ),
                        "global_step": _first_not_none(
                            ts.get("global_step"),
                            ckpt.get("global_step"),
                            hist_last.get("global_step"),
                            hist_last.get("step"),
                        ),
                        "best_metric_name": _first_not_none(
                            ts.get("monitor_name"), hist_last.get("_best_metric_name")
                        ),
                        "best_metric_value": _first_not_none(
                            ts.get("best_metric"),
                            ckpt.get("best_val_mse"),
                            hist_last.get("_best_metric_value"),
                        ),
                    }
                )
            except Exception:
                pass
    return info


def format_status_table(rows: list[dict[str, Any]]) -> str:
    """Format run statuses as a concise ASCII table."""
    if not rows:
        return "No runs found."
    headers = ["run_id", "status", "task", "model_type", "epoch", "step", "best_metric", "done"]
    lines = [
        f"{headers[0]:<32} {headers[1]:<12} {headers[2]:<10} {headers[3]:<18} "
        f"{headers[4]:>5} {headers[5]:>6} {headers[6]:<20} {headers[7]:>4}",
        "-" * 116,
    ]
    for r in rows:
        bname = r.get("best_metric_name")
        bval = r.get("best_metric_value")
        bstr = (
            f"{bname}={bval:.4f}"
            if bname and isinstance(bval, (int, float))
            else (str(bval) if bval is not None else "-")
        )
        lines.append(
            f"{str(r.get('run_id', '')):<32} "
            f"{str(r.get('status', 'unknown')):<12} "
            f"{str(r.get('task') or '-'):<10} "
            f"{str(r.get('model_type') or '-'):<18} "
            f"{str(r.get('epoch') if r.get('epoch') is not None else '-'):>5} "
            f"{str(r.get('global_step') if r.get('global_step') is not None else '-'):>6} "
            f"{bstr:<20} "
            f"{'yes' if r.get('has_done_json') else 'no':>4}"
        )
    return "\n".join(lines)


def status(
    results_root: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    print_table: bool = False,
) -> list[dict[str, Any]]:
    """Inspect initialized, running, interrupted, failed, and completed runs."""
    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    runs_dir = res_root / "runs"
    artifacts_dir = res_root / "artifacts"

    by_id: dict[str, dict[str, Any]] = {}

    if runs_dir.exists():
        for json_path in sorted(runs_dir.glob("*.json")):
            rec = json.loads(json_path.read_text(encoding="utf-8"))
            rid = str(rec.get("run_id") or json_path.stem)
            val_metrics = rec.get("val_metrics") or {}
            sel_name = rec.get("selection_metric")
            sel_val = val_metrics.get(sel_name) if sel_name and isinstance(val_metrics, dict) else None
            hist = (rec.get("history_summary") or {}).get("latest") or {}
            by_id[rid] = {
                "run_id": rid,
                "status": rec.get("status", "unknown"),
                "task": rec.get("task"),
                "model_type": rec.get("model_type"),
                "split_regime": rec.get("split_regime", "100pct"),
                "epoch": hist.get("epoch"),
                "global_step": hist.get("global_step"),
                "best_metric_name": sel_name,
                "best_metric_value": sel_val,
                "has_last_pt": False,
                "has_best_pt": False,
                "has_done_json": False,
                "run_dir": str(artifacts_dir / rid),
                "updated_utc": rec.get("updated_utc"),
            }

    if artifacts_dir.exists():
        for cand in sorted(artifacts_dir.iterdir()):
            if not cand.is_dir():
                continue
            paths = get_run_paths(cand)
            if not (
                paths["last_pt"].exists()
                or paths["best_pt"].exists()
                or paths["done_json"].exists()
                or paths["history_csv"].exists()
            ):
                continue
            rid = cand.name
            art = _summarize_artifact_dir(cand)
            entry = by_id.setdefault(
                rid,
                {
                    "run_id": rid,
                    "status": art.get("status", "unknown"),
                    "task": art.get("task"),
                    "model_type": art.get("model_type"),
                    "split_regime": art.get("split_regime", "100pct"),
                    "epoch": None,
                    "global_step": None,
                    "best_metric_name": None,
                    "best_metric_value": None,
                    "updated_utc": None,
                },
            )
            for key, val in art.items():
                if key == "status":
                    if art.get("has_done_json"):
                        entry["status"] = "completed"
                    elif entry.get("status") not in ("completed", "interrupted", "failed") and val:
                        entry["status"] = val
                elif val is not None or key not in entry:
                    entry[key] = val

    rows = [by_id[k] for k in sorted(by_id.keys())]
    table = DisplayTable(
        rows,
        columns=[
            ("run_id", "Run ID"),
            ("status", "Status"),
            ("task", "Task"),
            ("model_type", "Model"),
            ("epoch", "Epoch"),
            ("global_step", "Step"),
            ("best_metric_name", "Metric"),
            ("best_metric_value", "Best Value"),
            ("has_done_json", "Done"),
        ],
        title="Run Status",
    )
    if print_table:
        if _is_notebook_environment():
            from IPython.display import display

            display(table)
        else:
            print(format_status_table(rows))
    return table


def _locate_run_dir(artifacts_dir: Path, run_id: str) -> Path:
    direct = artifacts_dir / run_id
    if direct.is_dir():
        return direct
    if artifacts_dir.exists():
        for sub in artifacts_dir.rglob("last.pt"):
            if sub.parent.name == run_id:
                return sub.parent
        for sub in artifacts_dir.rglob("best.pt"):
            if sub.parent.name == run_id:
                return sub.parent
    return direct


def finish(
    run_id: str,
    *,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
) -> RunResult:
    """Finalize an interrupted/plateaued run from its saved ``best.pt`` or ``last.pt``."""
    from madgan.experiments.evaluate import resolve_eval_datamodule

    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    run_dir = _locate_run_dir(res_root / "artifacts", run_id)
    paths = get_run_paths(run_dir)

    if paths["done_json"].exists():
        summary = json.loads(paths["done_json"].read_text(encoding="utf-8"))
        return RunResult(
            run_id=str(summary.get("run_id", run_id)),
            status="completed",
            metrics=dict(summary.get("val_metrics") or {}),
            history=[],
            checkpoint_path=summary.get("best_checkpoint_path"),
            checkpoint_sha256=summary.get("best_checkpoint_sha256"),
            artifacts_dir=str(run_dir),
            summary=summary,
        )

    if paths["best_pt"].exists():
        ckpt_path = paths["best_pt"]
    elif paths["last_pt"].exists():
        ckpt_path = paths["last_pt"]
    else:
        raise FileNotFoundError(
            f"Cannot finish run '{run_id}': neither best.pt nor last.pt exists in {run_dir}."
        )

    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    if not paths["best_pt"].exists():
        save_checkpoint(paths["best_pt"], ckpt)

    extra = ckpt.get("extra", {}) or {}
    ts = ckpt.get("train_state", {}) or {}
    history = list(ts.get("history", []))
    if history:
        write_history_csv(paths["history_csv"], history)

    model = MadGanModule.load_checkpoint(ckpt_path, map_location="cpu")
    dev = resolve_device(device)
    model.to(dev)

    runs_dir = res_root / "runs"
    run_json_path = runs_dir / f"{run_id}.json"
    existing_rec = (
        json.loads(run_json_path.read_text(encoding="utf-8"))
        if run_json_path.exists()
        else {}
    )
    cfg = existing_rec.get("config") or {}
    task = str(existing_rec.get("task") or extra.get("task") or cfg.get("task") or "ae").lower()
    model_type = str(
        existing_rec.get("model_type")
        or extra.get("model_type")
        or (cfg.get("model") or {}).get("type")
        or type(model).__name__
    )
    split_regime = str(existing_rec.get("split_regime") or extra.get("split_regime") or "100pct")
    seed = int(existing_rec.get("seed") or cfg.get("seed") or 47)

    dm = resolve_eval_datamodule(
        model,
        extra,
        data=data,
        data_root=data_root,
        results_root=res_root,
        device=dev,
    )

    trainer = Trainer(device=dev)
    eval_metrics = trainer.evaluate(model, dm, split="val", allow_test=False)
    inf_ms = eval_metrics.get("inference_ms_per_img")
    clean_val = {
        k: v
        for k, v in eval_metrics.items()
        if k != "confusion_matrix"
        and (k.startswith("val_") or k in ("active_units", "latent_dim", "active_unit_ratio", "inference_ms_per_img"))
    }

    figures_dir = res_root / "figures"
    recon_grid_path: str | None = None
    curves_path: str | None = None
    if hasattr(model, "decode"):
        val_loader = dm.val_loader() if hasattr(dm, "val_loader") else dm["val"]
        x_clean = _collect_val_class_batch(dm, val_loader, num_classes=10).to(dev)
        was_training = bool(model.training)
        model.eval()
        try:
            with torch.no_grad():
                out = model(x_clean)
                x_recon = out.x_recon if isinstance(out, LatentOutput) else out["x_recon"]
        finally:
            model.train(was_training)

        grid_img = stitch_recon_grid(
            x_clean.detach().cpu().numpy(),
            x_recon.detach().cpu().numpy(),
            pad=4,
        )

        def _write_grid(tmp_path: Path) -> None:
            with tmp_path.open("wb") as f:
                grid_img.save(f, format="PNG")

        art_grid = run_dir / "recon_grid.png"
        fig_grid = figures_dir / f"{run_id}_recon_grid.png"
        atomic_write_file(art_grid, _write_grid)
        atomic_write_file(fig_grid, _write_grid)
        recon_grid_path = str(art_grid)

        if history:
            has_elbo = any("val_neg_elbo_beta1" in row for row in history)
            cpath = save_loss_curves_png(
                history,
                figures_dir / f"{run_id}_curves.png",
                val_key="val_neg_elbo_beta1" if has_elbo else "val_mse",
                ylabel="Per-Image -ELBO (beta=1)" if has_elbo else "Per-Pixel MSE ([0, 1])",
                title=(
                    "VAE Training Loss & Clean VAL -ELBO (beta=1)"
                    if has_elbo
                    else "Autoencoder Reconstruction Loss"
                ),
            )
            if cpath is not None:
                curves_path = str(cpath)

    monitor_name = str(ts.get("monitor_name") or ("val_mse" if "val_mse" in clean_val else "val_loss"))
    reg_val = float(clean_val.get(monitor_name, ts.get("best_metric", 0.0)))
    checkpointer = Checkpointer(
        run_dir,
        checkpoints_csv=res_root / "checkpoints.csv",
        results_root=res_root,
    )
    ckpt_id = f"{run_id}_{split_regime}_seed{seed}"
    best_pt_path, best_sha = checkpointer.register_best(
        checkpoint_id=ckpt_id,
        run_id=run_id,
        model_type=model_type,
        split_regime=split_regime,
        seed=seed,
        val_metric_name=monitor_name,
        val_metric_value=reg_val,
    )

    num_params = (
        int(model.num_parameters())
        if hasattr(model, "num_parameters")
        else sum(p.numel() for p in model.parameters())
    )
    total_time = round(float(ts.get("total_train_time_sec", existing_rec.get("total_train_time_sec", 0.0))), 3)
    peak_gpu_mb = round(float(ts.get("peak_gpu_bytes", 0)) / (1024.0 * 1024.0), 2)
    best_rel = (
        checkpointer._relative_to_results(Path(best_pt_path))
        if best_pt_path is not None
        else None
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "model_type": model_type,
        "split_regime": split_regime,
        "seed": seed,
        "num_params": num_params,
        "epochs_completed": int(ts.get("epoch", 0)),
        "steps_completed": int(ts.get("global_step", 0)),
        "total_train_time_sec": total_time,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "inference_ms_per_img": inf_ms,
        "best_metric_name": monitor_name,
        "best_metric_value": reg_val,
        "val_metrics": clean_val,
        "best_checkpoint_id": ckpt_id if best_pt_path is not None else None,
        "best_checkpoint_path": best_pt_path,
        "best_checkpoint_rel_path": best_rel,
        "best_checkpoint_sha256": best_sha,
    }
    if "val_mse" in clean_val:
        summary["best_val_mse"] = float(clean_val["val_mse"])
    if "val_loss" in clean_val:
        summary["val_loss"] = float(clean_val["val_loss"])
    if "val_kl" in clean_val:
        summary["val_kl"] = float(clean_val["val_kl"])
    if "val_neg_elbo_beta1" in clean_val:
        summary["val_neg_elbo_beta1"] = float(clean_val["val_neg_elbo_beta1"])
    if "val_recon_loss" in clean_val:
        summary["val_recon_loss"] = float(clean_val["val_recon_loss"])
    if hasattr(model, "beta"):
        summary["beta"] = float(getattr(model, "beta"))
    if hasattr(model, "kl_warmup_epochs"):
        summary["kl_warmup_epochs"] = int(getattr(model, "kl_warmup_epochs"))
    if "val_top1_acc" in clean_val:
        summary["val_top1_acc"] = float(clean_val["val_top1_acc"])
    if "val_macro_f1" in clean_val:
        summary["val_macro_f1"] = float(clean_val["val_macro_f1"])
    if "latent_dim" in clean_val:
        summary["latent_dim"] = int(clean_val["latent_dim"])
    if recon_grid_path is not None:
        summary["recon_grid"] = recon_grid_path
    if curves_path is not None:
        summary["curves_png"] = curves_path

    mark_run_done(run_dir, summary)

    tracker = RunTracker(
        run_id=run_id,
        task=task,
        config=cfg,
        runs_dir=runs_dir,
        member=existing_rec.get("member"),
        model_type=model_type,
        suite_id=existing_rec.get("suite_id"),
        split_regime=split_regime,
        study_role=existing_rec.get("study_role"),
        is_ceiling=bool(existing_rec.get("is_ceiling", False)),
        selection_metric=existing_rec.get("selection_metric"),
        selection_mode=existing_rec.get("selection_mode"),
    )
    tracker.finish(
        num_params=num_params,
        total_train_time_sec=total_time,
        peak_gpu_mem_mb=peak_gpu_mb,
        inference_ms_per_img=inf_ms,
        best_checkpoint_path=best_pt_path,
        best_checkpoint_sha256=best_sha,
        val_metrics=clean_val,
    )

    return RunResult(
        run_id=run_id,
        status="completed",
        metrics=clean_val,
        history=history,
        checkpoint_path=best_pt_path,
        checkpoint_sha256=best_sha,
        artifacts_dir=str(run_dir),
        summary=summary,
    )


__all__ = [
    "build_model_from_cfg",
    "build_optimizer_for_model",
    "finish",
    "format_status_table",
    "metric_mode",
    "resolve_config_and_guard",
    "resolve_image_datamodule",
    "resolve_selection_and_monitor",
    "run",
    "status",
]
