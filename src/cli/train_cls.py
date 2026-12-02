"""Thin CLI entry point for Probes, Fine-Tuned Encoder, Baseline, and Reference Classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dataset import ensure_local_npz, load_npz_dataset
from src.engine.cls_trainer import run_classifier_suite
from src.engine.factories import build_optimizer, build_scheduler
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.config import get_paths, load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train probes or image classifiers from YAML config.")
    parser.add_argument("--config", required=True, help="Path to classifier/probe YAML config.")
    parser.add_argument("--ae-checkpoint", default=None, help="Optional AE/VAE checkpoint path for probes or fine-tuning.")
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument("--member", default=None, help="Team member name recorded in results/runs/.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and model wiring without training.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    overrides = {}
    if args.ae_checkpoint:
        overrides["model"] = {"pretrained_ae_checkpoint": args.ae_checkpoint}
    cfg = load_config(args.config, overrides=overrides or None)

    if args.dry_run:
        first_trial = cfg["trials"][0] if cfg.get("trials") else {}
        model_cfg = dict(cfg["model"])
        for key in ("stem_mode", "hidden_dim", "dropout"):
            if key in first_trial:
                model_cfg[key] = first_trial[key]
        if model_cfg["type"] == "resnet18":
            model_cfg["pretrained"] = False
        model = build_model(model_cfg)
        loss_fn = build_loss(cfg.get("loss", {"type": "cross_entropy"}))
        opt_cfg = {**cfg.get("optimizer", {"type": "adamw"}), "lr": first_trial.get("lr", 1e-3)}
        optimizer = build_optimizer(model.parameters(), opt_cfg)
        _ = build_scheduler(optimizer, cfg.get("scheduler"))
        print(
            f"[dry-run] Classifier config '{cfg['run_id']}' valid | "
            f"model={type(model).__name__} | trials={len(cfg.get('trials', []))}"
        )
        return

    paths = get_paths(args.data_root)
    results_root = Path(args.results_root).expanduser().resolve() if args.results_root else paths["results_dir"]
    local_npz = ensure_local_npz(paths["npz_path"])
    npz_data = load_npz_dataset(local_npz)

    report = run_classifier_suite(
        cfg=cfg,
        npz_data=npz_data,
        results_root=results_root,
        ae_checkpoint=args.ae_checkpoint,
        member=args.member,
    )
    best = report["best_100pct"]
    print(
        json.dumps(
            {
                "run_id": report["run_id"],
                "best_trial": best["trial_cfg"]["trial_id"],
                "val_top1_acc": best["val_top1_acc"],
                "val_macro_f1": best["val_macro_f1"],
                "summary_10pct": report["summary_10pct"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
