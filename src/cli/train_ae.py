"""Thin CLI entry point for Autoencoder training (ConvAE and future ConvVAE)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dataset import ensure_local_npz, load_npz_dataset
from src.engine.ae_trainer import run_ae_from_config
from src.engine.factories import build_optimizer, build_scheduler
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.config import get_paths, load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Convolutional Autoencoder from YAML config.")
    parser.add_argument("--config", required=True, help="Path to AE YAML config (e.g. configs/m1_ae_d128.yaml).")
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument("--member", default=None, help="Team member name recorded in results/runs/.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and model wiring without training.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        model = build_model(cfg["model"])
        loss_fn = build_loss(cfg.get("loss", {"type": "ae_mse"}))
        optimizer = build_optimizer(model.parameters(), cfg["optimizer"])
        _ = build_scheduler(optimizer, cfg.get("scheduler"))
        print(
            f"[dry-run] AE config '{cfg['run_id']}' valid | "
            f"model={type(model).__name__} | loss={type(loss_fn).__name__}"
        )
        return

    paths = get_paths(args.data_root)
    results_root = Path(args.results_root).expanduser().resolve() if args.results_root else paths["results_dir"]
    local_npz = ensure_local_npz(paths["npz_path"])
    npz_data = load_npz_dataset(local_npz)
    summary = run_ae_from_config(
        cfg=cfg,
        npz_data=npz_data,
        results_root=results_root,
        member=args.member,
        verbose=True,
        enable_tensorboard=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
