"""Thin CLI entry point for Autoencoder training (ConvAE and future ConvVAE)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dataset import ensure_local_npz, load_npz_dataset, make_dataloaders
from src.engine.ae_trainer import AETrainer
from src.engine.factories import build_optimizer, build_scheduler
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.config import get_paths, load_config
from src.utils.seed import set_seed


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

    import torch

    paths = get_paths(args.data_root)
    results_root = Path(args.results_root).expanduser().resolve() if args.results_root else paths["results_dir"]
    seed = int(cfg.get("seed", cfg["splits"]["base_train_seed"]))
    set_seed(seed)

    local_npz = ensure_local_npz(paths["npz_path"])
    npz_data = load_npz_dataset(local_npz)
    train_cfg = cfg.get("train", {})
    loaders = make_dataloaders(
        npz_data,
        batch_size=int(train_cfg.get("batch_size", 128)),
        label_mode="100pct",
        augment_train=False,
        seed=seed,
        num_workers=int(train_cfg.get("num_workers", 2)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    loss_fn = build_loss(cfg.get("loss", {"type": "ae_mse"}))
    optimizer = build_optimizer(model.parameters(), cfg["optimizer"])
    scheduler = build_scheduler(
        optimizer, cfg.get("scheduler"), total_steps=int(train_cfg.get("epochs", 40))
    )

    run_id = str(cfg["run_id"])
    tracker = RunTracker(
        run_id=run_id,
        task=cfg["task"],
        config=cfg,
        runs_dir=results_root / "runs",
        member=args.member,
    )
    trainer = AETrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        loaders=loaders,
        tracker=tracker,
        cfg=cfg,
        device=device,
        run_dir=results_root / "artifacts" / run_id,
        checkpoints_csv=results_root / "checkpoints.csv",
        results_root=results_root,
        npz_data=npz_data,
        figures_dir=results_root / "figures",
    )
    summary = trainer.fit()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
