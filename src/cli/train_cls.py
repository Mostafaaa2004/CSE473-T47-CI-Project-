"""Thin CLI entry point for Probes, Fine-Tuned Encoder, Baseline, and Reference Classifiers."""

from __future__ import annotations

import argparse

from src.data.dataset import load_npz_dataset, make_dataloaders
from src.engine.cls_trainer import ClsTrainer
from src.engine.factories import build_optimizer, build_scheduler
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.config import get_paths, load_config
from src.utils.seed import set_seed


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

    import torch

    paths = get_paths(args.data_root)
    set_seed(int(cfg.get("seed", cfg["splits"]["base_train_seed"])))
    npz_data = load_npz_dataset(paths["npz_path"])
    train_cfg = cfg.get("train", {})
    loaders = make_dataloaders(
        npz_data,
        batch_size=int(cfg["trials"][0].get("batch_size", 128)) if cfg.get("trials") else 128,
        label_mode="100pct",
        augment_train=bool(train_cfg.get("augment_train", True)),
        seed=int(cfg.get("seed", cfg["splits"]["base_train_seed"])),
        num_workers=int(train_cfg.get("num_workers", 2)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    loss_fn = build_loss(cfg.get("loss", {"type": "cross_entropy"}))
    opt_cfg = {**cfg.get("optimizer", {"type": "adamw"}), "lr": cfg["trials"][0].get("lr", 1e-3)}
    optimizer = build_optimizer(model.parameters(), opt_cfg)
    scheduler = build_scheduler(optimizer, cfg.get("scheduler"))
    tracker = RunTracker(
        run_id=cfg["run_id"],
        task=cfg["task"],
        config=cfg,
        runs_dir=paths["runs_dir"] if args.results_root is None else f"{args.results_root}/runs",
        member=args.member,
    )
    trainer = ClsTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        loaders=loaders,
        tracker=tracker,
        cfg=cfg,
        device=device,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
