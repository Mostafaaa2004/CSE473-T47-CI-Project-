"""Tests for experimental protocol fairness, step-based stopping, zero TEST leakage, and ML sanity."""

from __future__ import annotations

import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine.cls_trainer import ClsTrainer, run_classifier_suite
from src.engine.factories import build_optimizer
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.config import deep_merge, load_base_config
from src.utils.seed import set_seed


def test_step_based_early_stopping_parity_100pct_vs_10pct(tmp_path):
    """Both 100-sample and 10-sample datasets must stop on the exact same global_step."""
    base_cfg = load_base_config()
    dev = torch.device("cpu")

    def _run_for_n_samples(n_samples: int, tag: str) -> int:
        cfg = deep_merge(
            base_cfg,
            {
                "run_id": tag,
                "task": "probe",
                "seed": 47,
                "model": {"type": "linear_probe", "latent_dim": 8},
                "loss": {"type": "cross_entropy"},
                "optimizer": {"type": "adamw", "lr": 1e-3},
                "train": {
                    "max_steps": 100,
                    "eval_every_steps": 5,
                    "early_stopping_patience_evals": 2,
                    "early_stopping_min_delta": 1e-4,
                },
            },
        )
        x = torch.randn(n_samples, 8)
        y = torch.arange(n_samples, dtype=torch.long) % 10
        tr_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        va_loader = DataLoader(TensorDataset(torch.randn(10, 8), torch.arange(10) % 10), batch_size=10)
        model = build_model(cfg["model"]).to(dev)
        trainer = ClsTrainer(
            model=model,
            loss_fn=build_loss(cfg["loss"]),
            optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
            scheduler=None,
            loaders={"train": tr_loader, "val": va_loader},
            tracker=RunTracker(tag, "probe", cfg, runs_dir=tmp_path / "runs", member="tester"),
            cfg=cfg,
            device=dev,
            run_dir=tmp_path / "artifacts" / tag,
        )
        # Constant val_loss ensures improvement only at eval 1 (step 5, from inf -> 1.0),
        # then no improvement at eval 2 (step 10) and eval 3 (step 15) -> stops at step 15.
        trainer.evaluate_val = lambda: {"val_loss": 1.0, "val_top1_acc": 0.5, "val_macro_f1": 0.5}  # type: ignore[method-assign]
        summary = trainer.fit(register_checkpoint_on_done=False)
        return int(summary["steps_completed"])

    steps_100pct = _run_for_n_samples(100, "parity_100")
    steps_10pct = _run_for_n_samples(10, "parity_10")
    assert steps_100pct == 15
    assert steps_10pct == 15


def test_suite_zero_test_leakage_and_val_macro_f1_selection(tmp_path):
    rng = np.random.RandomState(47)
    images = rng.randint(0, 255, size=(60, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), 6)
    npz_data = {
        "images": images,
        "labels": labels,
        "train_idx": np.array([c * 6 + i for c in range(10) for i in range(4)], dtype=np.int64),
        "val_idx": np.array([c * 6 + 4 for c in range(10)], dtype=np.int64),
        "test_idx": np.array([c * 6 + 5 for c in range(10)], dtype=np.int64),
        "train_10pct_idx": np.array([c * 6 for c in range(10)], dtype=np.int64),
    }
    res_root = tmp_path / "results"
    cfg = deep_merge(
        load_base_config(),
        {
            "run_id": "suite_test",
            "task": "classifier",
            "seed": 47,
            "model": {"type": "encoder_classifier", "encoder_channels": [8, 16, 32, 64], "head_type": "gap"},
            "loss": {"type": "cross_entropy"},
            "optimizer": {"type": "adamw"},
            "train": {
                "augment_train": False,
                "run_10pct_repeats": True,
                "max_steps": 4,
                "eval_every_steps": 2,
                "early_stopping_patience_evals": 5,
                "num_workers": 0,
            },
            "trials": [
                {"trial_id": "t01", "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1, "batch_size": 16},
                {"trial_id": "t02", "lr": 5e-4, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 16},
            ],
        },
    )

    report = run_classifier_suite(cfg, npz_data, results_root=res_root, member="tester", device=torch.device("cpu"))
    assert report["num_trials"] == 2
    assert len(report["runs_10pct"]) == 3

    # Verify zero TEST columns in trials.csv and test_metrics=None in all run JSONs.
    trials_csv = res_root / "artifacts" / "suite_test" / "suite_test_trials.csv"
    with trials_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(not k.startswith("test_") for k in rows[0].keys())

    for run_json_path in (res_root / "runs").glob("*.json"):
        data = json.loads(run_json_path.read_text(encoding="utf-8"))
        assert data["test_metrics"] is None


def test_overfit_one_batch_conv_ae():
    """Golden ML sanity check: ConvAE(d=128) must memorize a structured batch of 8 images on CPU."""
    set_seed(47)
    model = build_model({"type": "conv_ae", "latent_dim": 128})
    loss_fn = build_loss({"type": "ae_mse"})
    optimizer = build_optimizer(model.parameters(), {"type": "adam", "lr": 3e-3})

    # Structured 64x64 RGB images (gradients + distinct colored patches) rather than incompressible white noise.
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, 64),
        torch.linspace(0.0, 1.0, 64),
        indexing="ij",
    )
    imgs = []
    for i in range(8):
        img = torch.stack(
            [
                ((xx + 0.1 * i) % 1.0),
                ((yy + 0.15 * i) % 1.0),
                torch.full_like(xx, 0.1 * (i + 1)),
            ],
            dim=0,
        )
        r0, c0 = 8 + (i % 4) * 8, 8 + (i // 4) * 16
        img[:, r0 : r0 + 20, c0 : c0 + 20] = 0.9 if i % 2 == 0 else 0.1
        imgs.append(img)
    x_batch = torch.stack(imgs, dim=0)

    model.train()
    initial_loss = None
    final_loss = None
    for step in range(120):
        optimizer.zero_grad(set_to_none=True)
        out = model(x_batch)
        loss = loss_fn(out, x_batch)["loss"]
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss / 5.0
    assert final_loss < 0.015
