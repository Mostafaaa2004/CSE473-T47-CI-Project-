"""Tests for crash-safe checkpoint resume, SHA-256 verification, RunTracker failures, and evaluate CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.cli.evaluate import evaluate_checkpoint
from src.data.dataset import make_dataloaders
from src.engine.ae_trainer import AETrainer
from src.engine.cls_trainer import ClsTrainer, run_classifier_suite
from src.engine.factories import build_optimizer
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.registry import build_model
from src.utils.checkpoint import get_run_paths, load_checkpoint
from src.utils.config import deep_merge, load_base_config
from src.utils.seed import set_seed


def _make_synthetic_npz(seed: int = 47) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    images = rng.randint(0, 255, size=(60, 64, 64, 3), dtype=np.uint8)
    # 6 per class 0..9: 4 train, 1 val, 1 test (every class guaranteed in val & test).
    labels = np.repeat(np.arange(10, dtype=np.int64), 6)
    train_idx = np.array([c * 6 + i for c in range(10) for i in range(4)], dtype=np.int64)
    val_idx = np.array([c * 6 + 4 for c in range(10)], dtype=np.int64)
    test_idx = np.array([c * 6 + 5 for c in range(10)], dtype=np.int64)
    train_10pct_idx = np.array([c * 6 for c in range(10)], dtype=np.int64)
    return {
        "images": images,
        "labels": labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_10pct_idx": train_10pct_idx,
    }


def _ae_cfg(run_id: str = "test_ae", epochs: int = 4, latent_dim: int = 32) -> dict:
    return deep_merge(
        load_base_config(),
        {
            "run_id": run_id,
            "task": "ae",
            "seed": 47,
            "model": {"type": "conv_ae", "encoder_channels": [16, 32, 64, 128], "latent_dim": latent_dim},
            "loss": {"type": "ae_mse"},
            "optimizer": {"type": "adam", "lr": 1e-3},
            "scheduler": {"type": "none"},
            "train": {"epochs": epochs, "batch_size": 16, "noise_std": 0.0, "num_workers": 0},
        },
    )


def test_ae_interrupt_resume_and_skip(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="ae_resume", epochs=4, latent_dim=32)
    run_dir = res_root / "artifacts" / "ae_resume"

    def _build_trainer() -> AETrainer:
        set_seed(47)
        loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
        dev = torch.device("cpu")
        model = build_model(cfg["model"]).to(dev)
        loss_fn = build_loss(cfg["loss"])
        opt = build_optimizer(model.parameters(), cfg["optimizer"])
        tracker = RunTracker("ae_resume", "ae", cfg, runs_dir=res_root / "runs", member="tester")
        return AETrainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=opt,
            scheduler=None,
            loaders=loaders,
            tracker=tracker,
            cfg=cfg,
            device=dev,
            run_dir=run_dir,
            checkpoints_csv=res_root / "checkpoints.csv",
            results_root=res_root,
            npz_data=npz_data,
            figures_dir=res_root / "figures",
        )

    # 1. Run epochs 1..2 and simulate disconnect.
    res1 = _build_trainer().fit(stop_after_epoch=2)
    assert res1["status"] == "interrupted" and res1["epoch"] == 2
    rpaths = get_run_paths(run_dir)
    assert rpaths["last_pt"].exists() and not rpaths["done_json"].exists()
    run_json = json.loads((res_root / "runs" / "ae_resume.json").read_text(encoding="utf-8"))
    assert run_json["status"] == "interrupted"

    # 2. Resume to epoch 4.
    res2 = _build_trainer().fit()
    assert rpaths["done_json"].exists()
    ckpt = load_checkpoint(rpaths["last_pt"])
    assert [row["epoch"] for row in ckpt["history"]] == [1, 2, 3, 4]
    assert (res_root / "checkpoints.csv").exists()
    assert (res_root / "figures" / "ae_resume_curves.png").exists()

    grid_img = Image.open(rpaths["run_dir"] / "recon_grid.png")
    # 10 classes * 64px + 11 * 4px pad = 684; 2 rows * 64px + 3 * 4px pad = 140.
    assert grid_img.size == (684, 140)

    final_json = json.loads((res_root / "runs" / "ae_resume.json").read_text(encoding="utf-8"))
    assert final_json["status"] == "completed"
    assert final_json["test_metrics"] is None
    assert final_json["best_checkpoint_sha256"] == res2["best_checkpoint_sha256"]

    # 3. Third invocation skips via done.json.
    res3 = _build_trainer().fit()
    assert res3["best_val_mse"] == res2["best_val_mse"]


def test_cls_step_interrupt_and_resume(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = deep_merge(
        load_base_config(),
        {
            "run_id": "cls_resume",
            "task": "classifier",
            "seed": 47,
            "model": {"type": "encoder_classifier", "encoder_channels": [16, 32, 64, 128], "head_type": "gap"},
            "loss": {"type": "cross_entropy"},
            "optimizer": {"type": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
            "train": {"max_steps": 8, "eval_every_steps": 2, "early_stopping_patience_evals": 10},
        },
    )
    run_dir = res_root / "artifacts" / "cls_resume"

    def _build_trainer() -> ClsTrainer:
        set_seed(47)
        loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
        dev = torch.device("cpu")
        model = build_model(cfg["model"]).to(dev)
        loss_fn = build_loss(cfg["loss"])
        opt = build_optimizer(model.parameters(), cfg["optimizer"])
        tracker = RunTracker("cls_resume", "classifier", cfg, runs_dir=res_root / "runs", member="tester")
        return ClsTrainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=opt,
            scheduler=None,
            loaders=loaders,
            tracker=tracker,
            cfg=cfg,
            device=dev,
            run_dir=run_dir,
            checkpoints_csv=res_root / "checkpoints.csv",
            results_root=res_root,
        )

    res1 = _build_trainer().fit(stop_after_steps=4)
    assert res1["status"] == "interrupted" and res1["global_step"] == 4

    res2 = _build_trainer().fit()
    assert res2["steps_completed"] == 8
    ckpt = load_checkpoint(get_run_paths(run_dir)["last_pt"])
    assert [row["global_step"] for row in ckpt["history"]] == [2, 4, 6, 8]


def test_evaluate_cli_reproduces_metrics_and_verifies_sha256(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"

    # 1. Train tiny AE.
    ae_cfg = _ae_cfg(run_id="eval_ae", epochs=2, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    ae_model = build_model(ae_cfg["model"]).to(dev)
    ae_trainer = AETrainer(
        model=ae_model,
        loss_fn=build_loss(ae_cfg["loss"]),
        optimizer=build_optimizer(ae_model.parameters(), ae_cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("eval_ae", "ae", ae_cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=ae_cfg,
        device=dev,
        run_dir=res_root / "artifacts" / "eval_ae",
        checkpoints_csv=res_root / "checkpoints.csv",
        results_root=res_root,
        npz_data=npz_data,
    )
    ae_sum = ae_trainer.fit()

    eval_ae = evaluate_checkpoint(
        checkpoint="eval_ae_100pct_seed47",
        split="val",
        results_root=res_root,
        verify_sha256=True,
        npz_data=npz_data,
        device=dev,
    )
    assert abs(eval_ae["metrics"]["val_mse"] - ae_sum["best_val_mse"]) < 1e-5

    # 2. Train tiny LinearProbe on frozen AE latents and evaluate with --save-cm + --update-run-record.
    probe_cfg = deep_merge(
        load_base_config(),
        {
            "run_id": "eval_lin",
            "task": "probe",
            "seed": 47,
            "model": {"type": "linear_probe", "latent_dim": 16},
            "loss": {"type": "cross_entropy"},
            "optimizer": {"type": "adamw"},
            "train": {
                "augment_train": False,
                "run_10pct_repeats": False,
                "max_steps": 4,
                "eval_every_steps": 2,
                "early_stopping_patience_evals": 5,
                "num_workers": 0,
            },
            "trials": [{"trial_id": "lin_t01", "lr": 1e-2, "weight_decay": 0.0, "batch_size": 16}],
        },
    )
    probe_rep = run_classifier_suite(
        probe_cfg, npz_data, results_root=res_root, ae_checkpoint=ae_sum["best_checkpoint_path"], member="tester", device=dev
    )
    eval_probe_val = evaluate_checkpoint(
        checkpoint="eval_lin_100pct_seed47",
        split="val",
        results_root=res_root,
        verify_sha256=True,
        save_cm=True,
        update_run_record=True,
        npz_data=npz_data,
        device=dev,
    )
    assert abs(eval_probe_val["metrics"]["val_macro_f1"] - probe_rep["best_100pct"]["val_macro_f1"]) < 1e-5
    assert Path(eval_probe_val["metrics"]["cm_txt"]).exists()
    assert Path(eval_probe_val["metrics"]["cm_png"]).exists()

    eval_probe_test = evaluate_checkpoint(
        checkpoint="eval_lin_100pct_seed47",
        split="test",
        results_root=res_root,
        verify_sha256=True,
        update_run_record=True,
        npz_data=npz_data,
        device=dev,
    )
    assert "test_macro_f1" in eval_probe_test["metrics"]
    updated_json = json.loads(
        (res_root / "runs" / f"{probe_rep['best_100pct']['run_id']}.json").read_text(encoding="utf-8")
    )
    assert updated_json["test_metrics"]["test_macro_f1"] == eval_probe_test["metrics"]["test_macro_f1"]

    # 3. Tamper detection: corrupting 1 byte in checkpoint must fail verify_sha256=True.
    ckpt_file = Path(eval_ae["checkpoint_path"])
    raw = bytearray(ckpt_file.read_bytes())
    raw[-1] ^= 0xFF
    ckpt_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_checkpoint(
            checkpoint="eval_ae_100pct_seed47",
            split="val",
            results_root=res_root,
            verify_sha256=True,
            npz_data=npz_data,
            device=dev,
        )


def test_tracker_records_failed_run(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="failing_ae", epochs=2, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model(cfg["model"]).to(dev)
    trainer = AETrainer(
        model=model,
        loss_fn=build_loss(cfg["loss"]),
        optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("failing_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=cfg,
        device=dev,
        run_dir=res_root / "artifacts" / "failing_ae",
    )

    def _boom(_batch):
        raise RuntimeError("simulated OOM")

    trainer.train_step = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated OOM"):
        trainer.fit()

    run_json = json.loads((res_root / "runs" / "failing_ae.json").read_text(encoding="utf-8"))
    assert run_json["status"] == "failed"
    assert "simulated OOM" in run_json["error"]
