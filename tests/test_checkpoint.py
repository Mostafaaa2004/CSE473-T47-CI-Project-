"""Tests for crash-safe checkpoint resume, SHA-256 verification, RunTracker failures, and evaluate CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.cli.evaluate import evaluate_checkpoint
from src.data.dataset import make_dataloaders
from src.engine.ae_trainer import (
    AETrainer,
    run_ae_interrupt_resume_smoke_test,
    run_ae_sweep,
    summarize_ae_sweep,
)
from src.engine.live_viz import LiveAEPlotter, TensorBoardAELogger
from src.engine.cls_trainer import ClsTrainer, run_classifier_suite
from src.engine.factories import build_optimizer, measure_inference_time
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


def test_ae_evaluate_val_single_encoder_pass(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="single_pass_ae", epochs=1, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=4, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model(cfg["model"]).to(dev)
    encode_calls = 0
    orig_encode = model.encode

    def _counting_encode(x):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(x)

    model.encode = _counting_encode  # type: ignore[method-assign]
    trainer = AETrainer(
        model=model,
        loss_fn=build_loss(cfg["loss"]),
        optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("single_pass_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=cfg,
        device=dev,
        run_dir=res_root / "artifacts" / "single_pass_ae",
    )
    stats = trainer.evaluate_val()
    assert encode_calls == len(loaders["val"])
    assert stats["latent_dim"] == 16


def test_ae_resume_preserves_dataloader_shuffle_order(tmp_path):
    npz_data = _make_synthetic_npz()

    def _run_sequence(res_root: Path, interrupt_at: int | None) -> list[list[float]]:
        cfg = _ae_cfg(run_id="shuffle_ae", epochs=4, latent_dim=16)
        run_dir = res_root / "artifacts" / "shuffle_ae"
        observed_batches: list[list[float]] = []

        def _make_trainer() -> AETrainer:
            set_seed(47)
            loaders = make_dataloaders(npz_data, batch_size=10, augment_train=False, seed=47, num_workers=0)
            dev = torch.device("cpu")
            model = build_model(cfg["model"]).to(dev)
            trainer = AETrainer(
                model=model,
                loss_fn=build_loss(cfg["loss"]),
                optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
                scheduler=None,
                loaders=loaders,
                tracker=RunTracker("shuffle_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
                cfg=cfg,
                device=dev,
                run_dir=run_dir,
            )
            orig_step = trainer.train_step

            def _recording_step(batch):
                xb = batch[0]
                observed_batches.append([float(xb[i].mean().item()) for i in range(xb.shape[0])])
                return orig_step(batch)

            trainer.train_step = _recording_step  # type: ignore[method-assign]
            return trainer

        if interrupt_at is not None:
            _make_trainer().fit(stop_after_epoch=interrupt_at)
        _make_trainer().fit()
        return observed_batches

    uninterrupted = _run_sequence(tmp_path / "full", interrupt_at=None)
    resumed = _run_sequence(tmp_path / "resumed", interrupt_at=2)
    assert len(uninterrupted) == len(resumed) == 16  # 40 train samples / batch_size 10 * 4 epochs
    # Epoch 1 != Epoch 3 (not replaying epoch 1's shuffle order), and resumed epochs 3..4 match uninterrupted.
    assert resumed[8:12] != resumed[0:4]
    assert resumed[8:] == uninterrupted[8:]


def test_base_trainer_skips_best_pt_on_nan_val_loss(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="nan_ae", epochs=1, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model(cfg["model"]).to(dev)
    run_dir = res_root / "artifacts" / "nan_ae"
    trainer = AETrainer(
        model=model,
        loss_fn=build_loss(cfg["loss"]),
        optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("nan_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=cfg,
        device=dev,
        run_dir=run_dir,
    )
    trainer.evaluate_val = lambda: {  # type: ignore[method-assign]
        "val_mse": float("nan"),
        "val_loss": float("nan"),
        "active_units": 0,
        "latent_dim": 16,
        "active_unit_ratio": 0.0,
    }
    trainer.fit()
    rpaths = get_run_paths(run_dir)
    assert rpaths["last_pt"].exists()
    assert not rpaths["best_pt"].exists()


def test_ae_keyboard_interrupt_marks_interrupted(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="kb_ae", epochs=2, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model(cfg["model"]).to(dev)
    trainer = AETrainer(
        model=model,
        loss_fn=build_loss(cfg["loss"]),
        optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("kb_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=cfg,
        device=dev,
        run_dir=res_root / "artifacts" / "kb_ae",
    )

    def _interrupt(_batch):
        raise KeyboardInterrupt()

    trainer.train_step = _interrupt  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()

    run_json = json.loads((res_root / "runs" / "kb_ae.json").read_text(encoding="utf-8"))
    assert run_json["status"] == "interrupted"


def test_measure_inference_time_single_batch_loader():
    model = build_model({"type": "conv_ae", "encoder_channels": [8, 16, 32, 64], "latent_dim": 16})
    ds = torch.utils.data.TensorDataset(torch.rand(6, 3, 64, 64), torch.zeros(6, dtype=torch.long))
    loader = torch.utils.data.DataLoader(ds, batch_size=6, shuffle=False)
    stats = measure_inference_time(model, loader, torch.device("cpu"), warmup_batches=2)
    assert stats["num_images"] == 6
    assert stats["ms_per_image"] > 0.0


def test_summarize_ae_sweep_val_mse_and_manual_override(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    dev = torch.device("cpu")

    run_cfgs = [
        ("m1_ae_d32", 32, tmp_path / "ae_d32.yaml"),
        ("m1_ae_d128", 128, tmp_path / "ae_d128.yaml"),
    ]
    for rid, ldim, cfg_path in run_cfgs:
        raw_cfg = {
            "run_id": rid,
            "task": "ae",
            "seed": 47,
            "model": {"type": "conv_ae", "encoder_channels": [8, 16, 32, 64], "latent_dim": ldim},
            "loss": {"type": "ae_mse"},
            "optimizer": {"type": "adam", "lr": 1e-3},
            "scheduler": {"type": "none"},
            "train": {"epochs": 1, "batch_size": 16, "noise_std": 0.0, "num_workers": 0},
        }
        cfg_path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
        cfg = deep_merge(load_base_config(), raw_cfg)
        loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
        model = build_model(cfg["model"]).to(dev)
        AETrainer(
            model=model,
            loss_fn=build_loss(cfg["loss"]),
            optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
            scheduler=None,
            loaders=loaders,
            tracker=RunTracker(rid, "ae", cfg, runs_dir=res_root / "runs", member="tester"),
            cfg=cfg,
            device=dev,
            run_dir=res_root / "artifacts" / rid,
            checkpoints_csv=res_root / "checkpoints.csv",
            results_root=res_root,
            npz_data=npz_data,
        ).fit()

    sweep_path = tmp_path / "ae_sweep.yaml"
    sweep_obj = {
        "sweep_id": "test_ae_sweep",
        "entrypoint": "src.cli.train_ae",
        "runs": [str(run_cfgs[0][2]), str(run_cfgs[1][2])],
        "selection": {
            "metric": "val_mse",
            "allowed_metrics": ["val_mse", "val_probe_macro_f1", "manual_run_id"],
            "manual_run_id": None,
        },
    }
    sweep_path.write_text(yaml.safe_dump(sweep_obj), encoding="utf-8")

    summary = summarize_ae_sweep(sweep_path, res_root)
    assert summary["num_runs"] == 2
    assert summary["selection_metric"] == "val_mse"
    expected_best = min(summary["runs"], key=lambda r: r["best_val_mse"])["run_id"]
    assert summary["winner"]["run_id"] == expected_best
    assert (res_root / "artifacts" / "test_ae_sweep" / "test_ae_sweep_summary.json").exists()

    sweep_obj["selection"]["metric"] = "manual_run_id"
    sweep_obj["selection"]["manual_run_id"] = "m1_ae_d32"
    sweep_path.write_text(yaml.safe_dump(sweep_obj), encoding="utf-8")
    manual_summary = summarize_ae_sweep(sweep_path, res_root)
    assert manual_summary["winner"]["run_id"] == "m1_ae_d32"

    sweep_obj["selection"]["metric"] = "val_probe_macro_f1"
    sweep_path.write_text(yaml.safe_dump(sweep_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="probe_scores"):
        summarize_ae_sweep(sweep_path, res_root)


def test_ae_smoke_test_helper():
    res = run_ae_interrupt_resume_smoke_test(device=torch.device("cpu"))
    assert res["status"] == "passed"
    assert res["epochs_completed"] == 4
    assert res["grid_size"] == [684, 140]


def test_ae_trainer_verbose_progress_output(tmp_path, capsys):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="verbose_ae", epochs=2, latent_dim=16)

    def _build_trainer() -> AETrainer:
        loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
        dev = torch.device("cpu")
        model = build_model(cfg["model"]).to(dev)
        return AETrainer(
            model=model,
            loss_fn=build_loss(cfg["loss"]),
            optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
            scheduler=None,
            loaders=loaders,
            tracker=RunTracker("verbose_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
            cfg=cfg,
            device=dev,
            run_dir=res_root / "artifacts" / "verbose_ae",
            npz_data=npz_data,
            verbose=True,
        )

    _build_trainer().fit()
    out1 = capsys.readouterr().out
    assert "Starting ConvAE" in out1
    assert "Epoch 01/2" in out1
    assert "Epoch 02/2" in out1
    assert "train=" in out1
    assert "val_mse=" in out1
    assert "ETA " in out1

    _build_trainer().fit()
    out2 = capsys.readouterr().out
    assert "Already completed" in out2


def test_live_ae_plotter_renders_dashboard_and_multi_run_overlay(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg = _ae_cfg(run_id="live_plot_ae", epochs=2, latent_dim=16)
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model(cfg["model"]).to(dev)

    class _DummyHandle:
        def __init__(self) -> None:
            self.updates = 0

        def update(self, _fig) -> None:
            self.updates += 1

    handle = _DummyHandle()
    display_calls = 0

    def _dummy_display(_fig, display_id: bool = False):
        nonlocal display_calls
        assert display_id is True
        display_calls += 1
        return handle

    plotter = LiveAEPlotter(recon_every=2, display_fn=_dummy_display, enabled=True)
    plotter.register_completed_run(
        "prev_ae",
        [
            {"epoch": 1, "train_loss": 0.08, "val_mse": 0.07, "active_units": 12},
            {"epoch": 2, "train_loss": 0.05, "val_mse": 0.04, "active_units": 14},
        ],
        latent_dim=16,
    )

    was_training_inside_step: list[bool] = []
    trainer = AETrainer(
        model=model,
        loss_fn=build_loss(cfg["loss"]),
        optimizer=build_optimizer(model.parameters(), cfg["optimizer"]),
        scheduler=None,
        loaders=loaders,
        tracker=RunTracker("live_plot_ae", "ae", cfg, runs_dir=res_root / "runs", member="tester"),
        cfg=cfg,
        device=dev,
        run_dir=res_root / "artifacts" / "live_plot_ae",
        npz_data=npz_data,
        verbose=False,
        on_epoch_end=plotter.on_epoch_end,
    )
    orig_step = trainer.train_step

    def _wrapped_step(batch):
        was_training_inside_step.append(bool(trainer.model.training))
        return orig_step(batch)

    trainer.train_step = _wrapped_step  # type: ignore[method-assign]
    trainer.fit()

    assert display_calls == 1
    assert handle.updates == 1
    assert "live_plot_ae" in plotter.completed_histories
    assert len(plotter.completed_histories["live_plot_ae"]) == 2
    assert all(was_training_inside_step)


def test_tensorboard_logger_noop_and_mock_writer(tmp_path):
    npz_data = _make_synthetic_npz()
    loaders = make_dataloaders(npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0)
    dev = torch.device("cpu")
    model = build_model({"type": "conv_ae", "encoder_channels": [8, 16, 32, 64], "latent_dim": 16}).to(dev)

    # Graceful no-op when tensorboard is absent from environment (or works if installed).
    noop_logger = TensorBoardAELogger(tmp_path / "tb_noop", recon_every=1)
    event = {
        "run_id": "tb_ae",
        "epoch": 1,
        "epochs": 2,
        "train_loss": 0.05,
        "val_mse": 0.04,
        "best_val_mse": 0.04,
        "active_units": 12,
        "latent_dim": 16,
        "peak_gpu_mb": 0.0,
        "model": model,
        "npz_data": npz_data,
        "val_loader": loaders["val"],
        "device": dev,
    }
    noop_logger.on_epoch_end(event)
    noop_logger.close()

    # Mock writer verifies scalar and image logging contracts.
    class _MockWriter:
        def __init__(self) -> None:
            self.scalars: list[tuple[str, float, int]] = []
            self.images: list[tuple[str, tuple[int, ...], int]] = []
            self.flushed = 0
            self.closed = False

        def add_scalar(self, tag: str, value: float, global_step: int) -> None:
            self.scalars.append((tag, float(value), int(global_step)))

        def add_image(self, tag: str, img_tensor, global_step: int) -> None:
            self.images.append((tag, tuple(img_tensor.shape), int(global_step)))

        def flush(self) -> None:
            self.flushed += 1

        def close(self) -> None:
            self.closed = True

    mock_writer = _MockWriter()
    logger = TensorBoardAELogger(tmp_path / "tb_mock", recon_every=1, writer=mock_writer)
    model.train()
    logger.on_epoch_end(event)
    assert model.training is True
    scalar_tags = {tag for tag, _val, _step in mock_writer.scalars}
    assert {"loss/train", "loss/val_mse", "latent/active_units", "latent/active_unit_ratio"}.issubset(
        scalar_tags
    )
    assert len(mock_writer.images) == 1
    assert mock_writer.images[0][0] == "recon/val_10class"
    assert mock_writer.images[0][1] == (3, 140, 684)
    assert mock_writer.flushed == 1
    logger.close()
    assert mock_writer.closed is True


def test_run_ae_sweep_end_to_end_with_resume(tmp_path):
    npz_data = _make_synthetic_npz()
    res_root = tmp_path / "results"
    cfg_paths = []
    for rid, ldim in [("sweep_d16", 16), ("sweep_d32", 32)]:
        cfg_path = tmp_path / f"{rid}.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "run_id": rid,
                    "task": "ae",
                    "seed": 47,
                    "model": {
                        "type": "conv_ae",
                        "encoder_channels": [8, 16, 32, 64],
                        "latent_dim": ldim,
                    },
                    "loss": {"type": "ae_mse"},
                    "optimizer": {"type": "adam", "lr": 1e-3},
                    "scheduler": {"type": "none"},
                    "train": {"epochs": 1, "batch_size": 16, "noise_std": 0.0, "num_workers": 0},
                }
            ),
            encoding="utf-8",
        )
        cfg_paths.append(str(cfg_path))

    sweep_path = tmp_path / "ae_sweep.yaml"
    sweep_path.write_text(
        yaml.safe_dump(
            {
                "sweep_id": "mini_ae_sweep",
                "entrypoint": "src.cli.train_ae",
                "runs": cfg_paths,
                "selection": {
                    "metric": "val_mse",
                    "allowed_metrics": ["val_mse", "manual_run_id"],
                    "manual_run_id": None,
                },
            }
        ),
        encoding="utf-8",
    )

    sum1 = run_ae_sweep(
        sweep_path=sweep_path,
        npz_data=npz_data,
        results_root=res_root,
        member="tester",
        device=torch.device("cpu"),
        verbose=False,
        live_plot=False,
        enable_tensorboard=False,
    )
    assert sum1["num_runs"] == 2
    assert (res_root / "artifacts" / "mini_ae_sweep" / "mini_ae_sweep_summary.json").exists()
    assert (res_root / "artifacts" / "sweep_d16" / "done.json").exists()
    assert (res_root / "artifacts" / "sweep_d32" / "done.json").exists()

    # Re-running skips completed runs cleanly and returns identical winner.
    sum2 = run_ae_sweep(
        sweep_path=sweep_path,
        npz_data=npz_data,
        results_root=res_root,
        member="tester",
        device=torch.device("cpu"),
        verbose=False,
        live_plot=False,
        enable_tensorboard=False,
    )
    assert sum2["winner"]["run_id"] == sum1["winner"]["run_id"]
    assert sum2["winner"]["best_val_mse"] == sum1["winner"]["best_val_mse"]
