"""Phase 4 tests: Level-1 runner, partial sweeps, status/finish, model-agnostic eval, adaptive report, CLI."""

from __future__ import annotations

import ast
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import madgan as mg
from madgan.cli import main as cli_main
from madgan.engine.checkpoint import load_checkpoint
from madgan.experiments.report import (
    TABLE_1_2_SPEC,
    build_adaptive_table,
    generate_report,
)
from madgan.experiments.study import summarize_sweep


def _write_synthetic_data_root(root: Path, *, num_classes: int = 10, n_train: int = 20) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    # 20 train (2 per class), 10 train_10pct (1 per class), 10 val, 10 test = 40 total
    n_val = num_classes
    n_test = num_classes
    total = n_train + n_val + n_test
    images = rng.integers(0, 256, size=(total, 64, 64, 3), dtype=np.uint8)
    labels = np.array(
        [i % num_classes for i in range(n_train)]
        + list(range(num_classes))
        + list(range(num_classes)),
        dtype=np.int64,
    )
    train_idx = np.arange(0, n_train, dtype=np.int64)
    train_10pct_idx = np.arange(0, num_classes, dtype=np.int64)
    val_idx = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_idx = np.arange(n_train + n_val, total, dtype=np.int64)

    npz_path = data_dir / "imagenet10_64x64.npz"
    np.savez(
        npz_path,
        images=images,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_10pct_idx=train_10pct_idx,
    )
    return root


def test_run_overrides_and_collision_guard_parity(tmp_path: Path) -> None:
    data_root = _write_synthetic_data_root(tmp_path / "proj")
    res_root = tmp_path / "results"

    # 1. Canonical run (cloned 1-epoch config so test stays fast)
    cfg_canon = mg.load_config("configs/m1_ae_d128.yaml")
    cfg_canon["train"]["epochs"] = 1
    cfg_canon["train"]["num_workers"] = 0
    cfg_canon["train"]["batch_size"] = 8
    cfg_canon.pop("_applied_overrides", None)

    res_canon = mg.run(
        cfg_canon,
        data_root=data_root,
        results_root=res_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
    )
    assert res_canon.run_id == "m1_ae_d128"
    canon_done = res_root / "artifacts" / "m1_ae_d128" / "done.json"
    assert canon_done.exists()
    canon_mtime = canon_done.stat().st_mtime_ns

    # 2. Run from YAML path + ConvAE dotted overrides (triggers collision guard)
    ov = {
        "model.latent_dim": 64,
        "train.noise_std": 0.1,
        "train.epochs": 1,
        "train.batch_size": 8,
        "train.num_workers": 0,
    }
    with pytest.warns(UserWarning, match="__ov_"):
        res_ov = mg.run(
            "configs/m1_ae_d128.yaml",
            overrides=ov,
            data_root=data_root,
            results_root=res_root,
            device="cpu",
            live_plot=False,
            enable_tensorboard=False,
            verbose=False,
        )

    assert res_ov.run_id.startswith("m1_ae_d128__ov_")
    assert res_ov.status == "completed"
    assert int(res_ov.metrics["latent_dim"]) == 64
    ckpt = load_checkpoint(res_ov.checkpoint_path)
    assert int(ckpt["model_config"]["latent_dim"]) == 64
    assert float(ckpt["model_config"]["noise_std"]) == pytest.approx(0.1)
    assert canon_done.stat().st_mtime_ns == canon_mtime

    # 3. Pre-loaded mg.load_config(path, overrides=...) MUST compute the same guarded run_id & skip!
    preloaded = mg.load_config("configs/m1_ae_d128.yaml", overrides=ov)
    with pytest.warns(UserWarning, match=res_ov.run_id):
        res_preloaded = mg.run(
            preloaded,
            data_root=data_root,
            results_root=res_root,
            device="cpu",
            live_plot=False,
            enable_tensorboard=False,
            verbose=False,
        )
    assert res_preloaded.run_id == res_ov.run_id
    assert res_preloaded.history == []  # Skipped cleanly via done.json


def test_partial_sweep_and_only_filter(tmp_path: Path) -> None:
    data_root = _write_synthetic_data_root(tmp_path / "proj")
    res_root = tmp_path / "results"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        summary = mg.run_study(
            "configs/sweeps/m1_ae_sweep.yaml",
            only=["m1_ae_d128"],
            partial=True,
            overrides={"train.epochs": 1, "train.batch_size": 8, "train.num_workers": 0},
            data_root=data_root,
            results_root=res_root,
            device="cpu",
            live_plot=False,
            enable_tensorboard=False,
            verbose=False,
        )

    assert summary["sweep_id"] == "m1_ae_sweep"
    assert summary["num_runs"] == 1
    assert summary["total_runs"] == 4
    assert summary["is_partial"] is True
    assert len(summary["missing_runs"]) == 3
    assert summary["winner"] is not None
    assert summary["winner"]["run_id"].startswith("m1_ae_d128__ov_")

    with pytest.raises(FileNotFoundError, match="incomplete"):
        summarize_sweep(
            "configs/sweeps/m1_ae_sweep.yaml",
            results_root=res_root,
            partial=False,
            overrides={"train.epochs": 1, "train.batch_size": 8, "train.num_workers": 0},
        )


def test_status_and_finish_lifecycle(tmp_path: Path) -> None:
    data_root = _write_synthetic_data_root(tmp_path / "proj")
    res_root = tmp_path / "results"

    res_int = mg.run(
        "configs/m1_ae_d128.yaml",
        overrides={
            "run_id": "ae_manual_stop",
            "train.epochs": 4,
            "train.batch_size": 8,
            "train.num_workers": 0,
        },
        data_root=data_root,
        results_root=res_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
        stop_after_epoch=2,
    )
    assert res_int.status == "interrupted"

    rows_before = mg.status(results_root=res_root)
    row_map = {r["run_id"]: r for r in rows_before}
    assert row_map["ae_manual_stop"]["status"] == "interrupted"
    assert row_map["ae_manual_stop"]["has_last_pt"] is True
    assert row_map["ae_manual_stop"]["has_done_json"] is False

    res_fin = mg.finish(
        "ae_manual_stop",
        results_root=res_root,
        data_root=data_root,
        device="cpu",
    )
    assert res_fin.status == "completed"
    assert (res_root / "artifacts" / "ae_manual_stop" / "done.json").exists()
    assert (res_root / "artifacts" / "ae_manual_stop" / "recon_grid.png").exists()
    assert (res_root / "figures" / "ae_manual_stop_curves.png").exists()
    assert "val_mse" in res_fin.metrics
    assert res_fin.metrics["inference_ms_per_img"] is not None

    rows_after = {r["run_id"]: r for r in mg.status(results_root=res_root)}
    assert rows_after["ae_manual_stop"]["status"] == "completed"
    assert rows_after["ae_manual_stop"]["has_done_json"] is True

    with pytest.raises(FileNotFoundError, match="Cannot finish run"):
        mg.finish("does_not_exist", results_root=res_root, data_root=data_root)


def test_evaluate_model_agnostic_sha256_and_portable_probe(tmp_path: Path) -> None:
    # 1. Confirm evaluate.py has zero isinstance calls
    eval_src = Path("src/madgan/experiments/evaluate.py").read_text(encoding="utf-8")
    tree = ast.parse(eval_src)
    isinstance_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
    ]
    assert isinstance_calls == []

    data_root = _write_synthetic_data_root(tmp_path / "proj")
    res_root = tmp_path / "results"

    # 2. Train tiny AE, verify SHA-256 and VAL parity, and catch 1-byte tampering
    ae_res = mg.run(
        "configs/m1_ae_d128.yaml",
        overrides={
            "run_id": "ae_eval_ref",
            "model.latent_dim": 32,
            "train.epochs": 1,
            "train.batch_size": 8,
            "train.num_workers": 0,
        },
        data_root=data_root,
        results_root=res_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
    )
    eval_ae = mg.evaluate_checkpoint(
        "ae_eval_ref_100pct_seed47",
        split="val",
        verify_sha256=True,
        data_root=data_root,
        results_root=res_root,
        device="cpu",
    )
    assert eval_ae["sha256_verified"] is True
    assert eval_ae["metrics"]["val_mse"] == pytest.approx(ae_res.metrics["val_mse"], rel=1e-5)
    assert eval_ae["metrics"]["active_units"] == ae_res.metrics["active_units"]

    # Tamper 1 byte of the registered checkpoint
    ckpt_file = Path(ae_res.checkpoint_path)
    raw_bytes = bytearray(ckpt_file.read_bytes())
    raw_bytes[len(raw_bytes) // 2] ^= 0xFF
    ckpt_file.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mg.evaluate_checkpoint(
            "ae_eval_ref_100pct_seed47",
            split="val",
            verify_sha256=True,
            data_root=data_root,
            results_root=res_root,
            device="cpu",
        )

    # Restore clean AE for probe test
    ae_res2 = mg.run(
        "configs/m1_ae_d128.yaml",
        overrides={
            "run_id": "ae_for_probe",
            "model.latent_dim": 16,
            "train.epochs": 1,
            "train.batch_size": 8,
            "train.num_workers": 0,
        },
        data_root=data_root,
        results_root=res_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
    )

    # 3. Probe suite with arbitrary dotted trial override + enforce_trial_cap=False (9 trials)
    probe_cfg = mg.load_config("configs/m1_probe_linear.yaml")
    probe_cfg["run_id"] = "probe_dotted_test"
    probe_cfg["train"]["max_steps"] = 2
    probe_cfg["train"]["eval_every_steps"] = 1
    probe_cfg["splits"]["ten_percent_seeds"] = [47, 147]
    probe_cfg["trials"] = [
        {"trial_id": f"pt_{i}", "optimizer.type": "sgd", "optimizer.lr": 1e-2, "optimizer.momentum": 0.9, "batch_size": 8}
        for i in range(9)
    ]

    suite_res = mg.run_classifier_suite(
        probe_cfg,
        data_root=data_root,
        results_root=res_root,
        ae_checkpoint=ae_res2.checkpoint_path,
        device="cpu",
        enforce_trial_cap=False,
        verbose=False,
    )
    assert suite_res["num_trials"] == 9
    assert len(suite_res["runs_10pct"]) == 2

    # Delete cached latents NPZ; StandardizedProbe must still evaluate cleanly on VAL and TEST!
    for cached in (res_root / "cache").glob("*_latents.npz"):
        cached.unlink()
    assert list((res_root / "cache").glob("*_latents.npz")) == []

    eval_probe_val = mg.evaluate_checkpoint(
        "probe_dotted_test_100pct_seed47",
        split="val",
        verify_sha256=True,
        data_root=data_root,
        results_root=res_root,
        device="cpu",
    )
    assert eval_probe_val["metrics"]["val_macro_f1"] == pytest.approx(
        suite_res["best_100pct"]["val_macro_f1"], rel=1e-5
    )

    eval_probe_test = mg.evaluate_checkpoint(
        "probe_dotted_test_100pct_seed47",
        split="test",
        verify_sha256=True,
        save_cm=True,
        update_run_record=True,
        data_root=data_root,
        results_root=res_root,
        device="cpu",
    )
    assert "test_macro_f1" in eval_probe_test["metrics"]
    assert Path(eval_probe_test["metrics"]["cm_txt"]).exists()
    assert Path(eval_probe_test["metrics"]["cm_png"]).exists()


def test_adaptive_report_pruning_and_val_only_selection(tmp_path: Path) -> None:
    res_ae = tmp_path / "res_ae_only"
    runs_ae = res_ae / "runs"
    runs_ae.mkdir(parents=True)

    # 1. ConvAE-only runs: Table 1.2 must omit Beta, VAL KL, VAL -ELBO (b=1)
    ae_rec = {
        "run_id": "m1_ae_d128",
        "task": "ae",
        "model_type": "conv_ae",
        "selection_metric": "val_mse",
        "selection_mode": "min",
        "config": {"model": {"type": "conv_ae", "latent_dim": 128}, "train": {"noise_std": 0.0}},
        "val_metrics": {"val_mse": 0.0123, "active_units": 96, "latent_dim": 128},
        "total_train_time_sec": 12.5,
        "peak_gpu_mem_mb": 256.0,
    }
    (runs_ae / "m1_ae_d128.json").write_text(json.dumps(ae_rec), encoding="utf-8")

    rep_ae = generate_report(res_ae)
    t12_headers_ae = rep_ae["table_1_2_columns"]
    assert "VAL MSE" in t12_headers_ae
    assert "Active Units" in t12_headers_ae
    assert "Beta" not in t12_headers_ae
    assert "VAL KL" not in t12_headers_ae
    assert "VAL -ELBO (b=1)" not in t12_headers_ae

    # 2. Mixed ConvAE + mock ConvVAE + classifiers (adversarial TEST-vs-VAL + Ceiling test)
    res_mix = tmp_path / "res_mixed"
    runs_mix = res_mix / "runs"
    runs_mix.mkdir(parents=True)

    vae_rec = {
        "run_id": "m1_vae_b1",
        "task": "vae",
        "model_type": "conv_vae",
        "selection_metric": "val_neg_elbo_beta1",
        "selection_mode": "min",
        "config": {"model": {"type": "conv_vae", "latent_dim": 128, "beta": 1.0}},
        "val_metrics": {
            "val_mse": 0.0150,
            "val_kl": 0.42,
            "val_neg_elbo_beta1": 0.435,
            "active_units": 64,
            "latent_dim": 128,
        },
        "total_train_time_sec": 14.0,
        "peak_gpu_mem_mb": 280.0,
    }
    (runs_mix / "m1_ae_d128.json").write_text(json.dumps(ae_rec), encoding="utf-8")
    (runs_mix / "m1_vae_b1.json").write_text(json.dumps(vae_rec), encoding="utf-8")

    cm = np.eye(10, dtype=np.int64).tolist()
    # Model A has HIGHER val_macro_f1 (0.85 vs 0.78), LOWER test_top1_acc (0.80 vs 0.90)
    cls_a = {
        "run_id": "probe_linear_t01",
        "suite_id": "probe_linear",
        "task": "probe",
        "model_type": "linear_probe",
        "split_regime": "100pct",
        "is_ceiling": False,
        "val_metrics": {"val_top1_acc": 0.84, "val_macro_f1": 0.85, "val_loss": 0.40},
        "test_metrics": {"test_top1_acc": 0.80, "test_macro_f1": 0.79, "confusion_matrix": cm},
        "num_params": 1290,
        "total_train_time_sec": 1.2,
    }
    cls_b = {
        "run_id": "ae_finetune_t01",
        "suite_id": "ae_finetune",
        "task": "classifier",
        "model_type": "encoder_classifier",
        "split_regime": "100pct",
        "is_ceiling": False,
        "val_metrics": {"val_top1_acc": 0.79, "val_macro_f1": 0.78, "val_loss": 0.50},
        "test_metrics": {"test_top1_acc": 0.90, "test_macro_f1": 0.89, "confusion_matrix": cm},
        "num_params": 50000,
        "total_train_time_sec": 8.0,
    }
    cls_ceil = {
        "run_id": "resnet18_ceiling_t01",
        "suite_id": "resnet18_ceiling",
        "task": "classifier",
        "model_type": "resnet18",
        "split_regime": "100pct",
        "is_ceiling": True,
        "val_metrics": {"val_top1_acc": 0.96, "val_macro_f1": 0.96, "val_loss": 0.15},
        "test_metrics": {"test_top1_acc": 0.95, "test_macro_f1": 0.95, "confusion_matrix": cm},
        "num_params": 11000000,
        "total_train_time_sec": 15.0,
    }
    for r in (cls_a, cls_b, cls_ceil):
        (runs_mix / f"{r['run_id']}.json").write_text(json.dumps(r), encoding="utf-8")

    # Also 10% repeats for pairwise comparison
    for idx, seed in enumerate((47, 147, 247)):
        for suite, base_f1 in (("probe_linear", 0.75), ("ae_finetune", 0.65)):
            rep_r = {
                "run_id": f"{suite}_10pct_seed{seed}",
                "suite_id": suite,
                "task": "probe" if "probe" in suite else "classifier",
                "model_type": "linear_probe" if "probe" in suite else "encoder_classifier",
                "split_regime": "10pct",
                "is_ceiling": False,
                "val_metrics": {"val_top1_acc": base_f1, "val_macro_f1": base_f1 + 0.01 * idx},
                "test_metrics": {"test_top1_acc": base_f1, "test_macro_f1": base_f1 + 0.01 * idx},
                "num_params": 1290,
                "total_train_time_sec": 1.0,
            }
            (runs_mix / f"{rep_r['run_id']}.json").write_text(json.dumps(rep_r), encoding="utf-8")

    rep_mix = generate_report(res_mix)
    assert "Beta" in rep_mix["table_1_2_columns"]
    assert "VAL KL" in rep_mix["table_1_2_columns"]
    assert "VAL -ELBO (b=1)" in rep_mix["table_1_2_columns"]

    # Check mixed missing-cell formatting ("—") for ConvAE row in Table 1.2
    with Path(rep_mix["table_1_2_csv"]).open("r", encoding="utf-8", newline="") as f:
        t12_rows = list(csv.DictReader(f))
    ae_row = next(r for r in t12_rows if r["Run ID"] == "m1_ae_d128")
    assert ae_row["VAL KL"] == "—"
    assert ae_row["Beta"] == "—"

    # Best fair classifier MUST be chosen strictly by val_macro_f1 (probe_linear, NOT ae_finetune or ceiling)
    assert rep_mix["best_fair_classifier"] == "probe_linear"
    assert Path(rep_mix["table_1_1_csv"]).exists()
    assert Path(rep_mix["table_1_3_csv"]).exists()
    assert Path(rep_mix["table_1_4_csv"]).exists()
    assert Path(rep_mix["cm_txt"]).exists()
    assert Path(rep_mix["cm_png"]).exists()
    assert Path(rep_mix["report_md"]).exists()
    assert "val_macro_f1" in rep_mix["comparisons"]

    # Direct build_adaptive_table sanity check
    cols, _ = build_adaptive_table([ae_rec], TABLE_1_2_SPEC)
    assert all(c.key not in ("model.beta", "val_kl") for c in cols)


def test_cli_dry_run_and_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = cli_main(["run", "configs/m1_ae_d128.yaml", "--dry-run", "-o", "model.latent_dim=64"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["dry_run"] is True
    assert out1["run_id"].startswith("m1_ae_d128__ov_")

    rc2 = cli_main(["sweep", "configs/sweeps/m1_ae_sweep.yaml", "--dry-run"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert len(out2["runs"]) == 4

    rc3 = cli_main(["status", "--results-root", str(tmp_path / "empty_res"), "--json"])
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3 == []
