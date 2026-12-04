"""Tests for DisplayTable, rich RunResult plotting, preview_reconstructions, describe, and show_sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import madgan as mg
from madgan.core.display import DisplayTable, RichText
from madgan.core.types import RunResult
from madgan.experiments.describe import (
    _build_sweep_curves_figure,
    _build_sweep_recon_figure,
)


def _make_synthetic_dm() -> mg.ImageNet10DataModule:
    rng = np.random.RandomState(47)
    images = rng.randint(0, 255, size=(40, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), 4)
    npz_dict = {
        "images": images,
        "labels": labels,
        "train_idx": np.array([c * 4 + i for c in range(10) for i in (0, 1)], dtype=np.int64),
        "val_idx": np.array([c * 4 + 2 for c in range(10)], dtype=np.int64),
        "test_idx": np.array([c * 4 + 3 for c in range(10)], dtype=np.int64),
        "train_10pct_idx": np.array([c * 4 for c in range(10)], dtype=np.int64),
    }
    return mg.ImageNet10DataModule(npz_dict, batch_size=8, num_workers=0).setup()


def test_display_table_list_compat_and_formats() -> None:
    tbl = DisplayTable(
        [{"run_id": "<ae>", "val_mse": 0.012345}],
        columns=[("run_id", "Run ID"), ("val_mse", "VAL MSE")],
        title="Summary <1>",
        footnote="Done",
    )
    assert isinstance(tbl, list)
    assert len(tbl) == 1
    assert json.loads(json.dumps(tbl)) == [{"run_id": "<ae>", "val_mse": 0.012345}]

    html_out = tbl._repr_html_()
    assert "<table" in html_out
    assert "&lt;ae&gt;" in html_out
    assert "Summary &lt;1&gt;" in html_out

    md_out = tbl.to_markdown()
    assert "| Run ID | VAL MSE |" in md_out
    assert "VAL MSE" in str(tbl)


def test_run_result_repr_and_plot(tmp_path: Path) -> None:
    dm = _make_synthetic_dm()
    ae = mg.ConvAE(
        encoder=mg.ConvEncoder(channels=(8, 16, 32, 64)),
        decoder=mg.ConvDecoder(latent_dim=16, channels=(64, 32, 16, 8)),
        latent_dim=16,
    )
    res = ae.fit(dm, max_epochs=2)
    assert isinstance(res, RunResult)
    assert "<table" in res._repr_html_()
    assert "val_mse" in str(res)

    out_png = tmp_path / "curves.png"
    fig = res.plot(save_path=out_png, show=False)
    assert fig is not None
    assert len(fig.axes) == 2  # Loss + Active Units panel
    assert out_png.exists() and out_png.stat().st_size > 0
    plt.close(fig)

    empty_res = RunResult(run_id="empty", status="completed")
    with pytest.raises(ValueError, match="no recorded history"):
        empty_res.plot(show=False)


def test_preview_reconstructions_grid_and_test_guard(tmp_path: Path) -> None:
    dm = _make_synthetic_dm()
    ae = mg.ConvAE(
        encoder=mg.ConvEncoder(channels=(8, 16, 32, 64)),
        decoder=mg.ConvDecoder(latent_dim=16, channels=(64, 32, 16, 8)),
        latent_dim=16,
    )
    ae.train()
    save_png = tmp_path / "recon_preview.png"
    fig = ae.preview_reconstructions(dm, split="val", save_path=save_png, show=False)
    assert ae.training is True
    assert len(fig.axes) == 20  # 2 rows x 10 classes
    assert save_png.exists() and save_png.stat().st_size > 0
    plt.close(fig)

    fig_mg = mg.preview_reconstructions(ae, dm, split="train", seed=47, show=False)
    assert len(fig_mg.axes) == 20
    plt.close(fig_mg)

    with pytest.raises(PermissionError, match="allow_test=True"):
        ae.preview_reconstructions(dm, split="test", show=False)

    fig_test = ae.preview_reconstructions(dm, split="test", allow_test=True, show=False)
    assert len(fig_test.axes) == 20
    plt.close(fig_test)


def test_describe_sweep_run_overrides_and_live_status(tmp_path: Path) -> None:
    tbl_sweep = mg.describe("configs/sweeps/m1_ae_sweep.yaml")
    assert isinstance(tbl_sweep, DisplayTable)
    assert len(tbl_sweep) == 4
    assert [r["run_id"] for r in tbl_sweep] == [
        "m1_ae_d128",
        "m1_ae_d32",
        "m1_ae_d512",
        "m1_ae_d128_denoise",
    ]
    assert "beta" not in tbl_sweep[0] or tbl_sweep[0]["beta"] is None
    assert "Beta" not in tbl_sweep._repr_html_()

    tbl_ov = mg.describe(
        "configs/sweeps/m1_ae_sweep.yaml",
        only=["m1_ae_d128"],
        overrides={"train.epochs": 5, "model.latent_dim": 64},
        results_root=tmp_path / "res",
    )
    assert len(tbl_ov) == 1
    assert tbl_ov[0]["run_id"].startswith("m1_ae_d128__ov_")
    assert tbl_ov[0]["latent_dim"] == 64
    assert tbl_ov[0]["budget"] == "5 epochs"
    assert tbl_ov[0]["status"] == "pending"

    tbl_cls = mg.describe("configs/m1_cls_finetune.yaml")
    assert isinstance(tbl_cls, DisplayTable)
    assert len(tbl_cls.subtables) == 1
    assert len(tbl_cls.subtables[0]) == 8  # 8 trials


def test_status_and_show_sweep_display_table(tmp_path: Path) -> None:
    res_root = tmp_path / "res"
    dm = _make_synthetic_dm()

    mg.run(
        "configs/m1_ae_d128.yaml",
        overrides={"run_id": "ae_show_1", "train.epochs": 1, "train.batch_size": 8, "train.num_workers": 0},
        data=dm,
        results_root=res_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
    )
    st = mg.status(results_root=res_root)
    assert isinstance(st, list)
    assert isinstance(st, DisplayTable)
    assert st[0]["status"] == "completed"
    assert "<table" in st._repr_html_()

    summary = {
        "sweep_id": "demo_sweep",
        "selection_metric": "val_mse",
        "num_runs": 1,
        "total_runs": 1,
        "is_partial": False,
        "runs": [
            {
                "run_id": "ae_show_1",
                "latent_dim": 128,
                "best_val_mse": 0.025,
                "val_metrics": {"val_mse": 0.025, "active_units": 90, "latent_dim": 128},
                "inference_ms_per_img": 0.12,
                "total_train_time_sec": 1.5,
                "peak_gpu_mem_mb": 120.0,
            }
        ],
        "winner": {"run_id": "ae_show_1", "best_checkpoint_sha256": "abc123def456"},
    }
    tbl = mg.show_sweep(summary, results_root=res_root, show_images=False)
    assert isinstance(tbl, DisplayTable)
    assert tbl[0]["winner"] == "★"
    html_tbl = tbl._repr_html_()
    assert "★" in html_tbl
    assert "0.02500" in html_tbl
    assert "0.120" in html_tbl
    assert "120.0" in html_tbl
    assert "rgba(46,160,67,0.14)" in html_tbl


def test_model_summary_and_datamodule_describe_html(tmp_path: Path) -> None:
    ae = mg.ConvAE(
        encoder=mg.ConvEncoder(channels=(32, 64, 128, 256)),
        decoder=mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32)),
        latent_dim=128,
    )
    summary = ae.summary(input_size=(3, 64, 64))
    assert isinstance(summary, RichText)
    assert not isinstance(summary, str)
    assert "ConvAE Summary" in summary
    assert "Total params:" in summary
    assert "Total params:" in str(summary)
    html_out = summary._repr_html_()
    assert "<table" in html_out
    assert "encoder" in html_out
    assert "decoder" in html_out
    assert "fc_z" in html_out
    assert "2,429,955" in html_out

    unloaded = mg.ImageNet10DataModule(tmp_path / "missing.npz")
    unloaded_tbl = unloaded.describe()
    assert isinstance(unloaded_tbl, DisplayTable)
    assert "not loaded" in unloaded._repr_html_()

    dm = _make_synthetic_dm()
    dm_tbl = mg.describe(dm)
    assert isinstance(dm_tbl, DisplayTable)
    dm_html = dm._repr_html_()
    assert "<table" in dm_html
    assert "TRAIN=20 | TRAIN_10%=10 | VAL=10 | TEST=10 (locked)" in dm_html


def test_interrupted_progress_in_status_and_describe(tmp_path: Path) -> None:
    import torch

    res_root = tmp_path / "res"
    d512_dir = res_root / "artifacts" / "m1_ae_d512"
    d512_dir.mkdir(parents=True)
    torch.save(
        {
            "train_state": {
                "epoch": 18,
                "global_step": 1620,
                "monitor_name": "val_mse",
                "best_metric": 0.00812,
            },
            "extra": {"task": "ae", "model_type": "conv_ae"},
        },
        d512_dir / "last.pt",
    )

    d32_dir = res_root / "artifacts" / "m1_ae_d32"
    d32_dir.mkdir(parents=True)
    (d32_dir / "history.csv").write_text(
        "epoch,global_step,train_mse,val_clean_mse\n"
        "1,10,0.05,0.04\n"
        "12,120,0.02,0.0195\n",
        encoding="utf-8",
    )

    st = mg.status(results_root=res_root)
    by_id = {r["run_id"]: r for r in st}
    assert by_id["m1_ae_d512"]["status"] == "interrupted"
    assert by_id["m1_ae_d512"]["epoch"] == 18
    assert by_id["m1_ae_d512"]["global_step"] == 1620
    assert by_id["m1_ae_d32"]["status"] == "interrupted"
    assert by_id["m1_ae_d32"]["epoch"] == 12
    assert by_id["m1_ae_d32"]["best_metric_value"] == pytest.approx(0.0195)

    sweep_tbl = mg.describe("configs/sweeps/m1_ae_sweep.yaml", results_root=res_root)
    sw_by_id = {r["run_id"]: r for r in sweep_tbl}
    assert sw_by_id["m1_ae_d512"]["progress"] == "ep 18/40 (step 1620)"
    assert sw_by_id["m1_ae_d32"]["progress"] == "ep 12/40 (step 120)"
    assert sw_by_id["m1_ae_d128"]["progress"] == "0/40 ep"
    assert "Progress" in sweep_tbl._repr_html_()


def test_show_sweep_unified_curves_and_recon_figures(tmp_path: Path) -> None:
    from PIL import Image

    res_root = tmp_path / "res"
    run1_dir = res_root / "artifacts" / "m1_ae_d128"
    run2_dir = res_root / "artifacts" / "m1_ae_d512"
    run1_dir.mkdir(parents=True)
    run2_dir.mkdir(parents=True)

    (run1_dir / "history.csv").write_text(
        "epoch,train_mse,val_clean_mse\n1,0.05,0.04\n2,0.03,0.025\n",
        encoding="utf-8",
    )
    (run2_dir / "history.csv").write_text(
        "epoch,train_loss,val_mse\n1,0.04,0.03\n2,0.02,0.007\n",
        encoding="utf-8",
    )

    grid = Image.new("RGB", (684, 140), color=(255, 255, 255))
    grid.save(run1_dir / "recon_grid.png")
    grid.save(run2_dir / "recon_grid.png")

    runs = [
        {
            "run_id": "m1_ae_d128",
            "val_metrics": {"val_mse": 0.025},
            "recon_grid_rel_path": "artifacts/m1_ae_d128/recon_grid.png",
        },
        {
            "run_id": "m1_ae_d512",
            "val_metrics": {"val_mse": 0.007},
            "recon_grid_rel_path": "artifacts/m1_ae_d512/recon_grid.png",
        },
    ]

    fig_curves = _build_sweep_curves_figure(runs, res_root, "val_mse", "m1_ae_d512")
    assert fig_curves is not None
    assert len(fig_curves.axes) == 2
    plt.close(fig_curves)

    fig_recon = _build_sweep_recon_figure(runs, res_root, "val_mse", "m1_ae_d512")
    assert fig_recon is not None
    assert len(fig_recon.axes) == 3  # Original + 2 runs
    plt.close(fig_recon)


def test_datamodule_describe_per_class_and_lazy_preprocessing_cli() -> None:
    import subprocess
    import sys

    dm = _make_synthetic_dm()
    tbl = dm.describe(per_class=True)
    assert isinstance(tbl, DisplayTable)
    assert len(tbl.subtables) == 1
    sub = tbl.subtables[0]
    assert sub.title == "Per-Class Split Counts"
    assert len(sub) == 11  # 10 classes + TOTAL
    assert sub[0]["train"] == 2
    assert sub[0]["val"] == 1
    assert sub[0]["test"] == 1
    assert sub[0]["train_10pct"] == 1
    assert sub[0]["total"] == 4
    assert sub[-1]["class_name"] == "TOTAL"
    assert sub[-1]["train"] == 20
    assert sub[-1]["val"] == 10
    assert sub[-1]["test"] == 10
    assert sub[-1]["total"] == 40

    tbl_via_mg = mg.describe(dm, per_class=True)
    assert len(tbl_via_mg.subtables) == 1
    assert "Per-Class Split Counts" in tbl_via_mg._repr_html_()

    from madgan.data.preprocessing import build_subset, run_smoke_test, verify_dataset

    assert callable(build_subset) and callable(run_smoke_test) and callable(verify_dataset)

    proc = subprocess.run(
        [sys.executable, "-m", "madgan.data.preprocessing", "--smoke-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RuntimeWarning" not in proc.stderr
    assert "SMOKE TEST PASSED" in proc.stdout
