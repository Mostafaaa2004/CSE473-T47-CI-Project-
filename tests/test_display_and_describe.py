"""Tests for DisplayTable, rich RunResult plotting, preview_reconstructions, describe, and show_sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import madgan as mg
from madgan.core.display import DisplayTable
from madgan.core.types import RunResult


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
    assert "★" in tbl._repr_html_()
