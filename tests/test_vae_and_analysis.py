"""Comprehensive tests for ConvVAE, VAELoss, KLWarmupCallback, VAE sweeps, and VAL-only latent analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import madgan as mg
from madgan.analysis import latent_analysis
from madgan.core.serialization import clone
from madgan.core.types import LatentOutput
from madgan.data.datamodule import ImageNet10DataModule
from madgan.engine.callbacks.kl_warmup import KLWarmupCallback
from madgan.engine.trainer import Trainer
from madgan.experiments.report import generate_report
from madgan.experiments.study import extract_and_cache_latents
from madgan.models.base import BaseAutoencoder, MadGanModule
from madgan.models.classifiers import EncoderClassifier
from madgan.models.decoder import ConvDecoder
from madgan.models.encoder import ConvEncoder
from madgan.models.vae import ConvVAE
from tests.contract import check_model_contract


def _make_synth_dm(
    tmp_path: Path,
    *,
    num_train: int = 20,
    num_val: int = 20,
    num_test: int = 10,
    batch_size: int = 8,
    save_npz: bool = False,
) -> tuple[ImageNet10DataModule, Path | None]:
    rng = np.random.RandomState(47)
    total = num_train + num_val + num_test
    labels = np.concatenate(
        [
            np.arange(num_train) % 10,
            np.arange(num_val) % 10,
            np.arange(num_test) % 10,
        ]
    ).astype(np.int64)
    images = rng.randint(0, 255, size=(total, 64, 64, 3), dtype=np.uint8)
    npz_dict: dict[str, np.ndarray] = {
        "images": images,
        "labels": labels,
        "train_idx": np.arange(0, num_train, dtype=np.int64),
        "val_idx": np.arange(num_train, num_train + num_val, dtype=np.int64),
        "test_idx": np.arange(num_train + num_val, total, dtype=np.int64),
        "train_10pct_idx": np.arange(0, min(10, num_train), dtype=np.int64),
    }
    npz_path: Path | None = None
    if save_npz:
        npz_path = tmp_path / "synth_imagenet10.npz"
        np.savez(npz_path, **npz_dict)
        dm = ImageNet10DataModule(
            npz_path, batch_size=batch_size, seed=47, num_workers=0, cache=False
        ).setup()
    else:
        dm = ImageNet10DataModule(
            npz_dict, batch_size=batch_size, seed=47, num_workers=0, cache=False
        ).setup()
    return dm, npz_path


def _make_tiny_vae(
    *,
    latent_dim: int = 16,
    beta: float = 1.0,
    kl_warmup_epochs: int = 0,
    recon_type: str = "mse",
) -> ConvVAE:
    return ConvVAE(
        encoder=ConvEncoder(channels=(8, 16, 32, 64)),
        decoder=ConvDecoder(latent_dim=latent_dim, channels=(64, 32, 16, 8)),
        latent_dim=latent_dim,
        beta=beta,
        kl_warmup_epochs=kl_warmup_epochs,
        recon_type=recon_type,
    )


def test_conv_vae_contract_clone_checkpoint_and_sample(tmp_path: Path) -> None:
    vae = _make_tiny_vae(latent_dim=16, beta=1.5, kl_warmup_epochs=5)
    check_model_contract(vae, torch.rand(4, 3, 64, 64), tmp_path)

    cloned = clone(vae)
    assert isinstance(cloned, ConvVAE)
    assert cloned.latent_dim == 16
    assert cloned.beta == 1.5
    assert cloned.kl_warmup_epochs == 5

    ckpt_path = tmp_path / "vae.pt"
    vae.save_checkpoint(ckpt_path)
    reloaded = BaseAutoencoder.load_checkpoint(ckpt_path, map_location="cpu")
    assert isinstance(reloaded, ConvVAE)
    assert reloaded.latent_dim == 16

    x = torch.rand(3, 3, 64, 64)
    vae.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(vae.extract_features(x), reloaded.extract_features(x))
        assert torch.allclose(vae.encode(x).z, vae.encode(x).mu)

    vae.train()
    samples = vae.sample(5, device="cpu")
    assert vae.training is True
    assert samples.shape == (5, 3, 64, 64)
    assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0


def test_vae_loss_math_and_free_bits() -> None:
    targets = torch.full((2, 3, 4, 4), 0.25)
    x_recon = torch.full((2, 3, 4, 4), 0.75)
    mu_zero = torch.zeros((2, 8))
    logvar_zero = torch.zeros((2, 8))
    out_zero_kl = LatentOutput(z=mu_zero, mu=mu_zero, logvar=logvar_zero, x_recon=x_recon)

    loss_fn = mg.VAELoss(beta=2.0, recon_type="mse")
    res = loss_fn(out_zero_kl, targets)
    expected_mse_sum = 0.25 * (3 * 4 * 4)  # (0.75 - 0.25)^2 = 0.25 per coordinate
    assert math.isclose(float(res["recon_loss"]), expected_mse_sum, rel_tol=1e-5)
    assert math.isclose(float(res["kl_loss"]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(res["loss"]), expected_mse_sum, rel_tol=1e-5)
    assert math.isclose(float(res["neg_elbo_beta1"]), expected_mse_sum, rel_tol=1e-5)

    # Non-zero KL: mu=1, logvar=0 -> kl_per_dim = 0.5 -> sum over 8 dims = 4.0
    mu_one = torch.ones((2, 8))
    out_kl = LatentOutput(z=mu_one, mu=mu_one, logvar=logvar_zero, x_recon=x_recon)
    res_b3 = loss_fn(out_kl, targets, beta=3.0)
    assert math.isclose(float(res_b3["kl_loss"]), 4.0, rel_tol=1e-5)
    assert math.isclose(float(res_b3["loss"]), expected_mse_sum + 3.0 * 4.0, rel_tol=1e-5)
    assert math.isclose(float(res_b3["neg_elbo_beta1"]), expected_mse_sum + 4.0, rel_tol=1e-5)
    assert math.isclose(float(res_b3["effective_beta"]), 3.0, rel_tol=1e-6)

    # Free bits: floor of 1.0 nat per dim over 8 dims raises opt KL to 8.0 while logging true KL=0
    fb_fn = mg.VAELoss(beta=1.0, recon_type="mse", free_bits=1.0)
    res_fb = fb_fn(out_zero_kl, targets)
    assert math.isclose(float(res_fb["kl_loss"]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(res_fb["loss"]), expected_mse_sum + 8.0, rel_tol=1e-5)

    # BCE mode produces finite scalar terms
    bce_fn = mg.VAELoss(beta=0.5, recon_type="bce")
    res_bce = bce_fn(out_kl, targets)
    assert torch.isfinite(res_bce["loss"]) and float(res_bce["recon_loss"]) > 0.0


def test_kl_warmup_callback_and_trainer_resume_parity(tmp_path: Path) -> None:
    dm, _ = _make_synth_dm(tmp_path, batch_size=10, save_npz=False)
    cb = KLWarmupCallback(target_beta=2.0, warmup_epochs=4)
    assert [cb.compute_beta(ep) for ep in (1, 2, 3, 4, 5)] == [0.5, 1.0, 1.5, 2.0, 2.0]

    # Full uninterrupted 4-epoch reference run
    torch.manual_seed(47)
    vae_full = _make_tiny_vae(latent_dim=8, beta=2.0, kl_warmup_epochs=4)
    run_full_dir = tmp_path / "run_full"
    res_full = Trainer(
        max_epochs=4,
        eval_every_epochs=1,
        loss={"type": "vae_elbo", "beta": 2.0, "recon_type": "mse"},
        callbacks=[KLWarmupCallback(target_beta=2.0, warmup_epochs=4)],
        run_dir=run_full_dir,
        device="cpu",
        seed=47,
    ).fit(vae_full, dm)

    assert len(res_full.history) == 4
    betas_hist = [row["effective_beta"] for row in res_full.history]
    assert betas_hist == pytest.approx([0.5, 1.0, 1.5, 2.0], abs=1e-6)
    for row in res_full.history:
        assert "train_recon_loss" in row
        assert "train_kl" in row
        assert "val_kl" in row
        assert "val_neg_elbo_beta1" in row
        assert "val_mse" in row

    done_payload = json.loads((run_full_dir / "done.json").read_text(encoding="utf-8"))
    for key in ("val_kl", "val_neg_elbo_beta1", "val_recon_loss", "beta", "kl_warmup_epochs"):
        assert key in done_payload

    # Interrupted at epoch 2, then resumed cleanly to epoch 4
    torch.manual_seed(47)
    vae_resumed = _make_tiny_vae(latent_dim=8, beta=2.0, kl_warmup_epochs=4)
    run_res_dir = tmp_path / "run_resumed"
    interrupted = Trainer(
        max_epochs=4,
        eval_every_epochs=1,
        stop_after_epoch=2,
        loss={"type": "vae_elbo", "beta": 2.0, "recon_type": "mse"},
        callbacks=[KLWarmupCallback(target_beta=2.0, warmup_epochs=4)],
        run_dir=run_res_dir,
        device="cpu",
        seed=47,
    ).fit(vae_resumed, dm)
    assert interrupted.status == "interrupted"

    resumed_final = Trainer(
        max_epochs=4,
        eval_every_epochs=1,
        loss={"type": "vae_elbo", "beta": 2.0, "recon_type": "mse"},
        callbacks=[KLWarmupCallback(target_beta=2.0, warmup_epochs=4)],
        run_dir=run_res_dir,
        device="cpu",
        seed=47,
    ).fit(_make_tiny_vae(latent_dim=8, beta=2.0, kl_warmup_epochs=4), dm)

    assert resumed_final.status == "completed"
    assert [r["effective_beta"] for r in resumed_final.history] == pytest.approx([0.5, 1.0, 1.5, 2.0], abs=1e-6)
    assert math.isclose(
        float(resumed_final.history[-1]["val_neg_elbo_beta1"]),
        float(res_full.history[-1]["val_neg_elbo_beta1"]),
        rel_tol=1e-5,
    )


def test_vae_transfer_to_classifiers_and_latent_cache(tmp_path: Path) -> None:
    dm, _ = _make_synth_dm(tmp_path, num_train=12, num_val=10, num_test=6, batch_size=6)
    vae = _make_tiny_vae(latent_dim=16, beta=1.0)
    vae_ckpt = tmp_path / "conv_vae_best.pt"
    vae.save_checkpoint(vae_ckpt)

    clf_gap = EncoderClassifier(
        ConvEncoder(channels=(8, 16, 32, 64)),
        head_type="gap",
        freeze_encoder=True,
    )
    clf_gap.load_encoder_from(vae_ckpt)
    for p1, p2 in zip(clf_gap.encoder.parameters(), vae.encoder.parameters()):
        assert torch.allclose(p1, p2)

    clf_lat = EncoderClassifier(
        ConvEncoder(channels=(8, 16, 32, 64)),
        head_type="latent",
        latent_dim=16,
        freeze_encoder=False,
    )
    clf_lat.load_encoder_from(vae_ckpt)
    assert clf_lat.fc_z is not None
    assert torch.allclose(clf_lat.fc_z.weight, vae.fc_mu.weight)
    assert torch.allclose(clf_lat.fc_z.bias, vae.fc_mu.bias)

    cache_path = tmp_path / "vae_latents.npz"
    extract_and_cache_latents(vae_ckpt, dm, cache_path, batch_size=6, device="cpu")
    loaded = np.load(cache_path)
    assert int(np.asarray(loaded["latent_dim"]).item()) == 16
    assert loaded["z_val"].shape == (10, 16)
    assert loaded["y_val"].shape == (10,)


def test_vae_mini_sweep_describe_plot_show_sweep_and_report(tmp_path: Path) -> None:
    dm, _ = _make_synth_dm(tmp_path, num_train=16, num_val=10, num_test=10, batch_size=8)
    results_root = tmp_path / "results"
    sweep_spec: dict[str, Any] = {
        "sweep_id": "m1_vae_mini_sweep",
        "entrypoint": "madgan.cli",
        "runs": ["configs/m1_vae_d128_b1_wu.yaml", "configs/m1_vae_d32_b1_wu.yaml"],
        "selection": {
            "metric": "val_neg_elbo_beta1",
            "allowed_metrics": ["val_neg_elbo_beta1", "val_mse"],
            "manual_run_id": None,
        },
    }

    pre_tbl = mg.describe(sweep_spec, results_root=results_root)
    assert "KL Warmup" in str(pre_tbl)

    report = mg.run_study(
        sweep_spec,
        overrides={
            "model.encoder_channels": [8, 16, 32, 64],
            "train.epochs": 2,
            "train.batch_size": 8,
            "train.kl_warmup_epochs": 1,
            "train.num_workers": 0,
        },
        partial=False,
        results_root=results_root,
        device="cpu",
        live_plot=False,
        enable_tensorboard=False,
        verbose=False,
        data=dm,
        recon_every=1,
    )

    assert report["selection_metric"] == "val_neg_elbo_beta1"
    assert report["num_runs"] == 2
    assert report["winner"] is not None

    # show_sweep renders Beta / Warmup / VAL -ELBO (b=1) / VAL KL columns cleanly
    sweep_tbl = mg.show_sweep(report, results_root=results_root, show_images=False)
    sweep_str = str(sweep_tbl)
    assert "Beta" in sweep_str
    assert "VAL -ELBO (b=1)" in sweep_str
    assert "VAL KL" in sweep_str

    # RunResult.plot() emits 3 panels: ELBO, KL Divergence, Active Latent Units (%)
    winner_id = report["winner"]["run_id"]
    hist_rows: list[dict[str, Any]] = []
    import csv

    with (results_root / "artifacts" / winner_id / "history.csv").open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            hist_rows.append({k: float(v) for k, v in raw.items() if v != ""})
    rr = mg.RunResult(
        run_id=winner_id,
        status="completed",
        metrics={"latent_dim": report["runs"][0]["latent_dim"]},
        history=hist_rows,
    )
    fig = rr.plot(show=False)
    assert len(fig.axes) == 3
    import matplotlib.pyplot as plt

    plt.close(fig)

    # Adaptive report renders VAE columns automatically
    rep = generate_report(results_root)
    headers = rep["table_1_2_columns"]
    assert "Beta" in headers
    assert "VAL KL" in headers
    assert "VAL -ELBO (b=1)" in headers


@pytest.mark.parametrize("model_kind", ["conv_ae", "conv_vae"])
def test_latent_analysis_full_suite_and_cli(model_kind: str, tmp_path: Path) -> None:
    dm, npz_path = _make_synth_dm(
        tmp_path, num_train=20, num_val=20, num_test=10, batch_size=8, save_npz=True
    )
    if model_kind == "conv_ae":
        model: BaseAutoencoder = mg.ConvAE(
            encoder=ConvEncoder(channels=(8, 16, 32, 64)),
            decoder=ConvDecoder(latent_dim=12, channels=(64, 32, 16, 8)),
            latent_dim=12,
        )
    else:
        model = _make_tiny_vae(latent_dim=12, beta=1.0)

    out_dir = tmp_path / f"analysis_{model_kind}"

    # PermissionError guards for non-val splits
    for bad_split in ("test", "train"):
        with pytest.raises(PermissionError, match="split='val'"):
            latent_analysis.plot_class_examples(dm, out_dir, split=bad_split)
        with pytest.raises(PermissionError, match="split='val'"):
            latent_analysis.plot_latent_projection(model, dm, out_dir, split=bad_split)
        with pytest.raises(PermissionError, match="split='val'"):
            latent_analysis.plot_latent_traversals(model, dm, out_dir, split=bad_split)
        with pytest.raises(PermissionError, match="split='val'"):
            latent_analysis.plot_latent_interpolations(model, dm, out_dir, split=bad_split)
        with pytest.raises(PermissionError, match="split='val'"):
            latent_analysis.analyze_class_overlap(model, dm, out_dir, split=bad_split)

    p_ex = latent_analysis.plot_class_examples(dm, out_dir, split="val")
    p_tsne = latent_analysis.plot_latent_projection(
        model, dm, out_dir, method="tsne", split="val", device="cpu"
    )
    p_pca = latent_analysis.plot_latent_projection(
        model, dm, out_dir, method="pca", split="val", device="cpu"
    )
    p_trav = latent_analysis.plot_latent_traversals(
        model, dm, out_dir, top_k=4, num_steps=5, split="val", device="cpu"
    )
    p_interp = latent_analysis.plot_latent_interpolations(
        model, dm, out_dir, num_pairs=3, num_steps=5, split="val", device="cpu"
    )
    overlap = latent_analysis.analyze_class_overlap(
        model, dm, out_dir, split="val", device="cpu", top_pairs=2
    )

    for fig_p in (
        p_ex,
        p_tsne,
        p_pca,
        p_trav,
        p_interp,
        Path(overlap["matrix_figure_path"]),
        Path(overlap["examples_figure_path"]),
        Path(overlap["summary_json_path"]),
    ):
        assert fig_p.exists() and fig_p.stat().st_size > 0

    assert overlap["split"] == "val"
    assert overlap["num_samples"] == 20
    assert overlap["num_classes"] == 10
    assert 0.0 <= overlap["loo_1nn_accuracy"] <= 1.0
    assert len(overlap["overlapping_pairs"]) == 10 * 9 // 2

    # End-to-end CLI entrypoint test
    ckpt_path = tmp_path / f"{model_kind}.pt"
    model.save_checkpoint(ckpt_path)
    cli_out = tmp_path / f"cli_{model_kind}"
    latent_analysis.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--data",
            str(npz_path),
            "--output-dir",
            str(cli_out),
            "--method",
            "pca",
            "--top-k",
            "3",
            "--num-pairs",
            "2",
            "--num-steps",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert (cli_out / "class_examples_val.png").exists()
    assert (cli_out / "latent_projection_pca_val.png").exists()
    assert (cli_out / "latent_traversals_val.png").exists()
    assert (cli_out / "latent_interpolations_val.png").exists()
    assert (cli_out / "class_overlap_matrix_val.png").exists()
    assert (cli_out / "class_overlap_examples_val.png").exists()
    assert (cli_out / "class_overlap_summary_val.json").exists()
