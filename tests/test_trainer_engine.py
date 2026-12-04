"""Phase 3 tests for unified Trainer, Checkpointer, Callbacks, MadGanModule.fit/evaluate, and multi-opt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from madgan.core.seed import set_seed
from madgan.core.types import StepOutput
from madgan.data import ImageNet10DataModule
from madgan.engine import (
    CheckpointCallback,
    EarlyStoppingCallback,
    LiveNotebookCallback,
    ReconGridArtifactCallback,
    RunRecordCallback,
    TensorBoardCallback,
    Trainer,
    get_run_paths,
    load_checkpoint,
)
from madgan.models import (
    ConvAE,
    ConvDecoder,
    ConvEncoder,
    EncoderClassifier,
    LinearProbe,
    MadGanModule,
)


def _make_synthetic_npz_dict(seed: int = 47) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    images = rng.randint(0, 255, size=(60, 64, 64, 3), dtype=np.uint8)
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


def _small_ae(latent_dim: int = 16) -> ConvAE:
    enc = ConvEncoder(channels=(8, 16, 32, 64))
    dec = ConvDecoder(latent_dim=latent_dim, channels=(64, 32, 16, 8))
    return ConvAE(encoder=enc, decoder=dec, latent_dim=latent_dim)


def test_in_memory_default_writes_nothing_and_none_sentinel_resolution(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dm = ImageNet10DataModule(_make_synthetic_npz_dict(), batch_size=20, seed=47, num_workers=0)

    ae = _small_ae()
    res_ae = ae.fit(dm, max_epochs=2, device="cpu")
    assert res_ae.status == "completed"
    assert res_ae.summary["epochs_completed"] == 2
    assert res_ae.checkpoint_path is None
    assert list(tmp_path.iterdir()) == []

    # Override AE with max_steps only (no epoch cap)
    res_ae_steps = ae.fit(dm, max_steps=3, device="cpu")
    assert res_ae_steps.summary["steps_completed"] == 3

    clf = EncoderClassifier(ae.encoder, head_type="gap", dropout=0.0)
    res_clf = clf.fit(dm, max_steps=4, eval_every_steps=2, device="cpu")
    assert res_clf.status == "completed"
    assert res_clf.summary["steps_completed"] == 4
    assert "val_macro_f1" in res_clf.metrics
    assert list(tmp_path.iterdir()) == []

    # Evaluate facade + TEST guard
    val_eval = ae.evaluate(dm, split="val", device="cpu")
    assert "val_mse" in val_eval and "active_units" in val_eval
    with pytest.raises(PermissionError, match="allow_test=True"):
        clf.evaluate(dm, split="test", device="cpu")
    test_eval = clf.evaluate(dm, split="test", allow_test=True, device="cpu")
    assert "test_macro_f1" in test_eval and "test_top1_acc" in test_eval


def test_ae_epoch_interrupt_resume_shuffle_parity_and_skip(tmp_path: Path):
    npz_data = _make_synthetic_npz_dict()

    def _run_sequence(res_root: Path, interrupt_at: int | None) -> tuple[list[list[float]], Any]:
        run_dir = res_root / "artifacts" / "ae_resume"
        observed_batches: list[list[float]] = []

        def _fit_once(stop_ep: int | None):
            set_seed(47)
            dm = ImageNet10DataModule(npz_data, batch_size=10, seed=47, num_workers=0)
            ae = _small_ae(latent_dim=16)
            orig_step = ae.training_step

            def _rec_step(batch, state):
                xb = batch[0]
                observed_batches.append([float(xb[i].mean().item()) for i in range(xb.shape[0])])
                return orig_step(batch, state)

            ae.training_step = _rec_step  # type: ignore[method-assign]
            cbs = [
                CheckpointCallback(
                    run_dir,
                    monitor="val_mse",
                    mode="min",
                    checkpoints_csv=res_root / "checkpoints.csv",
                    results_root=res_root,
                    run_id="ae_resume",
                    model_type="conv_ae",
                    seed=47,
                ),
                RunRecordCallback(
                    res_root / "runs",
                    run_id="ae_resume",
                    task="ae",
                    config={"model": {"type": "conv_ae"}, "seed": 47},
                    member="tester",
                    selection_metric="val_mse",
                    selection_mode="min",
                ),
                ReconGridArtifactCallback(
                    recon_every=2,
                    run_id="ae_resume",
                    output_dir=run_dir,
                    figures_dir=res_root / "figures",
                ),
            ]
            return Trainer(
                max_epochs=4,
                eval_every_epochs=1,
                callbacks=cbs,
                device="cpu",
                stop_after_epoch=stop_ep,
                seed=47,
            ).fit(ae, dm)

        if interrupt_at is not None:
            r1 = _fit_once(interrupt_at)
            assert r1.status == "interrupted"
            rpaths = get_run_paths(run_dir)
            assert rpaths["last_pt"].exists() and not rpaths["done_json"].exists()
            run_json = json.loads((res_root / "runs" / "ae_resume.json").read_text(encoding="utf-8"))
            assert run_json["status"] == "interrupted"

        r_final = _fit_once(None)
        return observed_batches, r_final

    unint_batches, unint_res = _run_sequence(tmp_path / "full", interrupt_at=None)
    resum_batches, resum_res = _run_sequence(tmp_path / "resumed", interrupt_at=2)

    assert len(unint_batches) == len(resum_batches) == 16  # 40 train / 10 * 4 epochs
    assert resum_batches[8:] == unint_batches[8:]
    assert resum_res.status == "completed"

    res_root = tmp_path / "resumed"
    ckpt = load_checkpoint(get_run_paths(res_root / "artifacts" / "ae_resume")["last_pt"])
    assert [row["epoch"] for row in ckpt["train_state"]["history"]] == [1, 2, 3, 4]
    assert (res_root / "checkpoints.csv").exists()
    assert (res_root / "figures" / "ae_resume_curves.png").exists()
    assert (res_root / "artifacts" / "ae_resume" / "recon_grid.png").exists()

    # Re-running skips cleanly via done.json
    set_seed(47)
    dm_skip = ImageNet10DataModule(npz_data, batch_size=10, seed=47, num_workers=0)
    skip_res = Trainer(
        max_epochs=4,
        callbacks=[CheckpointCallback(res_root / "artifacts" / "ae_resume", monitor="val_mse", mode="min")],
        device="cpu",
    ).fit(_small_ae(latent_dim=16), dm_skip)
    assert skip_res.status == "completed"
    assert skip_res.summary["best_val_mse"] == resum_res.summary["best_val_mse"]


def test_step_based_early_stopping_resume_and_100_vs_10_parity(tmp_path: Path):
    # 1. Step-based interrupt + EarlyStoppingCallback patience state persistence
    def _build_loaders(n_samples: int):
        x = torch.randn(n_samples, 8)
        y = torch.arange(n_samples, dtype=torch.long) % 10
        tr = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        va = DataLoader(TensorDataset(torch.randn(10, 8), torch.arange(10) % 10), batch_size=10)
        return {"train": tr, "val": va}

    def _run_const_val(tag: str, n_samples: int, stop_at: int | None = None, patience: int = 2) -> int:
        run_dir = tmp_path / tag
        set_seed(47)
        probe = LinearProbe(latent_dim=8, num_classes=10)
        loaders = _build_loaders(n_samples)
        trainer = Trainer(
            max_steps=100,
            eval_every_steps=5,
            callbacks=[
                EarlyStoppingCallback(monitor="val_loss", mode="min", patience_evals=patience, min_delta=1e-4),
                CheckpointCallback(run_dir, monitor="val_loss", mode="min", register_on_done=False),
            ],
            device="cpu",
            stop_after_steps=stop_at,
        )
        trainer._evaluate_val_loader = lambda m, l, s: {"val_loss": 1.0, "val_top1_acc": 0.5, "val_macro_f1": 0.5}  # type: ignore[method-assign]
        res = trainer.fit(probe, loaders)
        return int(res.history[-1]["global_step"])

    # Parity: 100 samples vs 10 samples both stop at exact step 15 (eval 1 improves inf->1.0; evals 2,3 no improve)
    assert _run_const_val("parity_100", 100) == 15
    assert _run_const_val("parity_10", 10) == 15

    # Interrupt at step 10 (after 1 no-improve eval), then resume -> must stop at step 15 (1 more no-improve eval)
    assert _run_const_val("es_resume", 100, stop_at=10, patience=2) == 10
    assert _run_const_val("es_resume", 100, stop_at=None, patience=2) == 15


def test_keyboard_interrupt_marks_interrupted_for_both_ae_and_cls(tmp_path: Path):
    dm = ImageNet10DataModule(_make_synthetic_npz_dict(), batch_size=16, num_workers=0)

    for name, model in [
        ("kb_ae", _small_ae()),
        ("kb_cls", EncoderClassifier(ConvEncoder(channels=(8, 16, 32, 64)), head_type="gap")),
    ]:
        def _kb(_batch, _state):
            raise KeyboardInterrupt()

        model.training_step = _kb  # type: ignore[method-assign]
        runs_dir = tmp_path / "runs"
        cbs = [
            RunRecordCallback(runs_dir, run_id=name, task=name, config={"seed": 47}, member="tester"),
        ]
        with pytest.raises(KeyboardInterrupt):
            Trainer(max_epochs=1, callbacks=cbs, device="cpu").fit(model, dm)

        rec = json.loads((runs_dir / f"{name}.json").read_text(encoding="utf-8"))
        assert rec["status"] == "interrupted"


def test_single_pass_recon_artifact_shared_by_live_and_tensorboard(tmp_path: Path):
    dm = ImageNet10DataModule(_make_synthetic_npz_dict(), batch_size=20, num_workers=0)
    ae = _small_ae(latent_dim=16)

    forward_calls = 0
    orig_forward = ae.forward

    def _counting_forward(x):
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(x)

    ae.forward = _counting_forward  # type: ignore[method-assign]

    class _DummyHandle:
        def __init__(self) -> None:
            self.updates = 0

        def update(self, _fig) -> None:
            self.updates += 1

    handle = _DummyHandle()
    live_cb = LiveNotebookCallback(display_fn=lambda _fig, display_id=True: handle, enabled=True, run_id="viz_ae")

    class _MockWriter:
        def __init__(self) -> None:
            self.scalars: list[tuple[str, float, int]] = []
            self.images: list[tuple[str, tuple[int, ...], int]] = []
            self.closed = False

        def add_scalar(self, tag: str, value: float, global_step: int) -> None:
            self.scalars.append((tag, float(value), int(global_step)))

        def add_image(self, tag: str, img_chw, global_step: int) -> None:
            self.images.append((tag, tuple(img_chw.shape), int(global_step)))

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    writer = _MockWriter()
    tb_cb = TensorBoardCallback(tmp_path / "tb", recon_every=2, writer=writer)
    recon_cb = ReconGridArtifactCallback(recon_every=2, run_id="viz_ae")

    Trainer(
        max_epochs=2,
        eval_every_epochs=1,
        callbacks=[recon_cb, live_cb, tb_cb],
        device="cpu",
    ).fit(ae, dm)

    # 40 train (2 batches/ep * 2 ep = 4) + 10 val (1 batch/ep * 2 ep = 2) + 2 recon snapshots (ep 1 & 2) = 8 calls total
    # Crucially, LiveNotebookCallback + TensorBoardCallback added ZERO extra forward passes!
    assert forward_calls == 8
    assert handle.updates == 1
    scalar_tags = {t for t, _, _ in writer.scalars}
    assert {"loss/train", "loss/val_mse", "latent/active_units"}.issubset(scalar_tags)
    assert len(writer.images) == 2
    assert writer.images[0][0] == "recon/val_10class"
    assert writer.closed is True


def test_multi_optimizer_manual_optimization_interrupt_and_resume(tmp_path: Path):
    class _DualOptDummy(MadGanModule):
        manual_optimization = True

        def __init__(self) -> None:
            super().__init__()
            self.g = nn.Linear(4, 4)
            self.d = nn.Linear(4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.d(self.g(x))

        def configure_optimizers(self):
            return {
                "g": torch.optim.Adam(self.g.parameters(), lr=1e-2),
                "d": torch.optim.Adam(self.d.parameters(), lr=1e-2),
            }

        def training_step(self, batch: Any, state: Any) -> StepOutput:
            xb, yb = batch
            opt_g = state.optimizers["g"]
            opt_d = state.optimizers["d"]

            opt_d.zero_grad(set_to_none=True)
            d_loss = nn.functional.mse_loss(self.d(self.g(xb).detach()), yb)
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            g_loss = nn.functional.mse_loss(self.d(self.g(xb)), yb)
            g_loss.backward()
            opt_g.step()

            return StepOutput(loss=g_loss.detach())

        def validation_step(self, batch: Any, state: Any) -> StepOutput:
            del state
            xb, yb = batch
            loss = nn.functional.mse_loss(self(xb), yb)
            return StepOutput(loss=loss)

    x = torch.randn(16, 4)
    y = torch.randn(16, 1)
    loaders = {
        "train": DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False),
        "val": DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False),
    }
    run_dir = tmp_path / "dual_opt"

    m1 = _DualOptDummy()
    r1 = Trainer(
        max_epochs=4,
        callbacks=[CheckpointCallback(run_dir, monitor="val_loss", mode="min", register_on_done=False)],
        stop_after_epoch=2,
        device="cpu",
    ).fit(m1, loaders)
    assert r1.status == "interrupted"

    ckpt = load_checkpoint(get_run_paths(run_dir)["last_pt"])
    assert set(ckpt["optimizers"].keys()) == {"g", "d"}

    m2 = _DualOptDummy()
    r2 = Trainer(
        max_epochs=4,
        callbacks=[CheckpointCallback(run_dir, monitor="val_loss", mode="min", register_on_done=False)],
        device="cpu",
    ).fit(m2, loaders)
    assert r2.status == "completed"
    assert [row["epoch"] for row in r2.history] == [1, 2, 3, 4]


def test_tensorboard_callback_logs_by_global_step_and_records_epoch(tmp_path: Path):
    dm = ImageNet10DataModule(_make_synthetic_npz_dict(), batch_size=8, seed=47, num_workers=0)
    ae = _small_ae(latent_dim=16)

    class _MockWriter:
        def __init__(self) -> None:
            self.scalars: list[tuple[str, float, int]] = []
            self.images: list[tuple[str, tuple[int, ...], int]] = []

        def add_scalar(self, tag: str, value: float, global_step: int) -> None:
            self.scalars.append((tag, float(value), int(global_step)))

        def add_image(self, tag: str, img_chw, global_step: int) -> None:
            self.images.append((tag, tuple(img_chw.shape), int(global_step)))

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    writer = _MockWriter()
    tb_cb = TensorBoardCallback(tmp_path / "tb_step", recon_every=1, writer=writer)
    recon_cb = ReconGridArtifactCallback(recon_every=1, run_id="step_ae")

    Trainer(
        max_steps=5,
        eval_every_steps=2,
        callbacks=[recon_cb, tb_cb],
        device="cpu",
    ).fit(ae, dm)

    val_steps = [step for tag, _val, step in writer.scalars if tag == "loss/val_mse"]
    ep_logs = [(step, val) for tag, val, step in writer.scalars if tag == "progress/epoch"]
    assert val_steps == [2, 4, 5]
    assert ep_logs == [(2, 1.0), (4, 1.0), (5, 1.0)]
    assert [step for _tag, _shape, step in writer.images] == [2]
