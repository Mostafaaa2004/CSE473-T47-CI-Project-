# Resumable Convolutional Autoencoder trainer, grid generator, and interrupt/resume test.

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import BASE_TRAIN_SEED, IMAGE_CHANNELS, IMAGE_SIZE
from src.data.dataset import make_dataloaders
from src.models.autoencoder import (
    AE_DEFAULT_CONFIG,
    ConvAutoencoder,
    add_gaussian_noise,
    count_parameters,
)
from src.utils.checkpoint import (
    atomic_write_file,
    build_checkpoint_payload,
    check_run_status,
    get_run_paths,
    load_checkpoint,
    mark_run_done,
    save_epoch_state,
    update_peak_gpu_bytes,
)
from src.utils.seed import set_rng_state, set_seed

# PyTorch is always available on Colab; keep AE_RUN_SPECS and grid helpers testable anywhere.
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

# The 4 required Part A runs: identical epochs, batch size, optimizer, and learning rate.
AE_RUN_SPECS = [
    {
        "run_name": "ae_run1_lat128",
        "label": "Run 1: Start (d=128)",
        "latent_dim": 128,
        "noise_std": 0.0,
    },
    {
        "run_name": "ae_run2_lat32",
        "label": "Run 2: Smaller (d=32)",
        "latent_dim": 32,
        "noise_std": 0.0,
    },
    {
        "run_name": "ae_run3_lat512",
        "label": "Run 3: Bigger (d=512)",
        "latent_dim": 512,
        "noise_std": 0.0,
    },
    {
        "run_name": "ae_run4_lat128_denoise",
        "label": "Run 4: Denoising (d=128)",
        "latent_dim": 128,
        "noise_std": AE_DEFAULT_CONFIG["denoising_noise_std"],
    },
]


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to train or evaluate the autoencoder.")


def _stitch_recon_grid(orig_chw, recon_chw, pad=4):
    """Stitch N original images (top row) and N rebuilt images (bottom row) into one PIL image."""
    orig = np.asarray(orig_chw, dtype=np.float32)
    recon = np.asarray(recon_chw, dtype=np.float32)
    n_imgs, _, h, w = orig.shape

    # Convert float32 (N, 3, H, W) in [0, 1] back to uint8 (N, H, W, 3) in [0, 255].
    orig_hwc = np.clip(np.transpose(orig, (0, 2, 3, 1)) * 255.0, 0.0, 255.0).astype(np.uint8)
    recon_hwc = np.clip(np.transpose(recon, (0, 2, 3, 1)) * 255.0, 0.0, 255.0).astype(np.uint8)

    canvas_w = n_imgs * w + (n_imgs + 1) * pad
    canvas_h = 2 * h + 3 * pad
    # White background separates original and rebuilt thumbnails cleanly.
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    for idx in range(n_imgs):
        x0 = pad + idx * (w + pad)
        canvas[pad : pad + h, x0 : x0 + w] = orig_hwc[idx]
        y1 = 2 * pad + h
        canvas[y1 : y1 + h, x0 : x0 + w] = recon_hwc[idx]

    return Image.fromarray(canvas, mode="RGB")


def save_reconstruction_grid(model, val_loader, device, output_path, num_images=8):
    """Run one clean VAL batch and save an original-vs-rebuilt PNG grid atomically."""
    _require_torch()
    model.eval()
    imgs_batch, _ = next(iter(val_loader))
    imgs_batch = imgs_batch[:num_images].to(device)

    with torch.no_grad():
        recon_batch, _ = model(imgs_batch)

    grid_img = _stitch_recon_grid(
        imgs_batch.detach().cpu().numpy(),
        recon_batch.detach().cpu().numpy(),
        pad=4,
    )

    def _write_png(tmp_path):
        with tmp_path.open("wb") as f:
            grid_img.save(f, format="PNG")

    atomic_write_file(output_path, _write_png)
    return Path(output_path)


def evaluate_clean_mse(model, val_loader, device):
    """Compute exact sample-weighted MSE on CLEAN VAL images (never noisy)."""
    _require_torch()
    model.eval()
    criterion = nn.MSELoss(reduction="sum")
    total_se = 0.0
    total_elements = 0

    with torch.no_grad():
        for x_clean, _ in val_loader:
            x_clean = x_clean.to(device, non_blocking=True)
            x_hat, _ = model(x_clean)
            total_se += float(criterion(x_hat, x_clean).item())
            total_elements += int(x_clean.numel())

    return total_se / float(max(1, total_elements))


def train_autoencoder(
    npz_data,
    run_dir,
    run_name="ae_run",
    latent_dim=AE_DEFAULT_CONFIG["latent_dim"],
    noise_std=0.0,
    epochs=AE_DEFAULT_CONFIG["epochs"],
    batch_size=AE_DEFAULT_CONFIG["batch_size"],
    lr=AE_DEFAULT_CONFIG["lr"],
    seed=BASE_TRAIN_SEED,
    num_workers=2,
    stop_after_epoch=None,
):
    """Train or resume a ConvAutoencoder run with full Drive-safe checkpointing.

    If done.json already exists, skips training and returns the saved summary.
    If last.pt exists, resumes from the next epoch and accumulates time + peak GPU memory.
    """
    _require_torch()
    run_path = Path(run_dir)

    # 1. Skip immediately if this run already finished in an earlier Colab session.
    status, payload = check_run_status(run_path)
    if status == "done":
        print(f"[{run_name}] Already complete (done.json found). Skipping.")
        return payload

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Reset session-level peak tracker so update_peak_gpu_bytes tracks max cleanly.
        torch.cuda.reset_peak_memory_stats()

    # Seed before model initialization so fresh runs start deterministically.
    set_seed(seed)
    loaders = make_dataloaders(
        npz_data,
        batch_size=batch_size,
        label_mode="100pct",
        augment_train=False,
        seed=seed,
        num_workers=num_workers,
    )

    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    start_epoch = 1
    global_step = 0
    best_val_mse = float("inf")
    no_improve_epochs = 0
    history = []
    prev_time_sec = 0.0
    prev_peak_gpu_bytes = 0

    # 2. Resume state if last.pt exists from an interrupted Colab session.
    if status == "resume":
        ckpt = load_checkpoint(payload)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_mse = float(ckpt["best_val"])
        no_improve_epochs = int(ckpt["no_improve_epochs"])
        history = list(ckpt["history"])
        prev_time_sec = float(ckpt["total_train_time_sec"])
        prev_peak_gpu_bytes = int(ckpt["peak_gpu_mem_bytes"])
        # Restore Python, NumPy, PyTorch, and CUDA random generators from last.pt.
        set_rng_state(ckpt.get("rng_state"))
        print(f"[{run_name}] Resuming from epoch {start_epoch}/{epochs} (best_val={best_val_mse:.6f})")
    else:
        print(f"[{run_name}] Starting fresh: latent_dim={latent_dim}, noise_std={noise_std}, epochs={epochs}, device={device}")

    session_start = time.perf_counter()

    # 3. Epoch loop (saves last.pt + history.csv atomically at the end of every epoch).
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_se_sum = 0.0
        train_elems = 0

        for x_clean, _ in loaders["train"]:
            x_clean = x_clean.to(device, non_blocking=True)
            # For Run 4 (Denoising AE), corrupt ONLY the input; target remains x_clean.
            x_in = add_gaussian_noise(x_clean, noise_std=noise_std) if noise_std > 0.0 else x_clean

            optimizer.zero_grad(set_to_none=True)
            x_hat, _ = model(x_in)
            loss = criterion(x_hat, x_clean)
            loss.backward()
            optimizer.step()

            batch_elems = int(x_clean.numel())
            train_se_sum += float(loss.item()) * batch_elems
            train_elems += batch_elems
            global_step += 1

        train_mse = train_se_sum / float(max(1, train_elems))
        # Always evaluate VAL on clean inputs so all 4 runs compare fairly.
        val_mse = evaluate_clean_mse(model, loaders["val"], device)

        total_time_sec = prev_time_sec + (time.perf_counter() - session_start)
        peak_gpu_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes)

        is_best = val_mse < best_val_mse
        if is_best:
            best_val_mse = val_mse
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_mse": round(train_mse, 6),
                "val_mse": round(val_mse, 6),
                "best_val_mse": round(best_val_mse, 6),
                "elapsed_sec": round(total_time_sec, 2),
                "peak_gpu_mb": round(peak_gpu_bytes / (1024.0 * 1024.0), 2),
            }
        )

        ckpt_payload = build_checkpoint_payload(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val=best_val_mse,
            no_improve_epochs=no_improve_epochs,
            history=history,
            total_train_time_sec=total_time_sec,
            peak_gpu_mem_bytes=peak_gpu_bytes,
            extra={"run_name": run_name, "latent_dim": latent_dim, "noise_std": noise_std},
        )
        save_epoch_state(run_path, ckpt_payload, is_best=is_best)

        print(
            f"[{run_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_mse={train_mse:.6f} | val_mse={val_mse:.6f} | "
            f"best={best_val_mse:.6f} | time={total_time_sec:.1f}s"
        )

        # Optional hook used by our interrupt/resume test to simulate a crash mid-run.
        if stop_after_epoch is not None and epoch >= int(stop_after_epoch):
            print(f"[{run_name}] Simulated interrupt after epoch {epoch} (done.json NOT written).")
            return {"status": "interrupted", "epoch": epoch, "best_val_mse": best_val_mse}

    # 4. Run finished: reload best weights for the final reconstruction image grid.
    run_paths = get_run_paths(run_path)
    if run_paths["best_pt"].exists():
        best_ckpt = load_checkpoint(run_paths["best_pt"])
        model.load_state_dict(best_ckpt["model_state_dict"])

    grid_path = run_path / "recon_grid.png"
    save_reconstruction_grid(model, loaders["val"], device, grid_path, num_images=8)

    final_time_sec = prev_time_sec + (time.perf_counter() - session_start)
    final_peak_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes)

    summary = {
        "run_name": run_name,
        "latent_dim": int(latent_dim),
        "noise_std": float(noise_std),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "encoder_params": int(count_parameters(model.encoder)),
        "total_params": int(count_parameters(model)),
        "best_val_mse": float(best_val_mse),
        "total_train_time_sec": round(final_time_sec, 2),
        "peak_gpu_mem_bytes": int(final_peak_bytes),
        "peak_gpu_mem_mb": round(final_peak_bytes / (1024.0 * 1024.0), 2),
        "best_pt": str(run_paths["best_pt"]),
        "recon_grid": str(grid_path),
    }
    mark_run_done(run_path, summary)
    print(f"[{run_name}] DONE | best_val_mse={best_val_mse:.6f} | time={final_time_sec:.1f}s")
    return summary


def run_all_ae_experiments(
    npz_data,
    results_root,
    epochs=AE_DEFAULT_CONFIG["epochs"],
    batch_size=AE_DEFAULT_CONFIG["batch_size"],
    lr=AE_DEFAULT_CONFIG["lr"],
    seed=BASE_TRAIN_SEED,
    num_workers=2,
):
    """Run (or resume) all 4 Part A autoencoder runs and pick the winner on clean VAL MSE."""
    results_dir = Path(results_root)
    summaries = []

    for spec in AE_RUN_SPECS:
        run_dir = results_dir / spec["run_name"]
        summary = train_autoencoder(
            npz_data=npz_data,
            run_dir=run_dir,
            run_name=spec["run_name"],
            latent_dim=spec["latent_dim"],
            noise_std=spec["noise_std"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            num_workers=num_workers,
        )
        summaries.append(summary)

    # Save shared summary CSV and JSON into results/ so teammates read the same numbers.
    csv_path = results_dir / "ae_summary.csv"
    fieldnames = [
        "run_name",
        "latent_dim",
        "noise_std",
        "epochs",
        "encoder_params",
        "total_params",
        "best_val_mse",
        "total_train_time_sec",
        "peak_gpu_mem_mb",
        "best_pt",
        "recon_grid",
    ]

    def _write_csv(tmp_path):
        with tmp_path.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summaries:
                writer.writerow({k: row[k] for k in fieldnames})

    atomic_write_file(csv_path, _write_csv)

    winner = min(summaries, key=lambda r: r["best_val_mse"])
    report = {"winner": winner, "runs": summaries}
    atomic_write_file(
        results_dir / "ae_summary.json",
        lambda tmp: tmp.write_text(json.dumps(report, indent=2), encoding="ascii"),
    )

    print("\n=== PART A AUTOENCODER COMPARISON (CLEAN VAL MSE) ===")
    print(f"{'Run Name':<26} {'Latent':>6} {'Noise':>6} {'VAL MSE':>10} {'Time(s)':>9} {'PeakGPU(MB)':>12}")
    print("-" * 74)
    for row in summaries:
        print(
            f"{row['run_name']:<26} {row['latent_dim']:>6} {row['noise_std']:>6.2f} "
            f"{row['best_val_mse']:>10.6f} {row['total_train_time_sec']:>9.2f} {row['peak_gpu_mem_mb']:>12.2f}"
        )
    print("-" * 74)
    print(f"Winner selected on lowest clean VAL MSE: {winner['run_name']} (val_mse={winner['best_val_mse']:.6f})")
    return report


def run_interrupt_resume_test(test_root=None):
    """Mandatory test: start a 4-epoch run, interrupt after epoch 2, resume from epoch 3."""
    _require_torch()
    created_tmp = test_root is None
    root = Path(tempfile.mkdtemp(prefix="ci_ae_resume_")) if created_tmp else Path(test_root)
    try:
        rng = np.random.RandomState(47)
        fake_npz = {
            "images": rng.randint(0, 255, size=(64, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=np.uint8),
            "labels": np.arange(64, dtype=np.int64) % 10,
            "train_idx": np.arange(0, 48, dtype=np.int64),
            "val_idx": np.arange(48, 56, dtype=np.int64),
            "test_idx": np.arange(56, 64, dtype=np.int64),
            "train_10pct_idx": np.arange(0, 10, dtype=np.int64),
        }
        run_dir = root / "resume_smoke_run"

        # Step 1: Run epochs 1..2, then interrupt.
        res1 = train_autoencoder(
            fake_npz, run_dir, run_name="resume_test",
            latent_dim=32, epochs=4, batch_size=16, num_workers=0, stop_after_epoch=2,
        )
        assert res1["status"] == "interrupted" and res1["epoch"] == 2
        paths = get_run_paths(run_dir)
        assert paths["last_pt"].exists() and not paths["done_json"].exists()

        # Step 2: Resume the SAME folder -> must continue at epoch 3 and finish at epoch 4.
        res2 = train_autoencoder(
            fake_npz, run_dir, run_name="resume_test",
            latent_dim=32, epochs=4, batch_size=16, num_workers=0, stop_after_epoch=None,
        )
        assert paths["done_json"].exists() and (run_dir / "recon_grid.png").exists()
        ckpt = load_checkpoint(paths["last_pt"])
        assert [row["epoch"] for row in ckpt["history"]] == [1, 2, 3, 4]

        # Step 3: Calling a 3rd time must skip immediately via done.json.
        res3 = train_autoencoder(
            fake_npz, run_dir, run_name="resume_test",
            latent_dim=32, epochs=4, batch_size=16, num_workers=0,
        )
        assert res3["best_val_mse"] == res2["best_val_mse"]
        print("INTERRUPT-AND-RESUME TEST PASSED (epochs [1, 2] -> resumed [3, 4] -> skipped on done.json)")
        return res2
    finally:
        if created_tmp:
            shutil.rmtree(root, ignore_errors=True)
