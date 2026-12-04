"""Contract tests for YAML configs, trial budgets, notebooks, analysis contracts, and sweep launcher."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import madgan as mg
from madgan.analysis import latent_analysis
from madgan.core.config import PROJECT_ROOT, get_classes, get_paths, load_base_config, load_config
from madgan.data.datamodule import ImageNet10DataModule
from madgan.models import BaseAutoencoder


def test_base_config_structure():
    base = load_base_config()
    classes = get_classes(base)
    assert len(classes) == 10
    assert [c[0] for c in classes] == list(range(10))
    assert base["dataset"]["image_size"] == 64
    assert base["protocol"]["max_trials_per_model"] == 8
    assert base["protocol"]["max_classifier_steps"] == 4000
    assert base["protocol"]["eval_every_steps"] == 100
    assert base["protocol"]["early_stopping_patience_evals"] == 7
    assert base["augmentation"]["random_crop_padding_mode"] == "reflect"

    paths = get_paths()
    assert paths["npz_path"].name == "imagenet10_64x64.npz"
    assert paths["checkpoints_csv"].name == "checkpoints.csv"


def test_all_experiment_configs_load_and_respect_trial_cap():
    configs_dir = PROJECT_ROOT / "configs"
    exp_files = sorted(p for p in configs_dir.glob("m1_*.yaml"))
    assert len(exp_files) == 15

    max_trials = int(load_base_config()["protocol"]["max_trials_per_model"])
    disallowed_global = {"kernel_size", "stride", "padding", "decoder_channels", "resize_method"}
    disallowed_exp_model = {"in_channels", "image_size", "num_classes"}

    base_raw = yaml.safe_load((configs_dir / "base.yaml").read_text(encoding="utf-8"))
    assert "resize_method" not in base_raw["dataset"]

    for path in exp_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        model_raw = raw.get("model", {})
        assert disallowed_global.isdisjoint(model_raw.keys()), f"Disallowed keys in {path.name}"
        assert disallowed_exp_model.isdisjoint(model_raw.keys()), f"Redundant base keys in {path.name}"

        cfg = load_config(path)
        assert cfg["run_id"]
        assert cfg["task"] in {"ae", "vae", "probe", "classifier"}
        if "trials" in cfg:
            assert 1 <= len(cfg["trials"]) <= max_trials


def test_all_sweep_yamls_and_dry_run():
    sweeps_dir = PROJECT_ROOT / "configs" / "sweeps"
    sweep_files = sorted(sweeps_dir.glob("*.yaml"))
    assert len(sweep_files) == 4

    for sweep_file in sweep_files:
        sweep = yaml.safe_load(sweep_file.read_text(encoding="utf-8"))
        assert sweep["entrypoint"] == "madgan.cli"
        for rel_cfg in sweep["runs"]:
            assert (PROJECT_ROOT / rel_cfg).exists(), f"Missing sweep config: {rel_cfg}"

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_study.py"),
            "--sweep",
            str(sweeps_dir / "m1_ae_sweep.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    run_ids = [r["run_id"] for r in payload["runs"]]
    assert run_ids == ["m1_ae_d128", "m1_ae_d32", "m1_ae_d512", "m1_ae_d128_denoise"]

    proc_vae = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_study.py"),
            "--sweep",
            str(sweeps_dir / "m1_vae_sweep.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    vae_payload = json.loads(proc_vae.stdout)
    assert vae_payload["dry_run"] is True
    assert [r["run_id"] for r in vae_payload["runs"]] == [
        "m1_vae_d128_b1_wu",
        "m1_vae_d32_b1_wu",
        "m1_vae_d512_b1_wu",
        "m1_vae_d128_b025_wu",
        "m1_vae_d128_b4_wu",
        "m1_vae_d128_b1_nowu",
    ]


def test_notebook_01_autoencoder_valid_json_and_imports():
    nb_path = PROJECT_ROOT / "notebooks" / "01_autoencoder.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    code_sources = [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    full_code = "\n".join(code_sources)
    assert "from src." not in full_code
    assert "import src." not in full_code
    assert "BRANCH" in full_code
    assert "pip" in full_code
    assert "autoreload" in full_code
    assert "configs/sweeps/m1_ae_sweep.yaml" in full_code

    for src in code_sources:
        cleaned = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
        )
        tree = ast.parse(cleaned)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("madgan"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), (
                        f"Missing {alias.name} in {node.module} referenced by 01_autoencoder.ipynb"
                    )
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "mg"
            ):
                assert hasattr(mg, node.attr), (
                    f"Missing madgan.{node.attr} referenced in 01_autoencoder.ipynb"
                )


def test_run_study_single_run_filter_and_standalone():
    script_path = str(PROJECT_ROOT / "scripts" / "run_study.py")

    # 1. Sweep + --run filters to only that config.
    filtered = subprocess.run(
        [
            sys.executable,
            script_path,
            "--sweep",
            "configs/sweeps/m1_ae_sweep.yaml",
            "--run",
            "m1_ae_d128",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    filtered_json = json.loads(filtered.stdout)
    assert [r["run_id"] for r in filtered_json["runs"]] == ["m1_ae_d128"]

    # 2. Standalone --run without --sweep resolves AE config via madgan.cli.
    standalone_ae = subprocess.run(
        [sys.executable, script_path, "--run", "m1_ae_d128", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    ae_json = json.loads(standalone_ae.stdout)
    assert ae_json["run_id"] == "m1_ae_d128"
    assert ae_json["task"] == "ae"

    # 3. Standalone --run with path resolves probe config via madgan.cli.
    standalone_cls = subprocess.run(
        [sys.executable, script_path, "--run", "configs/m1_probe_linear.yaml", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    cls_json = json.loads(standalone_cls.stdout)
    assert cls_json["run_id"] == "m1_probe_linear"
    assert cls_json["task"] == "probe"

    # 4. Invalid --run fails cleanly with non-zero exit code.
    bad = subprocess.run(
        [sys.executable, script_path, "--run", "nonexistent", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


def test_latent_analysis_typed_contracts(tmp_path: Path):
    import numpy as np

    dummy_ae = mg.ConvAE(
        encoder=mg.ConvEncoder(channels=(8, 16, 32, 64)),
        decoder=mg.ConvDecoder(latent_dim=16, channels=(64, 32, 16, 8)),
        latent_dim=16,
    )
    assert isinstance(dummy_ae, BaseAutoencoder)
    rng = np.random.RandomState(47)
    synth_npz = {
        "images": rng.randint(0, 255, size=(40, 64, 64, 3), dtype=np.uint8),
        "labels": np.repeat(np.arange(10, dtype=np.int64), 4),
        "train_idx": np.arange(0, 20, dtype=np.int64),
        "val_idx": np.arange(20, 30, dtype=np.int64),
        "test_idx": np.arange(30, 40, dtype=np.int64),
        "train_10pct_idx": np.arange(0, 10, dtype=np.int64),
    }
    dummy_dm = ImageNet10DataModule(synth_npz)

    with pytest.raises(PermissionError, match="split='val'"):
        latent_analysis.plot_class_examples(dummy_dm, tmp_path, split="test")
    with pytest.raises(PermissionError, match="split='val'"):
        latent_analysis.plot_latent_projection(dummy_ae, dummy_dm, tmp_path, split="test")
    with pytest.raises(PermissionError, match="split='val'"):
        latent_analysis.plot_latent_traversals(dummy_ae, dummy_dm, tmp_path, split="test")
    with pytest.raises(PermissionError, match="split='val'"):
        latent_analysis.plot_latent_interpolations(dummy_ae, dummy_dm, tmp_path, split="test")
    with pytest.raises(PermissionError, match="split='val'"):
        latent_analysis.analyze_class_overlap(dummy_ae, dummy_dm, tmp_path, split="test")

    examples_png = latent_analysis.plot_class_examples(dummy_dm, tmp_path, split="val")
    assert examples_png.name == "class_examples_val.png"
    assert examples_png.exists() and examples_png.stat().st_size > 0

    proj_png = latent_analysis.plot_latent_projection(
        dummy_ae, dummy_dm, tmp_path, method="pca", split="val", device="cpu"
    )
    assert proj_png.name == "latent_projection_pca_val.png"
    assert proj_png.exists() and proj_png.stat().st_size > 0

    trav_png = latent_analysis.plot_latent_traversals(
        dummy_ae, dummy_dm, tmp_path, top_k=4, num_steps=5, split="val", device="cpu"
    )
    assert trav_png.name == "latent_traversals_val.png"
    assert trav_png.exists() and trav_png.stat().st_size > 0

    interp_png = latent_analysis.plot_latent_interpolations(
        dummy_ae, dummy_dm, tmp_path, num_pairs=3, num_steps=5, split="val", device="cpu"
    )
    assert interp_png.name == "latent_interpolations_val.png"
    assert interp_png.exists() and interp_png.stat().st_size > 0

    overlap = latent_analysis.analyze_class_overlap(
        dummy_ae, dummy_dm, tmp_path, split="val", device="cpu"
    )
    assert Path(overlap["matrix_figure_path"]).stat().st_size > 0
    assert Path(overlap["examples_figure_path"]).stat().st_size > 0
    assert Path(overlap["summary_json_path"]).stat().st_size > 0
    assert overlap["num_samples"] == 10
    assert overlap["num_classes"] == 3

    ns = latent_analysis.parse_args(["--checkpoint", "best.pt"])
    assert ns.checkpoint == "best.pt"
    assert ns.split == "val"
