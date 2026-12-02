"""Contract tests for YAML configs, trial budgets, and OS-agnostic sweep launcher."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from src.utils.config import PROJECT_ROOT, get_classes, get_paths, load_base_config, load_config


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
    assert len(exp_files) == 9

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
        assert cfg["task"] in {"ae", "probe", "classifier"}
        if "trials" in cfg:
            assert 1 <= len(cfg["trials"]) <= max_trials


def test_all_sweep_yamls_and_dry_run():
    sweeps_dir = PROJECT_ROOT / "configs" / "sweeps"
    sweep_files = sorted(sweeps_dir.glob("*.yaml"))
    assert len(sweep_files) == 3

    for sweep_file in sweep_files:
        sweep = yaml.safe_load(sweep_file.read_text(encoding="utf-8"))
        assert sweep["entrypoint"] in {"src.cli.train_ae", "src.cli.train_cls"}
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
    for ae_cfg in ("m1_ae_d128.yaml", "m1_ae_d32.yaml", "m1_ae_d512.yaml", "m1_ae_d128_denoise.yaml"):
        assert ae_cfg in proc.stdout


def test_notebook_01_autoencoder_valid_json_and_imports():
    nb_path = PROJECT_ROOT / "notebooks" / "01_autoencoder.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    code_sources = [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    full_code = "\n".join(code_sources)
    assert "src.trainers" not in full_code
    assert "from src.config" not in full_code
    assert "configs/sweeps/m1_ae_sweep.yaml" in full_code

    for src in code_sources:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), (
                        f"Missing {alias.name} in {node.module} referenced by 01_autoencoder.ipynb"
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
    assert "configs/m1_ae_d128.yaml" in filtered.stdout
    for other in ("m1_ae_d32.yaml", "m1_ae_d512.yaml", "m1_ae_d128_denoise.yaml"):
        assert other not in filtered.stdout

    # 2. Standalone --run without --sweep resolves AE config and train_ae entrypoint.
    standalone_ae = subprocess.run(
        [sys.executable, script_path, "--run", "m1_ae_d128", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "src.cli.train_ae" in standalone_ae.stdout
    assert "configs/m1_ae_d128.yaml" in standalone_ae.stdout

    # 3. Standalone --run with path resolves probe config and train_cls entrypoint.
    standalone_cls = subprocess.run(
        [sys.executable, script_path, "--run", "configs/m1_probe_linear.yaml", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "src.cli.train_cls" in standalone_cls.stdout
    assert "configs/m1_probe_linear.yaml" in standalone_cls.stdout

    # 4. Invalid --run fails cleanly with non-zero exit code.
    bad = subprocess.run(
        [sys.executable, script_path, "--run", "nonexistent", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
