"""Unit and integration tests for the Milestone 1 Pretrained Reference (ResNet-18 on 64x64)."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.cli.evaluate import evaluate_checkpoint
from src.engine.cls_trainer import run_classifier_suite
from src.models.classifiers import ResNet18Classifier
from src.models.registry import build_model
from src.utils.checkpoint import lookup_checkpoint
from src.utils.config import PROJECT_ROOT, deep_merge, load_base_config, load_config


def test_resnet18_config_protocol_and_ceiling_flags():
    cfg = load_config(PROJECT_ROOT / "configs" / "m1_cls_resnet18.yaml")
    assert cfg["run_id"] == "m1_cls_resnet18"
    assert cfg["task"] == "classifier"
    assert cfg["dataset"]["image_size"] == 64
    assert cfg["model"]["type"] == "resnet18"
    assert cfg["model"]["pretrained"] is True
    assert cfg["train"]["augment_train"] is True
    assert cfg["train"]["run_10pct_repeats"] is False
    assert cfg["train"]["is_ceiling_test_only"] is True

    trials = cfg["trials"]
    assert len(trials) == 8
    assert len(trials) <= int(cfg["protocol"]["max_trials_per_model"])
    stems = [t["stem_mode"] for t in trials]
    assert stems.count("standard") == 4
    assert stems.count("small_64") == 4


@pytest.mark.parametrize("stem_mode", ["standard", "small_64"])
def test_resnet18_stem_modes_parameter_groups_and_provenance(stem_mode: str):
    model = build_model(
        {
            "type": "resnet18",
            "stem_mode": stem_mode,
            "dropout": 0.2,
            "pretrained": False,
            "input_size": 64,
        }
    )
    assert isinstance(model, ResNet18Classifier)
    assert model.input_size == 64

    # Internal ImageNet normalization buffers keep DataLoader uniform in [0, 1].
    assert torch.allclose(model.im_mean.view(-1), torch.tensor([0.485, 0.456, 0.406]))
    assert torch.allclose(model.im_std.view(-1), torch.tensor([0.229, 0.224, 0.225]))

    x = torch.rand(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)
    logits.sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    groups = model.parameter_groups(base_lr=1e-3, backbone_lr_scale=0.1)
    assert len(groups) == 2
    assert pytest.approx(groups[0]["lr"]) == 1e-4
    assert pytest.approx(groups[1]["lr"]) == 1e-3

    g0_ids = {id(p) for p in groups[0]["params"]}
    g1_ids = {id(p) for p in groups[1]["params"]}
    all_ids = {id(p) for p in model.parameters()}
    assert g0_ids.isdisjoint(g1_ids)
    assert (g0_ids | g1_ids) == all_ids

    conv1_id = id(model.backbone.conv1.weight)
    fc_ids = {id(p) for p in model.backbone.fc.parameters()}
    assert fc_ids.issubset(g1_ids)
    if stem_mode == "small_64":
        # Fresh 3x3 conv1 must receive base_lr, not scaled pretrained LR.
        assert conv1_id in g1_ids
    else:
        assert conv1_id in g0_ids

    prov = model.layer_provenance()
    assert prov["input_size"] == 64
    assert prov["stem_mode"] == stem_mode


def test_resnet18_suite_zero_test_leakage_and_sha256_evaluate(tmp_path: Path):
    rng = np.random.RandomState(47)
    images = rng.randint(0, 255, size=(60, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), 6)
    npz_data = {
        "images": images,
        "labels": labels,
        "train_idx": np.array([c * 6 + i for c in range(10) for i in range(4)], dtype=np.int64),
        "val_idx": np.array([c * 6 + 4 for c in range(10)], dtype=np.int64),
        "test_idx": np.array([c * 6 + 5 for c in range(10)], dtype=np.int64),
        "train_10pct_idx": np.array([c * 6 for c in range(10)], dtype=np.int64),
    }

    res_root = tmp_path / "results"
    cfg = deep_merge(
        load_base_config(),
        {
            "run_id": "m1_cls_resnet18",
            "task": "classifier",
            "seed": 47,
            "model": {"type": "resnet18", "pretrained": False},
            "loss": {"type": "cross_entropy"},
            "optimizer": {"type": "adamw"},
            "scheduler": {"type": "none"},
            "train": {
                "augment_train": True,
                "run_10pct_repeats": False,
                "is_ceiling_test_only": True,
                "max_steps": 4,
                "eval_every_steps": 2,
                "early_stopping_patience_evals": 5,
                "num_workers": 0,
            },
            "trials": [
                {
                    "trial_id": "rn_t01",
                    "stem_mode": "standard",
                    "lr": 1e-3,
                    "backbone_lr_scale": 0.1,
                    "weight_decay": 1e-4,
                    "dropout": 0.2,
                    "batch_size": 16,
                },
                {
                    "trial_id": "rn_t05",
                    "stem_mode": "small_64",
                    "lr": 1e-3,
                    "backbone_lr_scale": 0.2,
                    "weight_decay": 1e-4,
                    "dropout": 0.2,
                    "batch_size": 16,
                },
            ],
        },
    )

    report = run_classifier_suite(
        cfg,
        npz_data,
        results_root=res_root,
        member="jessicasamy",
        device=torch.device("cpu"),
    )
    assert report["num_trials"] == 2
    assert report["runs_10pct"] == []
    assert report["summary_10pct"] is None
    assert report["best_100pct"]["input_size"] == 64

    # Zero TEST leakage during tuning.
    for run_json in (res_root / "runs").glob("*.json"):
        rec = json.loads(run_json.read_text(encoding="utf-8"))
        assert rec["test_metrics"] is None
        assert rec["member"] == "jessicasamy"

    # Winning checkpoint registered with SHA-256 and reproducible via evaluate_checkpoint on TEST.
    ckpt_id = "m1_cls_resnet18_100pct_seed47"
    row = lookup_checkpoint(res_root / "checkpoints.csv", ckpt_id)
    assert row is not None
    assert row["sha256"]

    eval_out = evaluate_checkpoint(
        checkpoint=ckpt_id,
        split="test",
        results_root=res_root,
        verify_sha256=True,
        save_cm=True,
        update_run_record=True,
        npz_data=npz_data,
        device=torch.device("cpu"),
    )
    assert eval_out["sha256_verified"] is True
    assert eval_out["split"] == "test"
    assert "test_top1_acc" in eval_out["metrics"]
    assert "test_macro_f1" in eval_out["metrics"]
    assert Path(eval_out["metrics"]["cm_txt"]).exists()


def test_notebook_03_pretrained_reference_valid_json_and_imports():
    nb_path = PROJECT_ROOT / "notebooks" / "03_pretrained_reference.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    code_sources = [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    full_code = "\n".join(code_sources)
    assert "configs/m1_cls_resnet18.yaml" in full_code
    assert "verify_sha256" in full_code

    for src in code_sources:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), (
                        f"Missing {alias.name} in {node.module} referenced by 03_pretrained_reference.ipynb"
                    )

