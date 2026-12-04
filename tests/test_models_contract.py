"""Phase 2 tests: model contract, block purity, EncoderClassifier isolation, StandardizedProbe, and metrics."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from madgan.data.latents import LatentScaler
from madgan.metrics import (
    ActiveUnitsMetric,
    ClassificationMetrics,
    ReconstructionMSEMetric,
    format_tb_tag,
)
from madgan.models import (
    ConvAE,
    ConvDecoder,
    ConvEncoder,
    EncoderClassifier,
    GAPHead,
    LinearProbe,
    MadGanBlock,
    MadGanModule,
    MLPProbe,
    ResNet18Classifier,
    StandardizedProbe,
)
from tests.contract import check_model_contract


def test_import_madgan_all_phase2_zero_yaml_reads():
    code = (
        "import builtins; "
        "reads = []; "
        "real_open = builtins.open; "
        "builtins.open = lambda f, *a, **kw: (reads.append(str(f)), real_open(f, *a, **kw))[1]; "
        "import madgan; "
        "yaml_reads = [p for p in reads if 'base.yaml' in p or 'defaults.yaml' in p]; "
        "assert yaml_reads == [], f'Unexpected YAML reads on import: {yaml_reads}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd="/tmp", check=True)


def test_madgan_block_purity():
    enc = ConvEncoder(channels=(8, 16, 32, 64))
    dec = ConvDecoder(latent_dim=32, channels=(64, 32, 16, 8))
    head = GAPHead(in_channels=64, num_classes=10)
    for block in (enc, dec, head):
        assert isinstance(block, MadGanBlock)
        assert not isinstance(block, MadGanModule)
        assert not hasattr(block, "fit")
        assert not hasattr(block, "evaluate")


@pytest.mark.parametrize("head_type", ["gap", "flatten", "latent"])
def test_check_model_contract_encoder_classifier(head_type: str, tmp_path: Path):
    enc = ConvEncoder(channels=(8, 16, 32, 64))
    clf = EncoderClassifier(
        enc,
        num_classes=10,
        head_type=head_type,
        dropout=0.0,
        latent_dim=32 if head_type == "latent" else None,
    )
    batch = (torch.rand(4, 3, 64, 64), torch.tensor([0, 1, 2, 3], dtype=torch.long))
    check_model_contract(clf, batch, tmp_path)


def test_check_model_contract_convae_and_resnet18(tmp_path: Path):
    enc = ConvEncoder(channels=(8, 16, 32, 64))
    dec = ConvDecoder(latent_dim=32, channels=(64, 32, 16, 8))
    ae = ConvAE(encoder=enc, decoder=dec, latent_dim=32)
    check_model_contract(ae, torch.rand(4, 3, 64, 64), tmp_path)

    for stem in ("standard", "small_64"):
        rn = ResNet18Classifier(stem_mode=stem, dropout=0.0, num_classes=10, pretrained=False)
        batch = (torch.rand(2, 3, 64, 64), torch.tensor([0, 1], dtype=torch.long))
        check_model_contract(rn, batch, tmp_path)


def test_check_model_contract_probes_and_standardized_probe(tmp_path: Path):
    batch = (torch.randn(6, 16), torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long))
    lin = LinearProbe(latent_dim=16, num_classes=10)
    mlp = MLPProbe(latent_dim=16, hidden_dim=32, dropout=0.0, num_classes=10)
    check_model_contract(lin, batch, tmp_path)
    check_model_contract(mlp, batch, tmp_path)

    scaler = LatentScaler().fit(np.random.RandomState(47).randn(20, 16).astype(np.float32) * 2.0 + 3.0)
    std_probe = StandardizedProbe.from_scaler(LinearProbe(latent_dim=16, num_classes=10), scaler)
    check_model_contract(std_probe, batch, tmp_path)

    # Self-contained portability check without external scaler or npz files.
    ckpt_path = tmp_path / "std_probe.pt"
    std_probe.save_checkpoint(ckpt_path)
    reloaded = MadGanModule.load_checkpoint(ckpt_path)
    std_probe.eval()
    reloaded.eval()
    z_test = torch.randn(5, 16)
    with torch.no_grad():
        assert torch.equal(std_probe(z_test), reloaded(z_test))


def test_encoder_classifier_deep_copy_share_and_freeze_semantics():
    enc = ConvEncoder(channels=(8, 16, 32, 64))
    orig_w = enc.net[0].net[0].weight.detach().clone()

    # 1. Default share_encoder=False isolates ae.encoder weights during training.
    clf_iso = EncoderClassifier(enc, head_type="gap", freeze_encoder=False)
    x = torch.rand(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    opt = torch.optim.SGD(clf_iso.parameters(), lr=0.1)
    opt.zero_grad()
    torch.nn.functional.cross_entropy(clf_iso(x), y).backward()
    opt.step()
    assert torch.equal(enc.net[0].net[0].weight, orig_w)

    # 2. Copying a frozen encoder with freeze_encoder=False unfreezes the copy without touching source.
    for p in enc.parameters():
        p.requires_grad = False
    clf_unfrozen_copy = EncoderClassifier(enc, head_type="gap", freeze_encoder=False, share_encoder=False)
    assert all(p.requires_grad for p in clf_unfrozen_copy.encoder.parameters())
    assert all(not p.requires_grad for p in enc.parameters())

    # 3. share_encoder=True + freeze_encoder=False leaves caller requires_grad untouched.
    clf_shared_preserve = EncoderClassifier(enc, head_type="gap", freeze_encoder=False, share_encoder=True)
    assert clf_shared_preserve.encoder is enc
    assert all(not p.requires_grad for p in enc.parameters())

    # 4. Frozen encoder params are excluded from parameter_groups().
    clf_frozen = EncoderClassifier(enc, head_type="gap", freeze_encoder=True)
    groups = clf_frozen.parameter_groups(base_lr=1e-3, backbone_lr_scale=0.3)
    assert len(groups) == 1
    assert groups[0]["lr"] == 1e-3
    assert all(p.requires_grad for g in groups for p in g["params"])

    # 5. BaseClassifier.predict / predict_proba preserve eval/train state.
    clf_frozen.train()
    probs = clf_frozen.predict_proba(x)
    preds = clf_frozen.predict(x)
    assert probs.shape == (4, 10)
    assert preds.shape == (4,)
    assert clf_frozen.training is True


def test_stateful_metrics_and_tb_tag_formatting():
    mse_m = ReconstructionMSEMetric(key="val_mse")
    x1 = torch.zeros(2, 3, 4, 4)
    x2 = torch.ones(2, 3, 4, 4)
    mse_m.update(x1, x2)
    assert pytest.approx(mse_m.compute()["val_mse"], rel=1e-6) == 1.0
    mse_m.reset()

    act_m = ActiveUnitsMetric(var_threshold=0.01)
    lat = torch.zeros(10, 4)
    lat[:, 0] = torch.linspace(-1.0, 1.0, 10)
    act_m.update(lat)
    act_res = act_m.compute()
    assert act_res["active_units"] == 1
    assert act_res["latent_dim"] == 4

    cls_m = ClassificationMetrics(num_classes=4)
    logits = torch.eye(4) * 5.0
    targets = torch.tensor([0, 1, 2, 3])
    cls_m.update(logits, targets)
    cls_res = cls_m.compute()
    assert cls_res["val_top1_acc"] == 1.0
    assert cls_res["val_macro_f1"] == 1.0

    assert format_tb_tag("val_mse") == "loss/val_mse"
    assert format_tb_tag("val_macro_f1") == "val/macro_f1"
    assert format_tb_tag("custom_metric") == "custom/metric"
