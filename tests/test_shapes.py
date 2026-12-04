"""Architecture, tensor-shape, gradient-flow, and factory contract tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from madgan.core.types import LatentOutput
from madgan.engine.checkpoint import save_checkpoint
from madgan.losses import AELoss, build_loss
from madgan.models import (
    BaseAutoencoder,
    ConvAE,
    ConvDecoder,
    ConvEncoder,
    EncoderClassifier,
    LinearProbe,
    MLPProbe,
    ResNet18Classifier,
    build_model,
)
from madgan.optim import build_optimizer, build_scheduler


def _assert_all_grads_finite_and_nonzero(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
            assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


@pytest.mark.parametrize("latent_dim", [32, 128, 512])
def test_conv_ae_shapes_contract_and_backward(latent_dim: int):
    model = build_model(
        {
            "type": "conv_ae",
            "in_channels": 3,
            "image_size": 64,
            "encoder_channels": [32, 64, 128, 256],
            "decoder_channels": [256, 128, 64, 32],
            "latent_dim": latent_dim,
        }
    )
    assert isinstance(model, BaseAutoencoder)
    assert isinstance(model, ConvAE)

    x = torch.rand(4, 3, 64, 64)
    out = model(x)
    assert isinstance(out, LatentOutput)
    assert out.x_recon.shape == (4, 3, 64, 64)
    assert out.z.shape == (4, latent_dim)
    assert out.mu is None and out.logvar is None
    assert (out.x_recon >= 0.0).all() and (out.x_recon <= 1.0).all()
    assert torch.allclose(model.extract_features(x), out.z)

    loss_fn = build_loss({"type": "ae_mse"})
    assert isinstance(loss_fn, AELoss)
    loss_dict = loss_fn(out, x)
    assert set(loss_dict.keys()) == {"loss", "recon_loss"}
    loss_dict["loss"].backward()
    _assert_all_grads_finite_and_nonzero(model)


def test_conv_decoder_uses_batchnorm2d_after_unflatten():
    dec = ConvDecoder(latent_dim=128)
    proj_layers = list(dec.proj)
    assert isinstance(proj_layers[0], nn.Linear)
    assert proj_layers[0].bias is None
    assert isinstance(proj_layers[1], nn.Unflatten)
    assert isinstance(proj_layers[2], nn.BatchNorm2d)
    assert sum(p.numel() for p in proj_layers[2].parameters()) == 512


@pytest.mark.parametrize("head_type", ["gap", "flatten", "latent"])
def test_encoder_classifier_head_variants_and_freezing(head_type: str):
    cfg = {
        "type": "encoder_classifier",
        "head_type": head_type,
        "latent_dim": 128,
        "dropout": 0.0,
        "num_classes": 10,
    }
    clf = build_model(cfg)
    assert isinstance(clf, EncoderClassifier)

    x = torch.rand(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    logits = clf(x)
    assert logits.shape == (4, 10)

    loss_fn = build_loss({"type": "cross_entropy"})
    loss = loss_fn(logits, y)["loss"]
    loss.backward()
    _assert_all_grads_finite_and_nonzero(clf)

    clf.freeze_encoder()
    assert all(not p.requires_grad for p in clf.encoder.parameters())
    clf.unfreeze_encoder()
    assert all(p.requires_grad for p in clf.encoder.parameters())


def test_encoder_classifier_loads_conv_ae_weights(tmp_path):
    ae = build_model({"type": "conv_ae", "latent_dim": 64})
    ckpt_path = tmp_path / "ae.pt"
    save_checkpoint(ckpt_path, {"model_state_dict": ae.state_dict()})

    clf = build_model(
        {
            "type": "encoder_classifier",
            "head_type": "latent",
            "latent_dim": 64,
            "pretrained_ae_checkpoint": str(ckpt_path),
        }
    )
    for k, v in ae.encoder.state_dict().items():
        assert torch.equal(clf.encoder.state_dict()[k], v)
    assert torch.equal(clf.fc_z.weight, ae.fc_z.weight)
    assert torch.equal(clf.fc_z.bias, ae.fc_z.bias)


@pytest.mark.parametrize("stem_mode", ["standard", "small_64"])
def test_resnet18_and_probes_shapes(stem_mode: str):
    rn = build_model({"type": "resnet18", "stem_mode": stem_mode, "pretrained": False})
    assert isinstance(rn, ResNet18Classifier)
    x = torch.rand(2, 3, 64, 64)
    assert rn(x).shape == (2, 10)

    lin = build_model({"type": "linear_probe", "latent_dim": 128})
    mlp = build_model({"type": "mlp_probe", "latent_dim": 128, "hidden_dim": 256})
    assert isinstance(lin, LinearProbe)
    assert isinstance(mlp, MLPProbe)
    z = torch.randn(4, 128)
    assert lin(z).shape == (4, 10)
    assert mlp(z).shape == (4, 10)


@pytest.mark.parametrize("opt_type", ["adam", "adamw", "sgd", "rmsprop", "nadam"])
@pytest.mark.parametrize("sched_type", ["none", "cosine", "step"])
def test_optimizer_and_scheduler_factories(opt_type: str, sched_type: str):
    enc = ConvEncoder()
    opt = build_optimizer(enc.parameters(), {"type": opt_type, "lr": 1e-3, "weight_decay": 1e-4})
    sched = build_scheduler(opt, {"type": sched_type}, total_steps=20)
    assert opt is not None
    if sched_type == "none":
        assert sched is None
    else:
        assert sched is not None
