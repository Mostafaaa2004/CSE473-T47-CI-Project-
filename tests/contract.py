"""Reusable scikit-learn-style model contract verifier (``check_model_contract``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from madgan.core.types import LatentOutput
from madgan.models.base import BaseAutoencoder, BaseClassifier, MadGanModule


def check_model_contract(
    model: MadGanModule,
    sample_batch: Any,
    tmp_path: Path,
) -> None:
    """Verify output contract, gradients, JSON config round-trip, checkpoint parity, and summary."""
    assert isinstance(model, MadGanModule)
    model.train()
    model.zero_grad(set_to_none=True)

    # 1. Forward + loss + finite non-zero gradients
    if isinstance(model, BaseAutoencoder):
        x = sample_batch[0] if isinstance(sample_batch, (tuple, list)) else sample_batch
        out = model(x)
        assert isinstance(out, LatentOutput)
        assert out.x_recon is not None and out.x_recon.shape == x.shape
        assert out.z.ndim == 2 and out.z.shape[0] == x.shape[0]
        assert torch.allclose(
            model.extract_features(x) if not model.training else out.z,
            out.z,
        )
        loss = nn.functional.mse_loss(out.x_recon, x)
    elif isinstance(model, BaseClassifier):
        xb, yb = sample_batch
        logits = model(xb)
        assert logits.ndim == 2 and logits.shape == (xb.shape[0], int(model.num_classes))
        loss = nn.functional.cross_entropy(logits, yb)
    else:
        raise TypeError(f"Unsupported MadGanModule family: {type(model).__name__}")

    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
            assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    # 2. JSON-serializable get_config() / from_config() round-trip
    cfg = model.get_config()
    json.dumps(cfg)  # Must be strictly JSON-serializable
    rebuilt = type(model).from_config(cfg)
    assert type(rebuilt) is type(model)
    assert rebuilt.num_parameters() == model.num_parameters()

    # 3. save_checkpoint() / load_checkpoint() bit-exact eval parity
    ckpt_path = tmp_path / f"{type(model).__name__}_contract.pt"
    model.save_checkpoint(ckpt_path)
    loaded = MadGanModule.load_checkpoint(ckpt_path)
    assert type(loaded) is type(model)

    x_eval = sample_batch[0] if isinstance(sample_batch, (tuple, list)) else sample_batch
    model.eval()
    loaded.eval()
    with torch.no_grad():
        orig_out = model(x_eval)
        load_out = loaded(x_eval)
        if isinstance(orig_out, LatentOutput):
            assert isinstance(load_out, LatentOutput)
            assert torch.equal(orig_out.z, load_out.z)
            assert torch.equal(orig_out.x_recon, load_out.x_recon)
        else:
            assert torch.equal(orig_out, load_out)

    # 4. summary() preserves eval mode and reports params
    summary_str = model.summary(input_size=tuple(x_eval.shape[1:]))
    assert type(model).__name__ in summary_str
    assert "Total params:" in summary_str
    assert model.training is False
