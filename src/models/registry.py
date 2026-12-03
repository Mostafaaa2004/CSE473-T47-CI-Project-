"""Config-driven model registry and factory."""

from __future__ import annotations

from typing import Any, Callable

import torch.nn as nn

from src.models.autoencoder import ConvAE
from src.models.classifiers import EncoderClassifier, ResNet18Classifier
from src.models.decoder import ConvDecoder
from src.models.encoder import ConvEncoder
from src.models.probes import LinearProbe, MLPProbe
from src.utils.config import get_classes, load_base_config

_BASE_CFG = load_base_config()
_DEFAULT_IN_CHANNELS = int(_BASE_CFG["dataset"]["image_channels"])
_DEFAULT_IMAGE_SIZE = int(_BASE_CFG["dataset"]["image_size"])
_DEFAULT_NUM_CLASSES = len(get_classes(_BASE_CFG))


def _build_conv_ae(cfg: dict[str, Any]) -> ConvAE:
    enc_channels = tuple(cfg.get("encoder_channels", (32, 64, 128, 256)))
    dec_channels = tuple(reversed(enc_channels))
    in_channels = int(cfg.get("in_channels", _DEFAULT_IN_CHANNELS))
    image_size = int(cfg.get("image_size", _DEFAULT_IMAGE_SIZE))
    latent_dim = int(cfg.get("latent_dim", 128))
    leaky_relu_slope = float(cfg.get("leaky_relu_slope", 0.2))

    encoder = ConvEncoder(
        in_channels=in_channels,
        channels=enc_channels,
        image_size=image_size,
        negative_slope=leaky_relu_slope,
    )
    decoder = ConvDecoder(
        latent_dim=latent_dim,
        channels=dec_channels,
        out_channels=in_channels,
        image_size=image_size,
    )
    return ConvAE(encoder=encoder, decoder=decoder, latent_dim=latent_dim)


def _build_encoder_classifier(cfg: dict[str, Any]) -> EncoderClassifier:
    enc_channels = tuple(cfg.get("encoder_channels", (32, 64, 128, 256)))
    encoder = ConvEncoder(
        in_channels=int(cfg.get("in_channels", _DEFAULT_IN_CHANNELS)),
        channels=enc_channels,
        image_size=int(cfg.get("image_size", _DEFAULT_IMAGE_SIZE)),
        negative_slope=float(cfg.get("leaky_relu_slope", 0.2)),
    )
    model = EncoderClassifier(
        encoder=encoder,
        num_classes=int(cfg.get("num_classes", _DEFAULT_NUM_CLASSES)),
        head_type=str(cfg.get("head_type", "gap")),
        dropout=float(cfg.get("dropout", 0.2)),
        latent_dim=cfg.get("latent_dim"),
        latent_activation=bool(cfg.get("latent_activation", False)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
    )
    ckpt_path = cfg.get("pretrained_ae_checkpoint")
    if ckpt_path:
        model.load_encoder_from_checkpoint(ckpt_path)
    return model


def _build_resnet18(cfg: dict[str, Any]) -> ResNet18Classifier:
    return ResNet18Classifier(
        stem_mode=str(cfg.get("stem_mode", "standard")),
        dropout=float(cfg.get("dropout", 0.2)),
        num_classes=int(cfg.get("num_classes", _DEFAULT_NUM_CLASSES)),
        pretrained=bool(cfg.get("pretrained", True)),
        input_size=int(cfg.get("input_size", _DEFAULT_IMAGE_SIZE)),
    )


def _build_linear_probe(cfg: dict[str, Any]) -> LinearProbe:
    return LinearProbe(
        latent_dim=int(cfg["latent_dim"]),
        num_classes=int(cfg.get("num_classes", _DEFAULT_NUM_CLASSES)),
    )


def _build_mlp_probe(cfg: dict[str, Any]) -> MLPProbe:
    return MLPProbe(
        latent_dim=int(cfg["latent_dim"]),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        dropout=float(cfg.get("dropout", 0.2)),
        num_classes=int(cfg.get("num_classes", _DEFAULT_NUM_CLASSES)),
    )


MODELS: dict[str, Callable[[dict[str, Any]], nn.Module]] = {
    "conv_ae": _build_conv_ae,
    "encoder_classifier": _build_encoder_classifier,
    "resnet18": _build_resnet18,
    "linear_probe": _build_linear_probe,
    "mlp_probe": _build_mlp_probe,
}


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a registered model from a config dictionary."""
    model_type = model_cfg.get("type")
    if model_type not in MODELS:
        raise ValueError(
            f"Unknown model type {model_type!r}. Available: {sorted(MODELS.keys())}"
        )
    return MODELS[model_type](model_cfg)
