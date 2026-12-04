"""Config-driven model registry and factory."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from madgan.core.config import get_classes, load_base_config
from madgan.core.registry import MODELS
from madgan.models.autoencoder import ConvAE
from madgan.models.classifiers import EncoderClassifier, ResNet18Classifier
from madgan.models.decoder import ConvDecoder
from madgan.models.encoder import ConvEncoder
from madgan.models.probes import LinearProbe, MLPProbe
from madgan.models.vae import ConvVAE


def _defaults() -> tuple[int, int, int]:
    cfg = load_base_config()
    in_channels = int(cfg["dataset"]["image_channels"])
    image_size = int(cfg["dataset"]["image_size"])
    num_classes = len(get_classes(cfg))
    return in_channels, image_size, num_classes


@MODELS.register("conv_ae")
def _build_conv_ae(**cfg: Any) -> ConvAE:
    default_ch, default_sz, _ = _defaults()
    enc_channels = tuple(cfg.get("encoder_channels", (32, 64, 128, 256)))
    dec_channels = tuple(cfg.get("decoder_channels", reversed(enc_channels)))
    in_channels = int(cfg.get("in_channels", default_ch))
    image_size = int(cfg.get("image_size", default_sz))
    latent_dim = int(cfg.get("latent_dim", 128))
    leaky_relu_slope = float(cfg.get("leaky_relu_slope", 0.2))
    noise_std = float(cfg.get("noise_std", 0.0))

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
    return ConvAE(
        encoder=encoder,
        decoder=decoder,
        latent_dim=latent_dim,
        noise_std=noise_std,
    )


@MODELS.register("conv_vae")
def _build_conv_vae(**cfg: Any) -> ConvVAE:
    default_ch, default_sz, _ = _defaults()
    enc_channels = tuple(cfg.get("encoder_channels", (32, 64, 128, 256)))
    dec_channels = tuple(cfg.get("decoder_channels", reversed(enc_channels)))
    in_channels = int(cfg.get("in_channels", default_ch))
    image_size = int(cfg.get("image_size", default_sz))
    latent_dim = int(cfg.get("latent_dim", 128))
    leaky_relu_slope = float(cfg.get("leaky_relu_slope", 0.2))
    beta = float(cfg.get("beta", 1.0))
    kl_warmup_epochs = int(cfg.get("kl_warmup_epochs", 0))
    recon_type = str(cfg.get("recon_type", "mse"))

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
    return ConvVAE(
        encoder=encoder,
        decoder=decoder,
        latent_dim=latent_dim,
        beta=beta,
        kl_warmup_epochs=kl_warmup_epochs,
        recon_type=recon_type,
    )


@MODELS.register("encoder_classifier")
def _build_encoder_classifier(**cfg: Any) -> EncoderClassifier:
    default_ch, default_sz, default_nc = _defaults()
    enc_channels = tuple(cfg.get("encoder_channels", (32, 64, 128, 256)))
    encoder = ConvEncoder(
        in_channels=int(cfg.get("in_channels", default_ch)),
        channels=enc_channels,
        image_size=int(cfg.get("image_size", default_sz)),
        negative_slope=float(cfg.get("leaky_relu_slope", 0.2)),
    )
    freeze = bool(cfg.get("freeze_encoder", cfg.get("freeze_backbone", False)))
    model = EncoderClassifier(
        encoder=encoder,
        num_classes=int(cfg.get("num_classes", default_nc)),
        head_type=str(cfg.get("head_type", "gap")),
        dropout=float(cfg.get("dropout", 0.2)),
        latent_dim=cfg.get("latent_dim"),
        latent_activation=bool(cfg.get("latent_activation", False)),
        freeze_encoder=freeze,
        share_encoder=True,  # Freshly constructed encoder belongs only to this classifier.
    )
    ckpt_path = cfg.get("pretrained_ae_checkpoint")
    if ckpt_path:
        model.load_encoder_from(ckpt_path)
    return model


@MODELS.register("resnet18")
def _build_resnet18(**cfg: Any) -> ResNet18Classifier:
    _, default_sz, default_nc = _defaults()
    return ResNet18Classifier(
        stem_mode=str(cfg.get("stem_mode", "standard")),
        dropout=float(cfg.get("dropout", 0.2)),
        num_classes=int(cfg.get("num_classes", default_nc)),
        pretrained=bool(cfg.get("pretrained", True)),
        input_size=int(cfg.get("input_size", default_sz)),
    )


@MODELS.register("linear_probe")
def _build_linear_probe(**cfg: Any) -> LinearProbe:
    _, _, default_nc = _defaults()
    return LinearProbe(
        latent_dim=int(cfg["latent_dim"]),
        num_classes=int(cfg.get("num_classes", default_nc)),
    )


@MODELS.register("mlp_probe")
def _build_mlp_probe(**cfg: Any) -> MLPProbe:
    _, _, default_nc = _defaults()
    return MLPProbe(
        latent_dim=int(cfg["latent_dim"]),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        dropout=float(cfg.get("dropout", 0.2)),
        num_classes=int(cfg.get("num_classes", default_nc)),
    )


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a registered model from a config dictionary."""
    model_type = model_cfg.get("type")
    if not model_type or model_type not in MODELS:
        raise ValueError(
            f"Unknown model type {model_type!r}. Available: {MODELS.list()}"
        )
    return MODELS.build(model_cfg)


__all__ = ["MODELS", "build_model"]
