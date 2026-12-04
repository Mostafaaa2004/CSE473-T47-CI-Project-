"""Image classifiers: EncoderClassifier (AE/VAE encoder + head) and ResNet18Classifier."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models as tv_models

from madgan.core.serialization import _serialize_value
from madgan.models.base import BaseAutoencoder, BaseClassifier
from madgan.models.encoder import ConvEncoder
from madgan.models.heads import FlattenHead, GAPHead, LatentHead


class EncoderClassifier(BaseClassifier):
    """Unified classifier for Fine-Tuned AE/VAE Encoder and Random-Init Supervised Baseline."""

    VALID_HEAD_TYPES = ("gap", "flatten", "latent")

    def __init__(
        self,
        encoder: ConvEncoder,
        num_classes: int = 10,
        head_type: str = "gap",
        head: nn.Module | None = None,
        dropout: float = 0.2,
        latent_dim: int | None = None,
        latent_activation: bool = False,
        freeze_encoder: bool = False,
        share_encoder: bool = False,
    ) -> None:
        super().__init__()
        if head_type not in self.VALID_HEAD_TYPES:
            raise ValueError(
                f"head_type must be one of {self.VALID_HEAD_TYPES}, got {head_type!r}"
            )

        self.share_encoder = bool(share_encoder)
        self.encoder = encoder if self.share_encoder else copy.deepcopy(encoder)
        self.num_classes = int(num_classes)
        self.head_type = str(head_type)
        self.dropout = float(dropout)
        self.latent_dim = int(latent_dim) if latent_dim is not None else None
        self.latent_activation = bool(latent_activation)
        # Keep private to avoid shadowing the freeze_encoder() method.
        self._freeze_encoder = bool(freeze_encoder)
        self._custom_head = head is not None

        if head is not None:
            self.head = head
        elif self.head_type == "gap":
            self.head = GAPHead(
                in_channels=self.encoder.out_channels,
                num_classes=self.num_classes,
                dropout=self.dropout,
            )
        elif self.head_type == "flatten":
            self.head = FlattenHead(
                in_dim=self.encoder.out_dim,
                num_classes=self.num_classes,
                dropout=self.dropout,
            )
        else:  # head_type == "latent"
            if self.latent_dim is None:
                raise ValueError("latent_dim must be provided when head_type='latent'")
            self.head = LatentHead(
                in_dim=self.encoder.out_dim,
                latent_dim=self.latent_dim,
                num_classes=self.num_classes,
                dropout=self.dropout,
                latent_activation=self.latent_activation,
            )

        if self._freeze_encoder:
            self.freeze_encoder()
        elif not self.share_encoder:
            # Isolated deep-copy must be trainable when freeze_encoder=False,
            # even if the source encoder was previously frozen.
            self.unfreeze_encoder()

    @property
    def fc_z(self) -> nn.Linear | None:
        """Expose bottleneck linear layer when using ``LatentHead``."""
        if isinstance(self.head, LatentHead):
            return self.head.fc_z
        return None

    @property
    def is_encoder_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())

    def get_config(self) -> dict[str, Any]:
        return {
            "encoder": _serialize_value(self.encoder),
            "num_classes": self.num_classes,
            "head_type": self.head_type,
            "head": _serialize_value(self.head) if self._custom_head else None,
            "dropout": self.dropout,
            "latent_dim": self.latent_dim,
            "latent_activation": self.latent_activation,
            "freeze_encoder": self.is_encoder_frozen,
            "share_encoder": False,
        }

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = {
            "encoder": self.encoder,
            "num_classes": self.num_classes,
            "head_type": self.head_type,
            "head": self.head if self._custom_head else None,
            "dropout": self.dropout,
            "latent_dim": self.latent_dim,
            "latent_activation": self.latent_activation,
            "freeze_encoder": self._freeze_encoder,
            "share_encoder": self.share_encoder,
        }
        if deep and hasattr(self.encoder, "get_params"):
            for k, v in self.encoder.get_params(deep=True).items():
                params[f"encoder__{k}"] = v
        return params

    def freeze_encoder(self) -> None:
        """Freeze ConvEncoder parameters."""
        self._freeze_encoder = True
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze ConvEncoder parameters for end-to-end fine-tuning."""
        self._freeze_encoder = False
        for p in self.encoder.parameters():
            p.requires_grad = True

    def load_encoder_from(self, source: BaseAutoencoder | str | Path) -> None:
        """Load encoder (and bottleneck ``fc_z`` / ``fc_mu``) weights from an AE/VAE or checkpoint."""
        if isinstance(source, BaseAutoencoder):
            self.encoder.load_state_dict(source.encoder.state_dict(), strict=True)
            if isinstance(self.head, LatentHead):
                if hasattr(source, "fc_z") and isinstance(getattr(source, "fc_z"), nn.Linear):
                    self.head.fc_z.load_state_dict(getattr(source, "fc_z").state_dict(), strict=True)
                elif hasattr(source, "fc_mu") and isinstance(getattr(source, "fc_mu"), nn.Linear):
                    self.head.fc_z.load_state_dict(getattr(source, "fc_mu").state_dict(), strict=True)
            return

        try:
            ckpt = torch.load(str(source), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(str(source), map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)

        enc_state = {
            k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")
        }
        if not enc_state:
            # Handle VAEGAN checkpoints where encoder lives under vae.encoder.*
            enc_state = {
                k[len("vae.encoder.") :]: v
                for k, v in state.items()
                if k.startswith("vae.encoder.")
            }
        if not enc_state:
            raise KeyError(f"No 'encoder.*' keys found in checkpoint: {source}")
        self.encoder.load_state_dict(enc_state, strict=True)

        if isinstance(self.head, LatentHead):
            for prefix in ("fc_z.", "fc_mu.", "vae.fc_mu."):
                fc_state = {
                    k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)
                }
                if fc_state:
                    self.head.fc_z.load_state_dict(fc_state, strict=True)
                    break

    def load_encoder_from_checkpoint(self, ckpt_path: str | Path) -> None:
        """Alias for ``load_encoder_from(ckpt_path)``."""
        self.load_encoder_from(ckpt_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.head, "expects_spatial", False) or self.head_type == "gap" and not self._custom_head:
            feats = self.encoder.forward_features(x)
            return self.head(feats)
        flat = self.encoder(x)
        return self.head(flat)

    def parameter_groups(self, base_lr: float, backbone_lr_scale: float = 1.0) -> list[dict]:
        """Separate trainable encoder and head parameter groups (omitting frozen params)."""
        groups: list[dict] = []
        enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
        if enc_params:
            groups.append(
                {
                    "params": enc_params,
                    "lr": float(base_lr) * float(backbone_lr_scale),
                }
            )
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        if head_params:
            groups.append({"params": head_params, "lr": float(base_lr)})
        return groups


class ResNet18Classifier(BaseClassifier):
    """ImageNet-pretrained ResNet-18 ceiling model (supports 'standard' and 'small_64' stems)."""

    def __init__(
        self,
        stem_mode: str = "standard",
        dropout: float = 0.2,
        num_classes: int = 10,
        pretrained: bool = True,
        input_size: int = 64,
    ) -> None:
        super().__init__()
        self.stem_mode = str(stem_mode)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.input_size = int(input_size)

        if self.pretrained:
            try:
                backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            except AttributeError:
                backbone = tv_models.resnet18(pretrained=True)
        else:
            try:
                backbone = tv_models.resnet18(weights=None)
            except TypeError:
                backbone = tv_models.resnet18(pretrained=False)

        if self.stem_mode == "small_64":
            backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            backbone.maxpool = nn.Identity()
        elif self.stem_mode != "standard":
            raise ValueError(f"stem_mode must be 'standard' or 'small_64', got {stem_mode!r}")

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(in_features, self.num_classes),
        )
        self.backbone = backbone

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("im_mean", mean)
        self.register_buffer("im_std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.im_mean) / self.im_std
        return self.backbone(x_norm)

    def parameter_groups(self, base_lr: float, backbone_lr_scale: float = 1.0) -> list[dict]:
        """Separate pretrained layers (scaled LR) from freshly initialized layers (base LR).

        In ``small_64`` mode, ``conv1`` is randomly initialized from scratch and therefore
        receives ``base_lr`` alongside ``fc`` rather than being throttled by ``backbone_lr_scale``.
        """
        fresh_params = [p for p in self.backbone.fc.parameters() if p.requires_grad]
        if self.stem_mode == "small_64":
            fresh_params.extend(p for p in self.backbone.conv1.parameters() if p.requires_grad)
        fresh_ids = {id(p) for p in fresh_params}
        body_params = [
            p for p in self.backbone.parameters() if id(p) not in fresh_ids and p.requires_grad
        ]
        groups: list[dict] = []
        if body_params:
            groups.append({"params": body_params, "lr": float(base_lr) * float(backbone_lr_scale)})
        if fresh_params:
            groups.append({"params": fresh_params, "lr": float(base_lr)})
        return groups

    def layer_provenance(self) -> dict[str, object]:
        """Return a structured summary of pretrained vs. from-scratch modules for reporting."""
        if not self.pretrained:
            return {
                "input_size": self.input_size,
                "stem_mode": self.stem_mode,
                "pretrained_modules": [],
                "scratch_modules": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"],
            }
        if self.stem_mode == "small_64":
            return {
                "input_size": self.input_size,
                "stem_mode": self.stem_mode,
                "pretrained_modules": ["bn1", "layer1", "layer2", "layer3", "layer4"],
                "scratch_modules": ["conv1 (3x3 stride-1)", "fc"],
            }
        return {
            "input_size": self.input_size,
            "stem_mode": self.stem_mode,
            "pretrained_modules": ["conv1 (7x7 stride-2)", "bn1", "layer1", "layer2", "layer3", "layer4"],
            "scratch_modules": ["fc"],
        }


__all__ = ["EncoderClassifier", "ResNet18Classifier"]
