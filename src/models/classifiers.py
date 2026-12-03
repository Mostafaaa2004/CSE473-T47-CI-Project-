"""Image classifiers for Part B and Milestone 2:
  1) EncoderClassifier: shared ConvEncoder + configurable DRY head (gap | flatten | latent)
  2) ResNet18Classifier: ImageNet-pretrained ResNet-18 ceiling (standard vs small_64 stem)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models as tv_models

from src.models.encoder import ConvEncoder
from src.utils.checkpoint import load_checkpoint
from src.utils.config import get_classes, load_base_config

_DEFAULT_NUM_CLASSES = len(get_classes(load_base_config()))


class EncoderClassifier(nn.Module):
    """Unified classifier for Fine-Tuned AE Encoder and Random-Init Supervised Baseline."""

    VALID_HEAD_TYPES = ("gap", "flatten", "latent")

    def __init__(
        self,
        encoder: ConvEncoder,
        num_classes: int = _DEFAULT_NUM_CLASSES,
        head_type: str = "gap",
        dropout: float = 0.2,
        latent_dim: int | None = None,
        latent_activation: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if head_type not in self.VALID_HEAD_TYPES:
            raise ValueError(
                f"head_type must be one of {self.VALID_HEAD_TYPES}, got {head_type!r}"
            )
        self.encoder = encoder
        self.num_classes = int(num_classes)
        self.head_type = head_type
        self.fc_z: nn.Linear | None = None

        if head_type == "gap":
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(start_dim=1),
                nn.Dropout(p=float(dropout)),
                nn.Linear(encoder.out_channels, self.num_classes),
            )
        elif head_type == "flatten":
            self.head = nn.Sequential(
                nn.Dropout(p=float(dropout)),
                nn.Linear(encoder.out_dim, self.num_classes),
            )
        else:  # head_type == "latent"
            if latent_dim is None:
                raise ValueError("latent_dim must be provided when head_type='latent'")
            self.fc_z = nn.Linear(encoder.out_dim, int(latent_dim))
            layers: list[nn.Module] = []
            if latent_activation:
                layers.append(nn.ReLU(inplace=True))
            layers.extend(
                [
                    nn.Dropout(p=float(dropout)),
                    nn.Linear(int(latent_dim), self.num_classes),
                ]
            )
            self.head = nn.Sequential(*layers)

        if freeze_backbone:
            self.freeze_encoder()

    def freeze_encoder(self) -> None:
        """Freeze ConvEncoder parameters."""
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze ConvEncoder parameters for end-to-end fine-tuning."""
        for p in self.encoder.parameters():
            p.requires_grad = True

    def load_encoder_from_checkpoint(self, ckpt_path: str | Path) -> None:
        """Load ``encoder.*`` (and ``fc_z.*`` when ``head_type='latent'``) from an AE/VAE checkpoint."""
        ckpt = load_checkpoint(ckpt_path)
        state = ckpt.get("model_state_dict", ckpt)

        enc_state = {
            k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")
        }
        if not enc_state:
            raise KeyError(f"No 'encoder.*' keys found in checkpoint: {ckpt_path}")
        self.encoder.load_state_dict(enc_state, strict=True)

        if self.head_type == "latent" and self.fc_z is not None:
            fc_state = {
                k[len("fc_z.") :]: v for k, v in state.items() if k.startswith("fc_z.")
            }
            if fc_state:
                self.fc_z.load_state_dict(fc_state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_type == "gap":
            feats = self.encoder.forward_features(x)
            return self.head(feats)
        flat = self.encoder(x)
        if self.head_type == "latent":
            assert self.fc_z is not None
            return self.head(self.fc_z(flat))
        return self.head(flat)

    def parameter_groups(self, base_lr: float, backbone_lr_scale: float = 1.0) -> list[dict]:
        """Separate encoder and classification head parameter groups for differential LR."""
        head_params = list(self.head.parameters())
        if self.fc_z is not None:
            head_params.extend(self.fc_z.parameters())
        return [
            {"params": list(self.encoder.parameters()), "lr": float(base_lr) * float(backbone_lr_scale)},
            {"params": head_params, "lr": float(base_lr)},
        ]


class ResNet18Classifier(nn.Module):
    """ImageNet-pretrained ResNet-18 ceiling model (supports 'standard' and 'small_64' stems)."""

    def __init__(
        self,
        stem_mode: str = "standard",
        dropout: float = 0.2,
        num_classes: int = _DEFAULT_NUM_CLASSES,
        pretrained: bool = True,
        input_size: int = 64,
    ) -> None:
        super().__init__()
        self.stem_mode = stem_mode
        self.pretrained = bool(pretrained)
        self.input_size = int(input_size)

        if pretrained:
            try:
                backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            except AttributeError:
                backbone = tv_models.resnet18(pretrained=True)
        else:
            try:
                backbone = tv_models.resnet18(weights=None)
            except TypeError:
                backbone = tv_models.resnet18(pretrained=False)

        if stem_mode == "small_64":
            # Replace aggressive 7x7 stride-2 conv + maxpool with 3x3 stride-1 conv to preserve 64x64 detail.
            backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            backbone.maxpool = nn.Identity()
        elif stem_mode != "standard":
            raise ValueError(f"stem_mode must be 'standard' or 'small_64', got {stem_mode!r}")

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_features, int(num_classes)),
        )
        self.backbone = backbone

        # Apply ImageNet mean/std normalization inside forward() so DataLoader stays uniform ([0, 1]).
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
        fresh_params = list(self.backbone.fc.parameters())
        if self.stem_mode == "small_64":
            fresh_params.extend(self.backbone.conv1.parameters())
        fresh_ids = {id(p) for p in fresh_params}
        pretrained_params = [p for p in self.backbone.parameters() if id(p) not in fresh_ids]
        return [
            {"params": pretrained_params, "lr": float(base_lr) * float(backbone_lr_scale)},
            {"params": fresh_params, "lr": float(base_lr)},
        ]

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
