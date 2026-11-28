# Image classifiers for Part B:
#   1) EncoderClassifier: ConvEncoder + classification head (Fine-tuned AE OR Random Baseline)
#   2) ResNet18Classifier: ImageNet-pretrained ResNet-18 ceiling (standard vs small_64 stem)

from src.config import NUM_CLASSES
from src.models.autoencoder import ConvAutoencoder, ConvEncoder
from src.utils.checkpoint import load_checkpoint

# PyTorch and torchvision are available in Colab; allow syntax/trial checks anywhere.
try:
    import torch
    import torch.nn as nn
    from torchvision import models as tv_models
    _BASE_MODULE = nn.Module
except ImportError:
    torch = None
    nn = None
    tv_models = None
    _BASE_MODULE = object


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch and torchvision are required to build image classifiers.")


class EncoderClassifier(_BASE_MODULE):
    """Same architecture used for BOTH Fine-Tuned AE (ae_best_pt set) and Baseline (None)."""

    def __init__(self, latent_dim=128, dropout=0.2, num_classes=NUM_CLASSES, ae_best_pt=None):
        _require_torch()
        super().__init__()
        self.encoder = ConvEncoder(latent_dim=int(latent_dim))

        # Load winning Part A encoder weights if provided; otherwise stay randomly initialized.
        if ae_best_pt is not None:
            ae = ConvAutoencoder(latent_dim=int(latent_dim))
            ckpt = load_checkpoint(ae_best_pt)
            ae.load_state_dict(ckpt["model_state_dict"])
            self.encoder.load_state_dict(ae.encoder.state_dict())

        # Ensure every encoder weight is unlocked and trainable end-to-end.
        for p in self.encoder.parameters():
            p.requires_grad = True

        self.head = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(latent_dim), int(num_classes)),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z)

    def parameter_groups(self, base_lr, encoder_lr_scale=1.0):
        """Allow gentler learning rate on pretrained encoder weights vs. fresh head."""
        return [
            {"params": self.encoder.parameters(), "lr": float(base_lr) * float(encoder_lr_scale)},
            {"params": self.head.parameters(), "lr": float(base_lr)},
        ]


class ResNet18Classifier(_BASE_MODULE):
    """ImageNet-pretrained ResNet-18 ceiling model (supports 'standard' and 'small_64' stems)."""

    def __init__(self, stem_mode="standard", dropout=0.2, num_classes=NUM_CLASSES, pretrained=True):
        _require_torch()
        super().__init__()
        self.stem_mode = stem_mode

        # Support both newer torchvision weights enum and older pretrained=True API.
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

        # Apply ImageNet mean/std normalization inside forward() so DataLoader stays identical for all models.
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("im_mean", mean)
        self.register_buffer("im_std", std)

    def forward(self, x):
        x_norm = (x - self.im_mean) / self.im_std
        return self.backbone(x_norm)

    def parameter_groups(self, base_lr, backbone_lr_scale=1.0):
        """Allow optional lower LR on pretrained ResNet layers vs. fresh fc head."""
        head_params = list(self.backbone.fc.parameters())
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in self.backbone.parameters() if id(p) not in head_ids]
        return [
            {"params": body_params, "lr": float(base_lr) * float(backbone_lr_scale)},
            {"params": head_params, "lr": float(base_lr)},
        ]
