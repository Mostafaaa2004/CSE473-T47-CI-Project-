# Frozen-encoder classification heads: (a) Linear Probe and (b) 1-hidden-layer MLP Probe.

from src.config import NUM_CLASSES

# PyTorch is available on Colab; keep module importable locally without torch.
try:
    import torch
    import torch.nn as nn
    _BASE_MODULE = nn.Module
except ImportError:
    torch = None
    nn = None
    _BASE_MODULE = object


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to instantiate probe models.")


class LinearProbe(_BASE_MODULE):
    """(a) Simplest probe: one linear layer mapping latent vector z -> 10 class scores."""

    def __init__(self, latent_dim, num_classes=NUM_CLASSES):
        _require_torch()
        super().__init__()
        self.net = nn.Linear(int(latent_dim), int(num_classes))

    def forward(self, z):
        return self.net(z)


class MLPProbe(_BASE_MODULE):
    """(b) Small nonlinear probe: one hidden layer (Linear -> ReLU -> Dropout -> Linear)."""

    def __init__(self, latent_dim, hidden_dim=256, dropout=0.2, num_classes=NUM_CLASSES):
        _require_torch()
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(latent_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, z):
        return self.net(z)


def build_probe(model_type, latent_dim, hidden_dim=256, dropout=0.2, num_classes=NUM_CLASSES):
    """Factory that constructs either 'linear' or 'mlp' probe cleanly."""
    if model_type == "linear":
        return LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    if model_type == "mlp":
        return MLPProbe(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown probe model_type: {model_type!r} (expected 'linear' or 'mlp').")
