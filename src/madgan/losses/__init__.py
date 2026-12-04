"""Loss modules and factory."""

from madgan.losses.reconstruction import AELoss, CrossEntropyLossWrapper, build_loss
from madgan.losses.vae import VAELoss

__all__ = ["AELoss", "CrossEntropyLossWrapper", "VAELoss", "build_loss"]
