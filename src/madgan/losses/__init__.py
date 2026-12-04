"""Loss modules and factory."""

from madgan.losses.reconstruction import AELoss, CrossEntropyLossWrapper, build_loss

__all__ = ["AELoss", "CrossEntropyLossWrapper", "build_loss"]
