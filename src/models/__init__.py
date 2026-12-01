"""Model components, architectures, and config-driven registry."""

from src.models.autoencoder import BaseAutoencoder, ConvAE, add_gaussian_noise, count_parameters
from src.models.blocks import ConvDownBlock, ConvUpBlock
from src.models.classifiers import EncoderClassifier, ResNet18Classifier
from src.models.decoder import ConvDecoder
from src.models.encoder import ConvEncoder
from src.models.probes import LinearProbe, MLPProbe, build_probe
from src.models.registry import MODELS, build_model

__all__ = [
    "BaseAutoencoder",
    "ConvAE",
    "ConvDecoder",
    "ConvDownBlock",
    "ConvEncoder",
    "ConvUpBlock",
    "EncoderClassifier",
    "LinearProbe",
    "MLPProbe",
    "MODELS",
    "ResNet18Classifier",
    "add_gaussian_noise",
    "build_model",
    "build_probe",
    "count_parameters",
]
