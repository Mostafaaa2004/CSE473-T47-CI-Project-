"""Model components, trainable MadGanModule subclasses, heads, and registry."""

from madgan.models.autoencoder import ConvAE, add_gaussian_noise, count_parameters
from madgan.models.base import BaseAutoencoder, BaseClassifier, MadGanBlock, MadGanModule
from madgan.models.blocks import ConvDownBlock, ConvUpBlock
from madgan.models.classifiers import EncoderClassifier, ResNet18Classifier
from madgan.models.decoder import ConvDecoder
from madgan.models.encoder import ConvEncoder
from madgan.models.heads import FlattenHead, GAPHead, LatentHead
from madgan.models.probes import LinearProbe, MLPProbe, StandardizedProbe, build_probe
from madgan.models.registry import MODELS, build_model

__all__ = [
    "BaseAutoencoder",
    "BaseClassifier",
    "ConvAE",
    "ConvDecoder",
    "ConvDownBlock",
    "ConvEncoder",
    "ConvUpBlock",
    "EncoderClassifier",
    "FlattenHead",
    "GAPHead",
    "LatentHead",
    "LinearProbe",
    "MLPProbe",
    "MODELS",
    "MadGanBlock",
    "MadGanModule",
    "ResNet18Classifier",
    "StandardizedProbe",
    "add_gaussian_noise",
    "build_model",
    "build_probe",
    "count_parameters",
]
