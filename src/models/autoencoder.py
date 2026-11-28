# Convolutional Autoencoder (Encoder + Decoder) built strictly from standard PyTorch layers.

from src.config import IMAGE_CHANNELS, IMAGE_SIZE

# PyTorch is always available on Colab; keep AE_DEFAULT_CONFIG importable anywhere.
try:
    import torch
    import torch.nn as nn
    _BASE_MODULE = nn.Module
except ImportError:
    torch = None
    nn = None
    _BASE_MODULE = object

# Sensible starting setup for Part A (all 4 runs share epochs, batch_size, optimizer, lr).
AE_DEFAULT_CONFIG = {
    "latent_dim": 128,
    "latent_dims_to_compare": [128, 32, 512],
    "denoising_noise_std": 0.15,
    "epochs": 40,
    "batch_size": 128,
    "lr": 1e-3,
    "optimizer": "Adam",
    "loss": "MSE",
}


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to instantiate ConvAutoencoder.")


def _enc_block(in_channels, out_channels):
    """One downsampling block: halves height and width while enriching channels."""
    # bias=False avoids redundant shift parameters because BatchNorm2d has its own bias.
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _dec_block(in_channels, out_channels):
    """One upsampling block: doubles height and width using kernel=4, stride=2 (no checkerboard)."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class ConvEncoder(_BASE_MODULE):
    """Compresses a (B, 3, 64, 64) image into a short (B, latent_dim) vector."""

    def __init__(self, latent_dim=AE_DEFAULT_CONFIG["latent_dim"]):
        _require_torch()
        super().__init__()
        self.latent_dim = int(latent_dim)

        # 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 across 4 stride-2 conv blocks.
        self.features = nn.Sequential(
            _enc_block(IMAGE_CHANNELS, 32),
            _enc_block(32, 64),
            _enc_block(64, 128),
            _enc_block(128, 256),
        )
        # At 64x64 input, 4 halvings always produce spatial size 4x4 -> 256*4*4 = 4096 values.
        flat_dim = 256 * (IMAGE_SIZE // 16) * (IMAGE_SIZE // 16)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(flat_dim, self.latent_dim)

    def forward(self, x):
        h = self.features(x)
        h = self.flatten(h)
        return self.fc(h)


class ConvDecoder(_BASE_MODULE):
    """Rebuilds a (B, 3, 64, 64) RGB image in [0, 1] from a (B, latent_dim) vector."""

    def __init__(self, latent_dim=AE_DEFAULT_CONFIG["latent_dim"]):
        _require_torch()
        super().__init__()
        self.latent_dim = int(latent_dim)
        bottleneck_hw = IMAGE_SIZE // 16
        flat_dim = 256 * bottleneck_hw * bottleneck_hw

        # Project 1D latent vector back to a 256 x 4 x 4 feature grid before upsampling.
        self.fc = nn.Sequential(
            nn.Linear(self.latent_dim, flat_dim),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (256, bottleneck_hw, bottleneck_hw)),
        )
        # Mirror the encoder: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64.
        self.up = nn.Sequential(
            _dec_block(256, 128),
            _dec_block(128, 64),
            _dec_block(64, 32),
            # Final layer outputs 3 RGB channels; Sigmoid keeps pixel values in 0.0 .. 1.0.
            nn.ConvTranspose2d(32, IMAGE_CHANNELS, kernel_size=4, stride=2, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z)
        return self.up(h)


class ConvAutoencoder(_BASE_MODULE):
    """Full hourglass Convolutional Autoencoder pairing ConvEncoder and ConvDecoder."""

    def __init__(self, latent_dim=AE_DEFAULT_CONFIG["latent_dim"]):
        _require_torch()
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder = ConvEncoder(latent_dim=self.latent_dim)
        self.decoder = ConvDecoder(latent_dim=self.latent_dim)

    def encode(self, x):
        """Return only the compressed latent vector z (used heavily in Part B)."""
        return self.encoder(x)

    def decode(self, z):
        """Rebuild an image from a latent vector z."""
        return self.decoder(z)

    def forward(self, x):
        """Run full encode -> decode pass, returning (reconstructed_image, latent_vector)."""
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def add_gaussian_noise(x, noise_std=AE_DEFAULT_CONFIG["denoising_noise_std"]):
    """Corrupt clean input images in [0, 1] with Gaussian static for Run 4 (Denoising AE)."""
    _require_torch()
    if noise_std <= 0.0:
        return x
    # Clamp back to [0.0, 1.0] so noisy inputs remain valid pixel intensities.
    noisy = x + float(noise_std) * torch.randn_like(x)
    return torch.clamp(noisy, 0.0, 1.0)


def count_parameters(model):
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
