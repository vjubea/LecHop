"""
Convolutional Autoencoder (CAE) for Carleton building image anomaly detection.

Role in the pipeline
--------------------
A user takes a photo that is *supposed* to be a campus building.
Before sending it to the ResNet50 classifier we need to reject "garbage"
inputs (photos of pets, people, food, random objects, etc.).

The CAE is trained exclusively on valid building images.  At inference
time we measure how well the model can reconstruct a new image:

  - Low reconstruction error  → the image looks like a building  → pass
  - High reconstruction error → the model has never seen anything
                                like this → reject as anomaly

The bottleneck vector (256-d) can also be used as a compact embedding
for nearest-neighbour building verification downstream.

Architecture
------------
Encoder  : 5 strided Conv2d blocks  3×224×224 → 512×7×7 → Linear → 256-d
Decoder  : Linear → 512×7×7 → 5 strided ConvTranspose2d → 3×224×224

Note: images fed to the CAE are in [0, 1] (ToTensor only, no ImageNet
normalisation) so the decoder's Sigmoid output is numerically consistent
with the input and MSE loss is well-scaled.
"""

import torch
import torch.nn as nn


LATENT_DIM = 256  # exported so other modules can import it directly


class ConvolutionalAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        # ------------------------------------------------------------------
        # Encoder
        # Spatial resolution: 224 → 112 → 56 → 28 → 14 → 7
        # ------------------------------------------------------------------
        self.encoder_conv = nn.Sequential(
            # 3 × 224 × 224 → 32 × 112 × 112
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 × 112 × 112 → 64 × 56 × 56
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 × 56 × 56 → 128 × 28 × 28
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 128 × 28 × 28 → 256 × 14 × 14
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 256 × 14 × 14 → 512 × 7 × 7
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Bottleneck: flatten 512×7×7 = 25 088 → latent_dim
        self._flat_size = 512 * 7 * 7
        self.encoder_fc = nn.Linear(self._flat_size, latent_dim)

        # ------------------------------------------------------------------
        # Decoder (mirror of encoder)
        # ------------------------------------------------------------------
        self.decoder_fc = nn.Linear(latent_dim, self._flat_size)

        self.decoder_conv = nn.Sequential(
            # 512 × 7 × 7 → 256 × 14 × 14
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 256 × 14 × 14 → 128 × 28 × 28
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 128 × 28 × 28 → 64 × 56 × 56
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 × 56 × 56 → 32 × 112 × 112
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 × 112 × 112 → 3 × 224 × 224
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # output in [0, 1] to match ToTensor input range
        )

    # ------------------------------------------------------------------
    # Forward helpers (exposed so downstream code can extract embeddings)
    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the latent embedding for a batch of images."""
        h = self.encoder_conv(x)
        h = h.view(h.size(0), -1)
        return self.encoder_fc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct images from latent vectors."""
        h = self.decoder_fc(z)
        h = h.view(h.size(0), 512, 7, 7)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor):
        """Returns (reconstruction, embedding)."""
        z = self.encode(x)
        return self.decode(z), z
