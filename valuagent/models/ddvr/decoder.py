from __future__ import annotations

import torch
import torch.nn as nn


class DDVRDecoder(nn.Module):
    """Lightweight transposed-convolution decoder for reconstruction loss."""

    def __init__(self, z_dim: int, channels: list[int]) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("decoder expects 4 channel stages (paper: 4-layer transposed conv stack)")
        c0, c1, c2, c3 = channels
        self.fc = nn.Linear(z_dim, c0 * 14 * 14)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(c0, c1, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c3, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z_concat: torch.Tensor) -> torch.Tensor:
        b = z_concat.shape[0]
        h = self.fc(z_concat).view(b, -1, 14, 14)
        x_hat = self.deconv(h)
        return x_hat
