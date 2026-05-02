from __future__ import annotations

import torch.nn as nn


class StructuredEncoder(nn.Module):
    """MLP on concatenated [x_s; b; x_a] (paper Sec. 3.2)."""

    def __init__(self, in_dim: int, hidden: int = 512, out_dim: int = 256, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(max(depth - 1, 1)):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1)]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
