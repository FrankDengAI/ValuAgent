from __future__ import annotations

import torch
import torch.nn as nn


class EvidentialDirichletHead(nn.Module):
    """Dirichlet concentrations over K ordinal grades (paper Sec. 3.3)."""

    def __init__(self, in_dim: int, K: int) -> None:
        super().__init__()
        self.K = int(K)
        self.fc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, self.K),
        )

    def forward(self, z_agg: torch.Tensor) -> torch.Tensor:
        logits = self.fc(z_agg)
        alpha = torch.nn.functional.softplus(logits) + 1.0
        return alpha
