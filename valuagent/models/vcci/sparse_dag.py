from __future__ import annotations

import torch
import torch.nn as nn


def notears_h(A: torch.Tensor) -> torch.Tensor:
    """NOTEARS acyclicity functional h(A)=tr(exp(A∘A))-M (paper Sec. 3.2)."""
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    m = int(A.shape[0])
    m_sq = A * A
    expm = torch.linalg.matrix_exp(m_sq)
    h = torch.trace(expm) - float(m)
    return h


class LearnableDAGAdjacency(nn.Module):
    """Unconstrained logits -> sigmoid for a weighted adjacency."""

    def __init__(self, num_nodes: int, init_scale: float = 0.05) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.randn(num_nodes, num_nodes) * float(init_scale))

    def A(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)

    def A_masked(self, tau: float) -> torch.Tensor:
        a = self.A()
        return a * (a >= float(tau)).float()
