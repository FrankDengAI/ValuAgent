from __future__ import annotations

import numpy as np
import torch


def acc1(y_hat: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray) -> float:
    y_hat = torch.as_tensor(y_hat)
    y = torch.as_tensor(y)
    return float((y_hat == y).float().mean().item())


def boundary_acc1(y_hat: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray) -> float:
    """Boundary Acc-1 on ground-truth A/B (encoded as grades 1 and 2 for S=0)."""
    y_hat = torch.as_tensor(y_hat)
    y = torch.as_tensor(y)
    mask = (y == 1) | (y == 2)
    if mask.sum() == 0:
        return float("nan")
    return float((y_hat[mask] == y[mask]).float().mean().item())
