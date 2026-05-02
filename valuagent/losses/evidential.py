from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.distributions import Dirichlet, kl_divergence


def edl_classification_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    *,
    epoch_num: int,
    annealing_step: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Type-II likelihood + KL(Dir(alpha) || Dir(1)) with annealing (EDL, 2018)."""
    _ = device
    K = alpha.shape[-1]
    y = F.one_hot(targets, num_classes=K).float()
    s = alpha.sum(dim=-1, keepdim=True)
    nll = (y * (torch.digamma(s) - torch.digamma(alpha))).sum(dim=-1).mean()

    p = Dirichlet(alpha)
    q = Dirichlet(torch.ones_like(alpha))
    kl = kl_divergence(p, q).mean()
    anneal = min(1.0, float(epoch_num) / float(max(annealing_step, 1)))
    return nll, anneal * kl
