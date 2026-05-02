from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_probs(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KL(p || q) for batched probability vectors."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(dim=-1)


def counterfactual_token_mask(tokens: torch.Tensor, m: int) -> torch.Tensor:
    """do(z_m=0): zero out modality token index m."""
    t = tokens.clone()
    t[:, m, :] = 0
    return t
