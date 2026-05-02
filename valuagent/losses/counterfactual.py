from __future__ import annotations

import torch

from valuagent.models.valuagent import ValuAgentModel
from valuagent.schema import ListingBatch


def kl_probs(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KL(p || q); paper uses KL(p_cf || p_full) in Sec. 3.2."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(dim=-1)


def counterfactual_kl_hinge(
    model: ValuAgentModel,
    batch: ListingBatch,
    p_full: torch.Tensor,
    eps_m: list[float],
    *,
    inference: bool,
) -> torch.Tensor:
    """Hinge on KL gaps after do(z_m=0) (paper Sec. 3.2)."""
    loss = p_full.new_tensor(0.0)
    for m, eps in enumerate(eps_m):
        p_cf = model.forward_cf_logits(batch, modality_idx=m, inference=inference)
        kl = kl_probs(p_cf, p_full)
        loss = loss + torch.relu(kl - float(eps)).mean()
    return loss / max(len(eps_m), 1)

