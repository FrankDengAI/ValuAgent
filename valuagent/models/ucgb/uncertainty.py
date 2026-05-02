from __future__ import annotations

import torch


def dirichlet_expected_probs(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (p_hat, S_ev) where p_hat = alpha / sum(alpha)."""
    s = alpha.sum(dim=-1, keepdim=True)
    p = alpha / (s + 1e-8)
    return p, s.squeeze(-1)


def split_uncertainty(p_hat: torch.Tensor, s_ev: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Aleatoric vs epistemic decomposition (paper Sec. 3.3, Eq.~196--197)."""
    # u_al = 1/(S_ev + 1) * sum_k p_hat_k (1 - p_hat_k)
    one_minus = p_hat * (1.0 - p_hat)
    u_al = one_minus.sum(dim=-1) / (s_ev + 1.0)
    # u_ep = K / S_ev  (epistemic evidence shortage; denominator is S_ev, not S_ev+1)
    u_ep = torch.full_like(u_al, float(K)) / s_ev.clamp_min(1e-8)
    return u_al, u_ep
