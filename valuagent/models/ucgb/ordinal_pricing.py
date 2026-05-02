from __future__ import annotations

import torch
import torch.nn as nn


class OrdinalPricingHead(nn.Module):
    """Monotone grade scores + uncertainty-aware price intervals (paper Sec. 3.3)."""

    def __init__(self, K: int, d_emb: int = 64) -> None:
        super().__init__()
        self.K = int(K)
        self.emb = nn.Embedding(self.K, d_emb)
        self.w = nn.Linear(d_emb, 1, bias=False)

    def grade_scores(self) -> torch.Tensor:
        idx = torch.arange(self.K, device=self.emb.weight.device)
        e = self.emb(idx)
        v = self.w(e).squeeze(-1)  # (K,)
        return v

    def ordinal_margin_loss(self, gamma: float) -> torch.Tensor:
        """Eq.~(203): penalize violations of S≻A≻B≻C as monotone non-increasing scores in k."""
        v = self.grade_scores()
        loss = torch.tensor(0.0, device=v.device, dtype=v.dtype)
        for k in range(self.K - 1):
            loss = loss + torch.relu(v[k + 1] - v[k] + float(gamma))
        return loss

    def price_interval(
        self,
        p_hat: torch.Tensor,
        u_al: torch.Tensor,
        v_lo_per_grade: torch.Tensor,
        v_hi_per_grade: torch.Tensor,
        lam: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """[v^-, v^+] from empirical grade bands + aleatoric widening."""
        ev_lo = (p_hat * v_lo_per_grade.view(1, -1)).sum(dim=-1)
        ev_hi = (p_hat * v_hi_per_grade.view(1, -1)).sum(dim=-1)
        w = float(lam) * u_al
        return ev_lo - w, ev_hi + w
