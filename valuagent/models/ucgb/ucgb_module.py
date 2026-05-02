from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.ucgb.dirichlet_head import EvidentialDirichletHead
from valuagent.models.ucgb.ordinal_pricing import OrdinalPricingHead
from valuagent.models.ucgb.uncertainty import dirichlet_expected_probs, split_uncertainty


class UCGBModule(nn.Module):
    """UCGB head: Dirichlet beliefs + uncertainties + pricing intervals."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        ucfg = cfg.model.ucgb
        self.K = int(ucfg.K)
        self.head = EvidentialDirichletHead(in_dim=int(ucfg.d_agg), K=self.K)
        self.pricing = OrdinalPricingHead(K=self.K, d_emb=64)
        self.register_buffer(
            "v_lo_grade",
            torch.tensor(list(ucfg.grade_price_lo), dtype=torch.float32).view(self.K),
            persistent=False,
        )
        self.register_buffer(
            "v_hi_grade",
            torch.tensor(list(ucfg.grade_price_hi), dtype=torch.float32).view(self.K),
            persistent=False,
        )
        self.gamma = float(ucfg.gamma)
        self.lam_interval = float(ucfg.lambda_interval)

    def forward(self, z_agg):
        alpha = self.head(z_agg)
        p_hat, s_ev = dirichlet_expected_probs(alpha)
        u_al, u_ep = split_uncertainty(p_hat, s_ev, self.K)
        v_lo, v_hi = self.pricing.price_interval(
            p_hat,
            u_al,
            self.v_lo_grade.to(dtype=p_hat.dtype),
            self.v_hi_grade.to(dtype=p_hat.dtype),
            self.lam_interval,
        )
        return {
            "alpha": alpha,
            "p_hat": p_hat,
            "u_al": u_al,
            "u_ep": u_ep,
            "v_lo": v_lo,
            "v_hi": v_hi,
        }
