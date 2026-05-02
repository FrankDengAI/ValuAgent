from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.vcci.cross_attention import DAGGuidedFusion
from valuagent.models.vcci.counterfactual import counterfactual_token_mask
from valuagent.models.vcci.sparse_dag import LearnableDAGAdjacency
from valuagent.models.vcci.tokenizers import ModalityTokenizers


class VCCIModule(nn.Module):
    """VCCI: DAG-regularized structured fusion + audit masses (paper Sec. 3.2)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        abl = cfg.model.get("ablation")
        self._use_concat_only = bool(abl.get("no_vcci", False)) if abl is not None else False
        v = cfg.model.vcci
        self.tokenizers = ModalityTokenizers(cfg)
        self.dag = LearnableDAGAdjacency(num_nodes=3, init_scale=float(v.dag_init_scale))
        self.fuse = DAGGuidedFusion(d_model=int(v.d_model), n_heads=int(v.n_heads), dropout=float(v.dropout))
        self.pool = nn.Linear(int(v.d_model), int(cfg.model.ucgb.d_agg))

    def outgoing_mass(self, A: torch.Tensor) -> torch.Tensor:
        """Normalized outgoing mass s_m (paper Sec. 3.2)."""
        num = A.sum(dim=1)
        den = A.sum()
        return num / (den + 1e-8)

    def forward(self, z_func, specs, battery, accessories, input_ids, attn_mask, *, inference: bool):
        tokens, parts = self.tokenizers(None, z_func, specs, battery, accessories, input_ids, attn_mask)
        A = self.dag.A()
        tau = float(self.cfg.model.vcci.tau_causal)
        A_used = self.dag.A_masked(tau) if inference else A
        if self._use_concat_only:
            z_agg = self.pool(tokens.mean(dim=1))
            fused_tokens = tokens
            s_m = self.outgoing_mass(A_used)
            return z_agg, A, A_used, s_m, fused_tokens, parts
        pf = 0.0 if inference else float(self.cfg.model.vcci.get("parent_edge_floor", 0.0))
        fused_tokens = self.fuse(tokens, A_used, parent_edge_floor=pf)
        z_agg = fused_tokens.mean(dim=1)
        z_agg = self.pool(z_agg)
        s_m = self.outgoing_mass(A_used)
        return z_agg, A, A_used, s_m, fused_tokens, parts

    def forward_cf(
        self,
        z_func,
        specs,
        battery,
        accessories,
        input_ids,
        attn_mask,
        *,
        mask_modality: int,
        inference: bool,
    ):
        """Counterfactual pathway with a zeroed modality token (paper Sec. 3.2)."""
        tokens, parts = self.tokenizers(None, z_func, specs, battery, accessories, input_ids, attn_mask)
        tokens = counterfactual_token_mask(tokens, int(mask_modality))
        A = self.dag.A()
        tau = float(self.cfg.model.vcci.tau_causal)
        A_used = self.dag.A_masked(tau) if inference else A
        if self._use_concat_only:
            z_agg = self.pool(tokens.mean(dim=1))
            return z_agg, parts
        pf = 0.0 if inference else float(self.cfg.model.vcci.get("parent_edge_floor", 0.0))
        fused_tokens = self.fuse(tokens, A_used, parent_edge_floor=pf)
        z_agg = self.pool(fused_tokens.mean(dim=1))
        return z_agg, parts
