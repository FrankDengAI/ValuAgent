from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.baselines.b4_concat_fusion import B4ConcatFusion
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b10_ordinalnet")
class B10OrdinalNet(nn.Module):
    """B10: Ordinal-aware logits via cumulative link style (softmax CE baseline; paper Sec. 4)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.backbone = B4ConcatFusion(cfg)
        k = int(cfg.model.num_classes)
        self.cum = nn.Linear(k, k, bias=False)
        nn.init.zeros_(self.cum.weight)
        nn.init.eye_(self.cum.weight)

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        out = self.backbone(batch, inference=inference)
        logits = self.cum(out["logits"])
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
