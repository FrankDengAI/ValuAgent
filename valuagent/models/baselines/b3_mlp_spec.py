from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.tabular_encoder import StructuredEncoder
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b3_mlp_spec")
class B3MlpSpec(nn.Module):
    """B3: structured MLP only (paper Sec. 4)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        spec_dim = int(cfg.data.spec_dim)
        acc_dim = int(cfg.data.accessory_dim)
        in_dim = spec_dim + 1 + acc_dim
        h = int(cfg.model.vcci.d_model)
        self.enc = StructuredEncoder(in_dim=in_dim, hidden=max(h * 2, 512), out_dim=h, depth=2)
        self.head = nn.Linear(h, int(cfg.model.num_classes))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        x = torch.cat([batch.specs, batch.battery, batch.accessories], dim=-1)
        z = self.enc(x)
        logits = self.head(z)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
