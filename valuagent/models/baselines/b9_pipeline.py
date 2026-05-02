from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.tabular_encoder import StructuredEncoder
from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b9_pipeline")
class B9Pipeline(nn.Module):
    """B9: staged pipeline (image grade classifier + separate tabular price regressor).

    Training code can alternate optimizers; this module exposes both heads for joint forward.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.vit = ViTBackbone(variant=str(cfg.model.ddvr.timm_variant), pretrained=bool(cfg.model.ddvr.pretrained))
        self.grade = nn.Linear(self.vit.embed_dim, int(cfg.model.num_classes))
        spec_dim = int(cfg.data.spec_dim)
        acc_dim = int(cfg.data.accessory_dim)
        self.price_enc = StructuredEncoder(in_dim=spec_dim + 1 + acc_dim, hidden=512, out_dim=256, depth=2)
        self.price = nn.Linear(256, 1)

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        zv = self.vit(batch.images)
        logits = self.grade(zv)
        x = torch.cat([batch.specs, batch.battery, batch.accessories], dim=-1)
        price_hat = self.price(self.price_enc(x)).squeeze(-1)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1), "price_hat": price_hat}
