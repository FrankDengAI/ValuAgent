from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b1_vit_image")
class B1ViTImage(nn.Module):
    """B1: ViT-B/16 + linear grade head (paper Sec. 4)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        m = cfg.model
        self.backbone = ViTBackbone(
            variant=str(m.ddvr.timm_variant),
            pretrained=bool(m.ddvr.pretrained),
        )
        self.head = nn.Linear(self.backbone.embed_dim, int(m.num_classes))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        z = self.backbone(batch.images)
        logits = self.head(z)
        p = torch.softmax(logits, dim=-1)
        return {"logits": logits, "p_hat": p}
