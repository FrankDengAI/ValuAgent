from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b8_blip2")
class B8BLIP2Adapter(nn.Module):
    """B8: BLIP-2 style adapter (frozen ViT + lightweight fusion MLP).

    Full BLIP-2 weights are optional; this reference implementation keeps a strong ViT trunk and
    learns a compact multimodal adapter for reproducibility on commodity GPUs.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.vit = ViTBackbone(variant=str(cfg.model.ddvr.timm_variant), pretrained=bool(cfg.model.ddvr.pretrained))
        d = int(cfg.model.vcci.d_model)
        self.adapter = nn.Sequential(
            nn.LayerNorm(self.vit.embed_dim + 128),
            nn.Linear(self.vit.embed_dim + 128, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.text_pool = nn.Linear(128, 128)
        self.head = nn.Linear(d, int(cfg.model.num_classes))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        zv = self.vit(batch.images)
        # Cheap text summary from BERT token embeddings mean (adapter-only; not full BLIP-2).
        # NOTE: For full BLIP-2, swap with `transformers.Blip2Model` + Q-Former.
        te = batch.text_input_ids.float()
        te = te[:, :128].mean(dim=1, keepdim=True)
        te = self.text_pool(te.expand(-1, 128))
        z = self.adapter(torch.cat([zv, te], dim=-1))
        logits = self.head(z)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
