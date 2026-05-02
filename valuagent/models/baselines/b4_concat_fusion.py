from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.bert_encoder import FrozenBertEncoder
from valuagent.models.encoders.tabular_encoder import StructuredEncoder
from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b4_concat_fusion")
class B4ConcatFusion(nn.Module):
    """B4: early fusion via concatenation + MLP (paper Sec. 4)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.vit = ViTBackbone(variant=str(cfg.model.ddvr.timm_variant), pretrained=bool(cfg.model.ddvr.pretrained))
        self.bert = FrozenBertEncoder(pretrained=str(cfg.model.bert_pretrained))
        spec_dim = int(cfg.data.spec_dim)
        acc_dim = int(cfg.data.accessory_dim)
        in_dim = spec_dim + 1 + acc_dim
        h = int(cfg.model.vcci.d_model)
        self.tab = StructuredEncoder(in_dim=in_dim, hidden=max(h * 2, 512), out_dim=h, depth=2)
        fused = int(self.vit.embed_dim) + int(self.bert.hidden_size) + h
        self.head = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, int(cfg.model.num_classes)),
        )

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        zv = self.vit(batch.images)
        zt = self.bert(batch.text_input_ids, batch.text_attention_mask)
        zn = self.tab(torch.cat([batch.specs, batch.battery, batch.accessories], dim=-1))
        z = torch.cat([zv, zt, zn], dim=-1)
        logits = self.head(z)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
