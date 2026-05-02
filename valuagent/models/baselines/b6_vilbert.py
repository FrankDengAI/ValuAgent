from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.bert_encoder import FrozenBertEncoder
from valuagent.models.encoders.tabular_encoder import StructuredEncoder
from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b6_vilbert")
class B6ViLBERTStyle(nn.Module):
    """B6: dual-stream co-attention between vision and language (ViLBERT-style)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        d = int(cfg.model.vcci.d_model)
        heads = int(cfg.model.vcci.n_heads)
        self.vit = ViTBackbone(variant=str(cfg.model.ddvr.timm_variant), pretrained=bool(cfg.model.ddvr.pretrained))
        self.bert = FrozenBertEncoder(pretrained=str(cfg.model.bert_pretrained))
        self.pv = nn.Linear(self.vit.embed_dim, d)
        self.pt = nn.Linear(self.bert.hidden_size, d)
        spec_dim = int(cfg.data.spec_dim)
        acc_dim = int(cfg.data.accessory_dim)
        self.tab = StructuredEncoder(in_dim=spec_dim + 1 + acc_dim, hidden=max(d * 2, 512), out_dim=d, depth=2)
        self.co1 = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.co2 = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(2 * d + d)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, int(cfg.model.num_classes)))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        v = self.pv(self.vit(batch.images)).unsqueeze(1)
        t = self.pt(self.bert(batch.text_input_ids, batch.text_attention_mask)).unsqueeze(1)
        v2, _ = self.co1(v, t, t)
        t2, _ = self.co2(t, v, v)
        n = self.tab(torch.cat([batch.specs, batch.battery, batch.accessories], dim=-1)).unsqueeze(1)
        z = torch.cat([v2.squeeze(1), t2.squeeze(1), n.squeeze(1)], dim=-1)
        logits = self.head(self.norm(z))
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
