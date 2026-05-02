from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.bert_encoder import FrozenBertEncoder
from valuagent.models.encoders.tabular_encoder import StructuredEncoder
from valuagent.models.encoders.vit_encoder import ViTBackbone
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b5_cross_attn")
class B5CrossAttn(nn.Module):
    """B5: cross-attention fusion without NOTEARS / CF / masking (paper Sec. 4)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        d = int(cfg.model.vcci.d_model)
        heads = int(cfg.model.vcci.n_heads)
        self.vit = ViTBackbone(variant=str(cfg.model.ddvr.timm_variant), pretrained=bool(cfg.model.ddvr.pretrained))
        self.bert = FrozenBertEncoder(pretrained=str(cfg.model.bert_pretrained))
        self.proj_v = nn.Linear(self.vit.embed_dim, d)
        self.proj_t = nn.Linear(self.bert.hidden_size, d)
        spec_dim = int(cfg.data.spec_dim)
        acc_dim = int(cfg.data.accessory_dim)
        self.tab = StructuredEncoder(in_dim=spec_dim + 1 + acc_dim, hidden=max(d * 2, 512), out_dim=d, depth=2)
        self.mha = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, int(cfg.model.num_classes))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        zv = self.proj_v(self.vit(batch.images)).unsqueeze(1)
        zt = self.proj_t(self.bert(batch.text_input_ids, batch.text_attention_mask)).unsqueeze(1)
        zn = self.tab(torch.cat([batch.specs, batch.battery, batch.accessories], dim=-1)).unsqueeze(1)
        tok = torch.cat([zv, zt, zn], dim=1)  # (B,3,d)
        q = tok.mean(dim=1, keepdim=True)
        ctx, _ = self.mha(q, tok, tok, need_weights=False)
        z = self.norm(ctx.squeeze(1))
        logits = self.head(z)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
