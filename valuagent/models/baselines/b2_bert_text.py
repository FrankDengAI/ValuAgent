from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.bert_encoder import FrozenBertEncoder
from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b2_bert_text")
class B2BertText(nn.Module):
    """B2: frozen BERT + 2-layer MLP head."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.bert = FrozenBertEncoder(pretrained=str(cfg.model.bert_pretrained))
        d = self.bert.hidden_size
        h = int(cfg.model.vcci.d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, int(cfg.model.num_classes)),
        )

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        h = self.bert(batch.text_input_ids, batch.text_attention_mask)
        logits = self.head(h)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
