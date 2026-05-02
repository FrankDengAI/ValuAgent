from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class FrozenBertEncoder(nn.Module):
    """Frozen BERT-base encoder; used for listing text tokens in VCCI."""

    def __init__(self, pretrained: str = "bert-base-uncased") -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(pretrained)
        for p in self.bert.parameters():
            p.requires_grad = False
        self.hidden_size = int(self.bert.config.hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Weights are frozen (requires_grad=False); activations still flow for downstream heads.
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]  # CLS
