from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from valuagent.models.encoders.bert_encoder import FrozenBertEncoder
from valuagent.models.encoders.tabular_encoder import StructuredEncoder


class ModalityTokenizers(nn.Module):
    """Projects heterogeneous encodings into a shared token space (paper Sec. 3.2)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        m = cfg.model
        d = int(m.vcci.d_model)
        self.bert = FrozenBertEncoder(pretrained=str(m.bert_pretrained))
        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.bert.hidden_size),
            nn.Linear(self.bert.hidden_size, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        spec_dim = int(cfg.data.get("spec_dim", 25))
        acc_dim = int(cfg.data.get("accessory_dim", 8))
        in_dim = spec_dim + 1 + acc_dim
        self.structured = StructuredEncoder(in_dim=in_dim, hidden=max(d * 2, 512), out_dim=d, depth=2)
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(int(m.ddvr.d_f)),
            nn.Linear(int(m.ddvr.d_f), d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(self, images_ignored, z_func, specs, battery, accessories, input_ids, attn_mask):
        _ = images_ignored
        h_text = self.bert(input_ids, attn_mask)
        z_t = self.text_proj(h_text)
        x_num = torch.cat([specs, battery, accessories], dim=-1)
        z_n = self.structured(x_num)
        z_v = self.vision_proj(z_func)
        tokens = torch.stack([z_v, z_t, z_n], dim=1)  # (B,3,d)
        return tokens, {"z_v": z_v, "z_t": z_t, "z_n": z_n}
