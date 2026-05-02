from __future__ import annotations

import torch.nn as nn

from valuagent.models.encoders.vit_encoder import ViTBackbone


class DDVREncoder(nn.Module):
    """ViT backbone + functional/cosmetic projection heads (paper Sec. 3.1)."""

    def __init__(
        self,
        *,
        timm_variant: str,
        pretrained: bool,
        d_v: int,
        d_f: int,
        d_c: int,
    ) -> None:
        super().__init__()
        self.backbone = ViTBackbone(variant=timm_variant, pretrained=pretrained)
        d_v = int(self.backbone.embed_dim)
        self.head_func = nn.Sequential(
            nn.LayerNorm(d_v),
            nn.Linear(d_v, d_f),
            nn.GELU(),
            nn.Linear(d_f, d_f),
        )
        self.head_cosm = nn.Sequential(
            nn.LayerNorm(d_v),
            nn.Linear(d_v, d_c),
            nn.GELU(),
            nn.Linear(d_c, d_c),
        )

    def forward(self, images):
        z = self.backbone(images)
        z_func = self.head_func(z)
        z_cosm = self.head_cosm(z)
        return z, z_func, z_cosm
