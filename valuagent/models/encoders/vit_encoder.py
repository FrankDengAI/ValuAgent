from __future__ import annotations

import torch
import torch.nn as nn

try:
    import timm
except ImportError as e:  # pragma: no cover
    timm = None
    _TIMM_IMPORT_ERROR = e
else:
    _TIMM_IMPORT_ERROR = None


class ViTBackbone(nn.Module):
    """ViT-B/16 feature extractor (timm preferred; matches paper's ViT-B/16 width)."""

    def __init__(
        self,
        *,
        variant: str = "vit_base_patch16_224.augreg_in21k",
        pretrained: bool = True,
        global_pool: str = "token",
        out_indices: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        if timm is None:
            raise ImportError(
                "timm is required for ViTBackbone. Install timm or swap to torchvision ViT."
            ) from _TIMM_IMPORT_ERROR
        self.model = timm.create_model(
            variant,
            pretrained=pretrained,
            num_classes=0,
            global_pool=global_pool,
        )
        self.embed_dim = int(self.model.embed_dim)
        self.out_indices = out_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # timm forward_features returns (B, N, C) for token pooling path
        feat = self.model.forward_features(x)
        if feat.dim() == 3:
            # CLS token at index 0 for ViT
            return feat[:, 0]
        return feat
