from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from valuagent.schema import ListingBatch
from valuagent.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("b7_clip_ft")
class B7CLIPFinetuned(nn.Module):
    """B7: fine-tuned CLIP-style image tower (ViT-B/16) + linear head.

    Note: CLIP normalization differs from ImageNet normalization; configure transforms accordingly
    when running the official protocol.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        try:
            import open_clip
        except ImportError as e:  # pragma: no cover
            raise ImportError("open_clip_torch is required for B7") from e
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        self.clip = model
        d = int(self.clip.visual.output_dim)
        self.head = nn.Linear(d, int(cfg.model.num_classes))

    def forward(self, batch: ListingBatch, *, inference: bool = False):
        _ = inference
        # Text pathway requires CLIP tokenization; image-only path is sufficient for API parity.
        z = self.clip.encode_image(batch.images).float()
        logits = self.head(z)
        return {"logits": logits, "p_hat": torch.softmax(logits, dim=-1)}
