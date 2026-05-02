from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torchvision.transforms as T
from PIL import Image


def load_view_tensor(
    paths: Sequence[str | Path],
    *,
    image_size: int,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Load up to six RGB paths into a single tensor stack ``(N,3,H,W)`` (Sec.~4)."""
    tfm = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(mean, std)])
    tensors: list[torch.Tensor] = []
    for p in paths[:6]:
        img = Image.open(p).convert("RGB")
        tensors.append(tfm(img))
    if not tensors:
        raise ValueError("empty paths")
    return torch.stack(tensors, dim=0)
