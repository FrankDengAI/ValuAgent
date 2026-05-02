from __future__ import annotations

import torch


def cosmetic_style_view(x: torch.Tensor) -> torch.Tensor:
    """Same listing, cosmetic-only perturbation (paper Sec. 3.1 style pairs / color variation).

    Operates in ImageNet-normalized space via denorm → ``torchvision`` hue/saturation → renorm.
    """
    import torchvision.transforms.functional as F

    mean = x.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    y = torch.clamp(x * std + mean, 0.0, 1.0)
    y = F.adjust_saturation(y, 1.35)
    y = F.adjust_hue(y, 0.04)
    y = F.adjust_brightness(y, 1.03)
    y = (y - mean) / std
    return y
