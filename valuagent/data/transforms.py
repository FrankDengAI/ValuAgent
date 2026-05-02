from __future__ import annotations

from typing import Literal

import torchvision.transforms as T


def build_image_transforms(
    image_size: int = 224,
    *,
    split: Literal["train", "val", "test"] = "train",
) -> T.Compose:
    """ImageNet-normalized transforms for ViT inputs."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if split == "train":
        aug = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(0.1, 0.1, 0.1, 0.05),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
        return aug
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
