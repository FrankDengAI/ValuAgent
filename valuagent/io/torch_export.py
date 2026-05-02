from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_serving_bundle(
    model: nn.Module,
    path: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    """Serialize ``state_dict`` plus optional metadata for offline deployment checks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "meta": dict(meta or {}),
    }
    if extra_tensors:
        payload["extra_tensors"] = {k: v.detach().cpu() for k, v in extra_tensors.items()}
    torch.save(payload, path)


def load_serving_bundle(path: str | Path, map_location: str | torch.device | None = None) -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)
