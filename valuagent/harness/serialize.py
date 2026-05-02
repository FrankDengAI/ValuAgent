from __future__ import annotations

from typing import Any

import torch


def tensor_brief(t: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device)}


def shapes_tree(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return tensor_brief(obj)
    if isinstance(obj, dict):
        return {str(k): shapes_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [shapes_tree(v) for v in obj]
    if obj is None:
        return None
    return repr(obj)[:200]
