from __future__ import annotations

import torch


def summarize_modality_mass(s_m: torch.Tensor) -> list[float]:
    """Mean normalized outgoing masses for audit dashboards."""
    return [float(x) for x in s_m.mean(dim=0).detach().cpu().tolist()]
