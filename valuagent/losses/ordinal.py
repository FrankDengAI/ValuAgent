from __future__ import annotations

import torch.nn as nn


def ordinal_price_loss(pricing_head: nn.Module, gamma: float) -> torch.Tensor:
    return pricing_head.ordinal_margin_loss(gamma=float(gamma))
