from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential moving average of model weights (deployment stability)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if not torch.is_tensor(v):
                continue
            v.copy_(v * self.decay + msd[k].detach() * (1.0 - self.decay))
