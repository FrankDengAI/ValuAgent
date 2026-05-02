from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def build_optimizer(model: nn.Module, cfg: DictConfig) -> AdamW:
    o = cfg.model.optim
    return AdamW(
        model.parameters(),
        lr=float(o.lr),
        weight_decay=float(o.weight_decay),
        betas=tuple(o.betas),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig, steps_per_epoch: int):
    o = cfg.model.optim
    max_epochs = int(o.max_epochs)
    warmup_epochs = int(o.warmup_epochs)
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)
    total_steps = max(1, max_epochs * steps_per_epoch)

    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=float(o.lr) * 0.01)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
