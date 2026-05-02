from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader

from valuagent.engine.evaluator import EvalMetrics, Evaluator


@dataclass(slots=True)
class MetricBundle:
    primary: EvalMetrics
    ood_shift: EvalMetrics | None


class EvaluationProtocol:
    """Runs the Sec.~4 metric suite on ``test`` plus optional stress splits."""

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._eval = Evaluator(cfg, device)

    def run_primary(self, model: nn.Module, loader: DataLoader) -> EvalMetrics:
        return self._eval.evaluate(model, loader, passes=int(self.cfg.trainer.get("consistency_passes", 5)))

    def run_with_hook(self, model: nn.Module, loader: DataLoader, hook: Callable[[nn.Module], None]) -> EvalMetrics:
        hook(model)
        try:
            return self.run_primary(model, loader)
        finally:
            model.eval()

    def bundle(self, model: nn.Module, test_loader: DataLoader) -> MetricBundle:
        base = self.run_primary(model, test_loader)
        return MetricBundle(primary=base, ood_shift=None)
