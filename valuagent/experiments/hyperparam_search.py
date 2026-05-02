from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from omegaconf import OmegaConf


@dataclass(frozen=True, slots=True)
class GridPoint:
    lambda_DDVR: float
    lambda_cf: float
    lambda_ord: float
    mu_dag: float


def coarse_grid(bounds: dict[str, list[float]]) -> list[GridPoint]:
    """Paper appendix coarse grid helper (Sec. 4 / Table A2)."""
    keys = ["lambda_DDVR", "lambda_cf", "lambda_ord", "mu_dag"]
    axes = [bounds[k] for k in keys]
    out: list[GridPoint] = []
    for tup in product(*axes):
        out.append(GridPoint(*tup))
    return out


def apply_grid_to_cfg(cfg: Any, point: GridPoint) -> Any:
    c = OmegaConf.create(cfg)
    c.model.loss.lambda_DDVR = float(point.lambda_DDVR)
    c.model.loss.lambda_cf = float(point.lambda_cf)
    c.model.loss.lambda_ord = float(point.lambda_ord)
    c.model.loss.mu_dag = float(point.mu_dag)
    OmegaConf.resolve(c)
    return c
