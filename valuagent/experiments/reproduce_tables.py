from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf


@dataclass(slots=True)
class TableRow:
    method: str
    acc1: float
    bnd: float
    mae: float
    ece: float


def rows_to_latex(rows: Iterable[TableRow]) -> str:
    """Render a compact LaTeX tabular for camera-ready drafts."""
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Acc-1 & Bnd. & MAE & ECE$\downarrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r.method} & {r.acc1:.1f} & {r.bnd:.1f} & {r.mae:.1f} & {r.ece:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def save_cfg_snapshot(cfg: DictConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, Path(path))
