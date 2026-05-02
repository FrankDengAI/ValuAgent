from __future__ import annotations

from pathlib import Path

import numpy as np


def render_boundary_ablation_lollipop(variants: list[str], drops: np.ndarray, out_path: str | Path) -> None:
    """Fig.5 boundary ablation lollipop (paper)."""
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import PALETTE, apply_base_style

    apply_base_style()
    order = np.argsort(-drops)
    fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=160)
    y = np.arange(len(variants))
    cols = [PALETTE["accent"], PALETTE["accent2"], PALETTE["accent3"]]
    for i, idx in enumerate(order):
        ax.hlines(i, 0, drops[idx], color=cols[i % len(cols)], linewidth=3, alpha=0.9)
        ax.plot(drops[idx], i, "o", color=cols[i % len(cols)])
    ax.set_yticks(y)
    ax.set_yticklabels([variants[int(i)] for i in order])
    ax.set_xlabel("Boundary Acc-1 drop (pts)")
    ax.invert_yaxis()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
