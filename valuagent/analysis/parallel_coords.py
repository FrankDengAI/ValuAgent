from __future__ import annotations

from pathlib import Path

import numpy as np


def render_parallel_coordinates(
    methods: list[str],
    metrics: np.ndarray,
    metric_names: list[str],
    out_path: str | Path,
) -> None:
    """Fig.3 parallel coordinates (paper)."""
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import apply_base_style

    apply_base_style()
    x = np.arange(len(metric_names))
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    for i, m in enumerate(methods):
        y = metrics[i]
        y = (y - y.min(axis=0)) / (y.max(axis=0) - y.min(axis=0) + 1e-6)
        ax.plot(x, y, marker="o", linewidth=1.6, label=m, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=20, ha="right")
    ax.set_ylabel("normalized")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
