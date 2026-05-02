from __future__ import annotations

from pathlib import Path

import numpy as np


def render_gain_heatmap(gains: np.ndarray, row_labels: list[str], col_labels: list[str], out_path: str | Path) -> None:
    """Fig.4 / Fig.6 heatmaps (paper)."""
    import seaborn as sns
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import apply_base_style

    apply_base_style()
    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=160)
    sns.heatmap(
        gains,
        ax=ax,
        cmap="RdYlGn",
        center=0.0,
        xticklabels=col_labels,
        yticklabels=row_labels,
        linewidths=0.4,
        linecolor="#d9d9d9",
    )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
