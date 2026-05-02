from __future__ import annotations

from pathlib import Path

import numpy as np


def render_reliability_diagram(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    out_path: str | Path,
) -> None:
    """Fig.7 reliability diagram (paper)."""
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import PALETTE, apply_base_style

    apply_base_style()
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=160)
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["grid"], linewidth=1.2, label="perfect")
    ax.plot(confidences, accuracies, marker="o", color=PALETTE["accent"], linewidth=2.0, label="model")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
