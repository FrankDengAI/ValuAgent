from __future__ import annotations

from pathlib import Path

import numpy as np


def render_case_study_strip(
    images: list[np.ndarray],
    titles: list[str],
    probs: np.ndarray,
    intervals: np.ndarray,
    out_path: str | Path,
) -> None:
    """Fig.8 case study strip (paper)."""
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import apply_base_style

    apply_base_style()
    n = len(images)
    fig, ax = plt.subplots(1, n, figsize=(2.6 * n, 3.2), dpi=160)
    if n == 1:
        ax = [ax]
    for i in range(n):
        ax[i].imshow(images[i])
        ax[i].set_title(titles[i], fontsize=9)
        ax[i].axis("off")
        ax[i].text(
            0.02,
            0.02,
            f"p={probs[i].round(2)}\n[{intervals[i,0]:.0f},{intervals[i,1]:.0f}]",
            transform=ax[i].transAxes,
            fontsize=8,
            va="bottom",
        )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
