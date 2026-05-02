from __future__ import annotations

from pathlib import Path

import numpy as np


def render_appendix_defect_gallery(cells: int = 12, out_path: str | Path = "outputs/figA1.png") -> None:
    """Fig.A1 appendix gallery scaffold (3×4 cells, P1–P4 subpanels)."""
    from matplotlib import pyplot as plt

    from valuagent.analysis.style import PALETTE, apply_base_style

    apply_base_style()
    rows, cols = 3, 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2), dpi=170)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            img = np.clip(np.random.randn(64, 64, 3) * 0.15 + 0.5, 0, 1)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(PALETTE["grid"])
                spine.set_linewidth(0.8)
            ax.set_title("P1 raw | P2 zoom | P3 saliency | P4 readout", fontsize=7, color=PALETTE["text"])
    fig.suptitle("Appendix qualitative defect gallery (scaffold)", fontsize=11, y=0.995)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
