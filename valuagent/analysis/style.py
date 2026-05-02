from __future__ import annotations

"""Shared matplotlib styling (low-saturation palette; appendix gallery)."""

PALETTE = {
    "bg": "#f7f7f7",
    "grid": "#d9d9d9",
    "text": "#222222",
    "accent": "#4c72b0",
    "accent2": "#c44e52",
    "accent3": "#55a868",
}


def apply_base_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["text"],
            "text.color": PALETTE["text"],
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )
