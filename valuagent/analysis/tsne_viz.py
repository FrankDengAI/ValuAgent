from __future__ import annotations

from pathlib import Path

import numpy as np


def render_tsne_ddvr(
    z_func: np.ndarray,
    z_cosm: np.ndarray,
    grades: np.ndarray,
    out_path: str | Path,
    *,
    seed: int = 0,
) -> None:
    """Fig.2 style t-SNE panels for DDVR subspaces (paper)."""
    from matplotlib import pyplot as plt
    from sklearn.manifold import TSNE

    from valuagent.analysis.style import PALETTE, apply_base_style

    apply_base_style()
    tsne = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=seed)
    xf = tsne.fit_transform(z_func)
    xc = tsne.fit_transform(z_cosm)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160)
    for a, x, title in zip(ax, [xf, xc], [r"$z_{func}$", r"$z_{cosm}$"]):
        sc = a.scatter(x[:, 0], x[:, 1], c=grades, s=6, cmap="coolwarm", alpha=0.85, linewidths=0)
        a.set_title(title, color=PALETTE["text"])
        fig.colorbar(sc, ax=a, fraction=0.046, pad=0.04, label="grade")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
