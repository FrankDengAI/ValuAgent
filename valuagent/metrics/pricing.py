from __future__ import annotations

import numpy as np


def price_mae_by_brand_clip(
    y_price: np.ndarray,
    y_hat_price: np.ndarray,
    brand: np.ndarray,
    lo_q: float = 0.01,
    hi_q: float = 0.99,
) -> float:
    """MAE after per-brand quantile clipping (paper Sec. 4)."""
    err = []
    for b in np.unique(brand):
        m = brand == b
        yb = y_price[m]
        yhb = y_hat_price[m]
        if yb.size == 0:
            continue
        lo, hi = np.quantile(yb, [lo_q, hi_q])
        clip = (yb >= lo) & (yb <= hi)
        if clip.sum() == 0:
            continue
        err.append(np.mean(np.abs(yb[clip] - yhb[clip])))
    return float(np.mean(err)) if err else float("nan")
