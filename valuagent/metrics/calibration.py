from __future__ import annotations

import numpy as np


def expected_calibration_error(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """ECE with equal-width bins on max-probability confidence (paper Sec. 4)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        m = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if not np.any(m):
            continue
        acc = np.mean(predictions[m] == labels[m])
        conf = np.mean(confidences[m])
        ece += (np.sum(m) / max(n, 1)) * abs(acc - conf)
    return float(ece)
