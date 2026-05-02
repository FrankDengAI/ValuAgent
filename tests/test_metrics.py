from __future__ import annotations

import numpy as np
import torch

from valuagent.metrics.calibration import expected_calibration_error
from valuagent.metrics.grading import acc1, boundary_acc1


def test_acc_and_ece():
    y = torch.tensor([0, 1, 1, 3])
    y_hat = torch.tensor([1, 1, 1, 3])
    assert acc1(y_hat, y) == 0.75
    assert boundary_acc1(y_hat, y) == 1.0
    conf = np.array([0.9, 0.9, 0.2, 0.8])
    pred = np.array([0, 1, 2, 3])
    lab = np.array([0, 1, 1, 3])
    ece = expected_calibration_error(conf, pred, lab, n_bins=5)
    assert ece >= 0.0
