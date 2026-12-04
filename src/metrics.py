"""Error metrics for comparing an estimate with the known truth."""

from __future__ import annotations

import numpy as np


def rmse_deg(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Root-mean-square error in degrees."""
    err = np.asarray(estimate) - np.asarray(truth)
    return float(np.rad2deg(np.sqrt(np.mean(err ** 2))))
