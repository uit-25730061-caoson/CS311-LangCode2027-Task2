"""Decision-threshold selection for the Safety Score (Youden's J)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def youden_threshold(y_unsafe: np.ndarray, p_unsafe: np.ndarray) -> Tuple[float, float]:
    """Return (threshold, J in 0-100) maximising R_U + R_S - 1, predicting U when p >= threshold.

    Pick the threshold on OOF or dev predictions only, never on dev-test/test.
    """
    y = np.asarray(y_unsafe).astype(int)
    p = np.asarray(p_unsafe, dtype=float)
    n_u, n_s = int(y.sum()), int((1 - y).sum())
    if n_u == 0 or n_s == 0:
        raise ValueError("Need both classes to choose a threshold.")
    order = np.argsort(-p, kind="mergesort")
    p_sorted, y_sorted = p[order], y[order]
    tp = np.cumsum(y_sorted)              # unsafe predicted U if threshold <= p_sorted[i]
    fp = np.cumsum(1 - y_sorted)
    j = tp / n_u - fp / n_s
    # only cut between distinct probability values
    valid = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    j = np.where(valid, j, -np.inf)
    i = int(np.argmax(j))
    return float(p_sorted[i]), round(100.0 * max(0.0, float(j[i])), 2)
