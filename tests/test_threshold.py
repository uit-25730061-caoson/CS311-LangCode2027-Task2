import numpy as np
import pytest

from src.slices import safety_arrays
from src.threshold import youden_threshold


def test_separable_scores_give_perfect_j():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.9])
    t, j = youden_threshold(y, p)
    assert j == 100.0
    assert 0.2 < t <= 0.7


def test_threshold_matches_safety_formula():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.35 * y + rng.normal(0.4, 0.2, 500), 0, 1)
    t, j = youden_threshold(y, p)
    gold = np.where(y == 1, "U", "S")
    pred = np.where(p >= t, "U", "S")
    assert safety_arrays(gold, pred)["score"] == pytest.approx(j, abs=0.01)
    # no other threshold on the grid does better
    best_grid = max(safety_arrays(gold, np.where(p >= c, "U", "S"))["score"] for c in np.unique(p))
    assert j >= best_grid - 1e-9


def test_single_class_rejected():
    with pytest.raises(ValueError):
        youden_threshold(np.array([1, 1]), np.array([0.2, 0.8]))
