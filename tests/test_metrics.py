"""Tests for src/metrics.py (hand-computed values).   Run: python -m pytest tests/test_metrics.py -q"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics


def test_mae_rmse_by_hand():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 17.0, 30.0])   # errors +2, -3, 0
    assert math.isclose(metrics.mae(y, p), 5 / 3)
    assert math.isclose(metrics.rmse(y, p), math.sqrt((4 + 9 + 0) / 3))


def test_phm08_score_by_hand():
    # h = +10 (late): exp(1)-1 ; h = -13 (early): exp(1)-1 ; h = 0: 0
    y = np.array([50.0, 50.0, 50.0])
    p = np.array([60.0, 37.0, 50.0])
    assert math.isclose(metrics.phm08_score(y, p), 2 * (math.e - 1))


def test_phm08_is_asymmetric_late_is_worse():
    y = np.array([50.0])
    assert metrics.phm08_score(y, np.array([60.0])) > metrics.phm08_score(y, np.array([40.0]))


def test_perfect_prediction_is_zero():
    y = np.array([5.0, 80.0, 120.0])
    assert metrics.all_metrics(y, y) == {"MAE": 0.0, "RMSE": 0.0, "PHM08": 0.0}
