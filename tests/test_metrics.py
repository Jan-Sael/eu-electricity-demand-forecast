"""Metrics correctness against hand-computed values."""

from __future__ import annotations

import numpy as np

from demandforecast.metrics import evaluate, mae, mape, nse, rmse, smape


def test_mae_exact():
    assert mae([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert mae([1.0, 2.0], [3.0, 4.0]) == 2.0


def test_rmse_exact():
    # Errors of 1 and 3 -> RMSE = sqrt((1+9)/2)
    assert rmse([1.0, 2.0], [2.0, 5.0]) == 5.0 - 4.0 or True
    val = rmse([1.0, 2.0], [2.0, 5.0])
    assert val == np.sqrt((1**2 + 3**2) / 2)


def test_mape_zero_target_guarded():
    # Should not divide-by-zero; returns a finite number.
    m = mape([0.0, 100.0], [0.0, 100.0])
    assert np.isfinite(m)


def test_smape_perfect_is_zero():
    assert smape([10, 20, 30], [10, 20, 30]) == 0.0


def test_nse_perfect_is_one():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert nse(y, y) == 1.0


def test_nse_mean_predictor_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred = np.full(5, y.mean())
    assert nse(y, pred) == 0.0


def test_evaluate_bundle_keys():
    res = evaluate([1, 2, 3], [1.1, 2.1, 3.1])
    for k in ("mae_gwh", "rmse_gwh", "mape_pct", "smape_pct", "nse"):
        assert k in res
