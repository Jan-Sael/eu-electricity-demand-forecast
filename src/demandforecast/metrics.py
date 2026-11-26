"""Forecast evaluation metrics.

We report error metrics in the *unit of the target* (GWh) plus the two
relative metrics that make cross-scale comparison meaningful. All metrics
are defined on the out-of-sample (holdout) rows only.
"""

from __future__ import annotations

import numpy as np

from typing import Mapping


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    """Mean absolute percentage error (%). Guarded against zero targets."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < 1e-6, 1e-6, np.abs(y_true))
    return float(100.0 * np.mean(np.abs((y_true - y_pred) / denom)))


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE (%) — unbiased relative to scale."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = 0.5 * (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom < 1e-9, 1e-9, denom)
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denom))


def nse(y_true, y_pred) -> float:
    """Nash–Sutcliffe efficiency. 1 = perfect, 0 = mean predictor, <0 worse."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    var = np.sum((y_true - y_true.mean()) ** 2)
    if var == 0:
        return float("nan")
    return float(1 - np.sum((y_true - y_pred) ** 2) / var)


def evaluate(y_true, y_pred) -> Mapping[str, float]:
    """Bundle of all metrics we care about."""
    return {
        "mae_gwh": mae(y_true, y_pred),
        "rmse_gwh": rmse(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
        "smape_pct": smape(y_true, y_pred),
        "nse": nse(y_true, y_pred),
    }


__all__ = ["mae", "rmse", "mape", "smape", "nse", "evaluate"]
