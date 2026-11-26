"""Unit tests for feature engineering (causality + correctness)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demandforecast.features import build_features, feature_columns


def test_build_features_shape(dataset):
    out = build_features(dataset)
    assert len(out) == len(dataset)
    # Core feature columns present.
    for col in ("dow", "month", "is_weekend", "heating_degree_days",
                "load_lag_7", "load_roll_7_mean", "annual_sin"):
        assert col in out.columns, f"missing feature {col}"


def test_no_lookahead_in_lags(dataset):
    """Row t's lag_1 must equal load at t-1, never t or later."""
    out = build_features(dataset)
    # Pick a middle row to avoid edges.
    ts = dataset.index[len(dataset) // 2]
    expected = dataset.loc[ts - pd.Timedelta(days=1), "load_gwh"]
    got = out.loc[ts, "load_lag_1"]
    assert got == pytest.approx(expected, rel=1e-9)


def test_degree_days_nonnegative(dataset):
    out = build_features(dataset)
    assert (out["heating_degree_days"] >= 0).all()
    assert (out["cooling_degree_days"] >= 0).all()


def test_feature_columns_exclude_target(dataset):
    out = build_features(dataset)
    cols = feature_columns(out)
    assert "load_gwh" not in cols
    assert "date" not in cols
    assert "dow" in cols


def test_features_deterministic(dataset):
    a = build_features(dataset)
    b = build_features(dataset)
    pd.testing.assert_frame_equal(a, b)


def test_roll_mean_not_including_current(dataset):
    """load_roll_7_mean at row t must use rows strictly before t (shifted)."""
    out = build_features(dataset)
    ts = dataset.index[100]
    # The rolling mean was shifted by 1, so at ts it reflects up to ts-1.
    prior = dataset.loc[: ts - pd.Timedelta(days=1), "load_gwh"].tail(7).mean()
    assert out.loc[ts, "load_roll_7_mean"] == pytest.approx(prior, rel=1e-6)
