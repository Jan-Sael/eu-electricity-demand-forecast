"""Model tests: fit/predict contracts, sanity, and beat-baseline.

These run on the synthetic dataset (no keys, no network) and keep the CI
green while proving the pipeline end-to-end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demandforecast.metrics import mae, rmse
from demandforecast.models import LGBMDemandForecaster, SeasonalNaive


def test_seasonal_naive_horizon(dataset):
    base = SeasonalNaive(season=7)
    pred = base.predict(dataset["load_gwh"], horizon=7)
    assert len(pred) == 7
    assert np.isfinite(pred).all()


def test_lightgbm_fit_predict_insample(dataset):
    model = LGBMDemandForecaster(n_estimators=200, random_state=0)
    model.fit(dataset)
    pred = model.predict(dataset)
    assert len(pred) == len(dataset)
    # In-sample it should be very accurate.
    assert rmse(dataset["load_gwh"].dropna().values, pred.dropna().values) < 3.0


def test_lightgbm_beats_naive_out_of_sample(dataset):
    """On a holdout slice, LightGBM must beat the seasonal-naive baseline."""
    train = dataset.iloc[:-120]
    test = dataset.iloc[-120:]

    model = LGBMDemandForecaster(n_estimators=400, random_state=0)
    model.fit(train)
    pred = model.predict(test)
    pred = pred.iloc[-120:]
    truth = test["load_gwh"].iloc[-120:]

    base = SeasonalNaive(season=7)
    naive_pred = base.predict(train["load_gwh"], horizon=120).iloc[-120:]

    ml_rmse = rmse(truth.values, pred.values)
    naive_rmse = rmse(truth.values, naive_pred.values)
    assert ml_rmse < naive_rmse, (
        f"LightGBM ({ml_rmse:.3f}) should beat seasonal naive ({naive_rmse:.3f}) "
        "on the synthetic (learnable) signal."
    )


def test_lightgbm_predict_future_shape(dataset):
    model = LGBMDemandForecaster(n_estimators=200, random_state=0)
    model.fit(dataset)
    pred = model.predict_future(dataset, horizon=7)
    assert len(pred) == 7
    # Future index must be strictly after the history.
    assert pred.index.min() > dataset.index.max()
    assert np.isfinite(pred).all()


def test_lightgbm_feature_importance(dataset):
    model = LGBMDemandForecaster(n_estimators=200, random_state=0)
    model.fit(dataset)
    imp = model.feature_importance()
    assert len(imp) > 0
    # Temperature-driven signal should rank weather features highly.
    top = imp.head(20)
    assert any("temp" in c or "radiation" in c or "load_lag" in c for c in top.index)


@pytest.mark.neural
def test_nbeats_smoke(dataset):
    from demandforecast.models import NBeatsForecaster

    if NBeatsForecaster is None:
        pytest.skip("torch not installed")
    model = NBeatsForecaster(lookback=60, horizon=7, epochs=5, random_state=0)
    model.fit(dataset)
    pred = model.predict_future(dataset, horizon=7)
    assert len(pred) == 7
    assert np.isfinite(pred).all()
