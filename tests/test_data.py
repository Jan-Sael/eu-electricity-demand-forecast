"""Data layer: synthetic generator contract + loader caching behaviour."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demandforecast.data import load_dataset
from demandforecast.data.synthetic import synthesize_demand


def test_synthesize_shape(weather):
    demand = synthesize_demand(weather, seed=1)
    assert len(demand) == len(weather)
    assert "load_gwh" in demand.columns
    assert (demand["load_gwh"] > 0).all()


def test_synthesize_deterministic(weather):
    a = synthesize_demand(weather, seed=42)
    b = synthesize_demand(weather, seed=42)
    pd.testing.assert_series_equal(a["load_gwh"], b["load_gwh"])


def test_synthesize_respects_annual_seasonality(weather):
    demand = synthesize_demand(weather, seed=3)
    df = demand.join(weather)
    df["month"] = df.index.month
    summer = df.loc[df["month"].isin([6, 7, 8]), "load_gwh"].mean()
    winter = df.loc[df["month"].isin([12, 1, 2]), "load_gwh"].mean()
    # Weather-linked: at least one season should differ materially.
    assert abs(summer - winter) > 1.0


def test_load_dataset_caches(tmp_path, weather, monkeypatch):
    """Second call with same range hits cache (no re-fetch)."""
    from demandforecast import config as cfg
    from demandforecast import data as data_mod

    # Stub the KNMI fetch so the test is hermetic (no network in CI).
    calls = []
    monkeypatch.setattr(
        data_mod,
        "fetch_knmi_daily",
        lambda start, end, station=260, **kw: (calls.append((start, end)), weather)[1],
    )

    monkey_settings = cfg.Settings(
        data_dir=str(tmp_path),
        use_synthetic=True,
        knmi_station="260",
    )
    start, end = "2020-01-01", "2020-06-30"
    df1 = load_dataset(start, end, settings=monkey_settings)
    assert len(df1) > 0
    assert calls and len(calls) == 1  # fetched exactly once

    # Cache file should exist now (written under data_dir/cache).
    cache_files = list(tmp_path.glob("**/*.parquet"))
    assert cache_files, "expected a Parquet cache file"

    df2 = load_dataset(start, end, settings=monkey_settings)
    assert len(df2) == len(df1)
    assert len(calls) == 1  # second call served from cache


def test_load_dataset_requires_range():
    with pytest.raises(ValueError):
        load_dataset("2020-01-01", "2019-01-01")
