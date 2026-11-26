"""Shared pytest fixtures: synthetic weather + demand, deterministic."""

from __future__ import annotations

import pandas as pd
import pytest

from demandforecast._compat import dayofyear
from demandforecast.data.synthetic import synthesize_demand


def _synthetic_weather(start: str = "2019-01-01", days: int = 900, seed: int = 7):
    import numpy as np

    dates = pd.date_range(start=start, periods=days, freq="D")
    rng = np.random.default_rng(seed)
    n = len(dates)
    doy = dayofyear(dates)
    annual = np.sin(2 * np.pi * (doy - 5) / 365.25)
    temp = 10 + 9 * annual + rng.normal(0, 1.5, n)
    rad = np.clip(200 + 120 * annual + rng.normal(0, 30, n), 0, 400)
    weather = pd.DataFrame(
        {
            "temp_avg_c": temp,
            "temp_min_c": temp - 4,
            "temp_max_c": temp + 4,
            "sunshine_hours": np.clip(6 + 3 * annual + rng.normal(0, 2, n), 0, 12),
            "global_radiation": rad,
            "wind_speed_avg_ms": np.abs(rng.normal(4, 2, n)),
            "precip_mm": np.clip(rng.normal(2, 3, n), 0, 40),
        },
        index=dates,
    )
    weather.index.name = "date"
    return weather


@pytest.fixture(scope="session")
def weather():
    return _synthetic_weather()


@pytest.fixture(scope="session")
def dataset(weather):
    demand = synthesize_demand(weather, seed=42)
    df = demand.join(weather)
    return df.dropna(subset=["load_gwh"])
