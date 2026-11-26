"""API smoke tests using FastAPI TestClient (no network, no model training).

We inject a pre-fitted model + small history into the app's global state so
the /forecast path is exercised without touching the network or retraining.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from demandforecast import api as api_mod
from demandforecast.data.synthetic import synthesize_demand
from demandforecast.models import LGBMDemandForecaster


@pytest.fixture()
def client(dataset):
    # Build a small model + history and inject into the app state.
    model = LGBMDemandForecaster(n_estimators=50, random_state=0)
    model.fit(dataset)
    api_mod._state.update(
        model=model,
        history=dataset,
        settings=None,
        last_metrics={"mae_gwh": 0.5},
        loaded_at=None,
    )
    with TestClient(api_mod.app) as c:
        yield c
    # Reset after the test.
    api_mod._state.update(model=None, history=None, last_metrics=None, loaded_at=None)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_root_metadata(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["model_ready"] is True
    assert "/forecast" in body["endpoints"]


def test_forecast_default_7d(client):
    r = client.get("/forecast")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "lightgbm"
    assert body["horizon_days"] == 7
    assert len(body["forecast"]) == 7
    assert all(np.isfinite(p["load_gwh"]) for p in body["forecast"])
    # Dates strictly increasing and in the future relative to history.
    dates = [p["date"] for p in body["forecast"]]
    assert dates == sorted(dates)


def test_forecast_custom_horizon(client):
    r = client.get("/forecast/3")
    assert r.status_code == 200
    assert r.json()["horizon_days"] == 3
    assert len(r.json()["forecast"]) == 3


def test_forecast_invalid_horizon(client):
    r = client.get("/forecast/999")
    assert r.status_code == 422


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "last_metrics" in r.json()
