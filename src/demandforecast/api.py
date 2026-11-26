"""FastAPI service exposing the demand forecaster.

Endpoints
---------
GET /health        liveness probe
GET /              service metadata
GET /forecast      7-day demand forecast
GET /forecast/{n}  n-day demand forecast (1 <= n <= 30)
GET /metrics       last training/evaluation metrics (if any)

The service loads (and caches) a fitted model on first request. Training is
expensive, so in production you would train offline (``make train``) and load
the artifact; here we train lazily from the cached dataset for self-containment.
"""

from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import __version__
from .config import Settings
from .data import load_dataset
from .features import build_features, feature_columns
from .models import LGBMDemandForecaster

app = FastAPI(
    title="EU Electricity Demand Forecaster",
    description=(
        "End-to-end ML pipeline forecasting EU (NL) electricity demand 7 days "
        "ahead. Target: ENTSO-E actual total load; features: KNMI weather + "
        "calendar + causal lags. Models: seasonal naive -> LightGBM -> N-BEATS."
    ),
    version=__version__,
)

_state: dict[str, Any] = {
    "model": None,
    "history": None,
    "settings": None,
    "last_metrics": None,
    "loaded_at": None,
}


class ForecastPoint(BaseModel):
    date: str
    load_gwh: float


class ForecastResponse(BaseModel):
    model: str
    horizon_days: int
    as_of: str
    generated_at: str
    forecast: list[ForecastPoint]
    metrics: dict[str, float] | None = None


def _settings() -> Settings:
    return _state["settings"] or Settings.from_env()


def _ensure_loaded() -> None:
    """Lazily load dataset + train a LightGBM model (cached in-process)."""
    if _state["model"] is not None and _state["history"] is not None:
        return

    s = _settings()
    settings = s

    # Determine a lookback window (default ~3 years, capped for speed).
    today = pd.Timestamp.now().normalize()
    end = today - pd.Timedelta(days=1)  # avoid partial current day
    lookback = pd.Timedelta(days=3 * 365)
    start = end - lookback

    df = load_dataset(start, end, settings=settings)
    df = df.dropna(subset=["load_gwh"])
    if len(df) < 400:
        raise HTTPException(
            status_code=503,
            detail=(
                "Insufficient cached data to train. Run `make ingest` (or set "
                "USE_SYNTHETIC=true for the self-contained demo) and restart."
            ),
        )

    model = LGBMDemandForecaster()
    model.fit(df)
    _state.update(
        model=model,
        history=df,
        settings=settings,
        last_metrics=None,
        loaded_at=time.time(),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": app.title,
        "version": __version__,
        "model_ready": _state["model"] is not None,
        "endpoints": ["/forecast", "/forecast/{n}", "/health", "/metrics"],
    }


@app.get("/forecast", response_model=ForecastResponse)
def forecast(days: int = 7) -> ForecastResponse:
    """Return a demand forecast for the next ``days`` days."""
    if days < 1 or days > 30:
        raise HTTPException(status_code=422, detail="days must be between 1 and 30.")
    _ensure_loaded()

    model: LGBMDemandForecaster = _state["model"]  # type: ignore
    history: pd.DataFrame = _state["history"]  # type: ignore
    horizon = days

    pred = model.predict_future(history, horizon=horizon)
    points = [
        ForecastPoint(date=str(ts.date()), load_gwh=float(pred.iloc[i]))
        for i, ts in enumerate(pred.index)
    ]
    return ForecastResponse(
        model=model.name,
        horizon_days=horizon,
        as_of=str(history.index[-1].date()),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        forecast=points,
        metrics=_state["last_metrics"],
    )


@app.get("/forecast/{n}", response_model=ForecastResponse)
def forecast_n(n: int) -> ForecastResponse:
    return forecast(days=n)


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return {
        "last_metrics": _state["last_metrics"],
        "loaded_at": _state["loaded_at"],
        "note": "Metrics are populated after running `make evaluate`.",
    }


__all__ = ["app", "ForecastResponse", "ForecastPoint"]
