"""Feature engineering for electricity-demand forecasting.

The design goal is to encode *explainable, physical* drivers of demand, plus
lag/rolling encodings of the target so tree models can exploit recency. All
features are built **causally** (using only information available at/after
``t``'s feature timestamp when predicting ``t``'s demand) — no look-ahead.

Feature groups
--------------
calendar      day-of-week, month, week, quarter, is_weekend, is_holiday-ish
temperature   temp min/avg/max, heating & cooling degree days (base 15/22 C)
radiation     sunshine hours, global radiation, clearness proxy
wind          mean wind speed, gust
target_lags   lag_1..lag_14 (daily), lag_7/14 (weekly)
target_roll   7/30-day rolling mean/std of load, rolling same-dow mean
trend         rolling deviation of load from its trailing mean (slow trend)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._compat import dayofweek, dayofyear

HEATING_BASE_C = 15.0
COOLING_BASE_C = 22.0


def build_features(
    df: pd.DataFrame,
    horizon: int = 7,
    fill_lags: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` with the full feature matrix appended.

    ``df`` must be indexed by a DatetimeIndex named ``date`` and contain
    ``load_gwh`` plus the KNMI weather columns. Features that reference the
    future of the series (lags/rollings) are computed with ``shift`` so that
    row ``t`` only uses rows ``<= t-1`` — safe for backtesting.

    Parameters
    ----------
    horizon: longest lead we ever predict; lags beyond this are unnecessary.
    fill_lags: forward-fill the initial NaN lags (use only for a single
        *predict* call after training, never for backtest training rows).
    """
    out = df.copy()
    idx = out.index

    # --- calendar --------------------------------------------------------
    dow_arr = dayofweek(idx).astype(np.int64)
    out["dow"] = dow_arr
    out["month"] = idx.month.astype(int)
    out["week_of_year"] = idx.isocalendar().week.astype(int)
    out["quarter"] = idx.quarter.astype(int)
    out["year"] = idx.year.astype(int)
    out["is_weekend"] = (dow_arr >= 5).astype(int)
    # Day-of-year as two Fourier terms (smooth annual seasonality).
    doy = dayofyear(idx)
    out["annual_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["annual_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * dow_arr / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow_arr / 7)

    # --- temperature / degree days ---------------------------------------
    if "temp_avg_c" in out:
        out["temp_avg"] = out["temp_avg_c"]
        out["temp_min"] = out.get("temp_min_c", out["temp_avg_c"])
        out["temp_max"] = out.get("temp_max_c", out["temp_avg_c"])
        out["temp_range"] = out["temp_max"] - out["temp_min"]
        out["heating_degree_days"] = np.clip(HEATING_BASE_C - out["temp_avg"], 0.0, None)
        out["cooling_degree_days"] = np.clip(out["temp_avg"] - COOLING_BASE_C, 0.0, None)
    else:
        for c in ("temp_avg", "temp_min", "temp_max", "temp_range",
                  "heating_degree_days", "cooling_degree_days"):
            out[c] = np.nan

    # --- radiation / sunshine --------------------------------------------
    if "global_radiation" in out:
        out["global_radiation"] = out["global_radiation"]
    else:
        out["global_radiation"] = np.nan
    if "sunshine_hours" in out:
        out["sunshine_hours"] = out["sunshine_hours"]
        # Clearness proxy: fraction of max possible sunshine (12h at summer solstice).
        out["clearness"] = (out["sunshine_hours"] / 12.0).clip(0, 1)
    else:
        out["sunshine_hours"] = np.nan
        out["clearness"] = np.nan
    out["radiation_x_sunshine"] = out["global_radiation"] * out["sunshine_hours"]

    # --- wind -------------------------------------------------------------
    if "wind_speed_avg_ms" in out:
        out["wind_speed_avg"] = out["wind_speed_avg_ms"]
        out["wind_speed_sq"] = out["wind_speed_avg_ms"] ** 2
    else:
        out["wind_speed_avg"] = np.nan
        out["wind_speed_sq"] = np.nan

    # --- target lags / rollings (causal) ---------------------------------
    load = out["load_gwh"]
    for lag in (1, 2, 3, 7, 14, 28):
        if lag <= max(28, horizon):
            out[f"load_lag_{lag}"] = load.shift(lag)
    # Weekly lags aligned to same day-of-week.
    out["load_lag_7"] = load.shift(7)
    out["load_lag_14"] = load.shift(14)

    out["load_roll_7_mean"] = load.rolling(7, min_periods=1).mean().shift(1)
    out["load_roll_7_std"] = load.rolling(7, min_periods=1).std().shift(1)
    out["load_roll_30_mean"] = load.rolling(30, min_periods=1).mean().shift(1)
    out["load_roll_30_std"] = load.rolling(30, min_periods=1).std().shift(1)

    # Rolling mean of the *same day-of-week* over the trailing 4 weeks.
    dow_series = pd.Series(dow_arr, index=idx)
    same_dow = load.groupby(dow_series).transform(lambda s: s.shift(1).rolling(28, min_periods=4).mean())
    out["load_same_dow_mean"] = same_dow

    # Slow trend / momentum: deviation of the most recent value from trailing mean.
    out["load_mom_7"] = load.shift(1) - load.rolling(7, min_periods=1).mean().shift(1)
    out["load_mom_30"] = load.shift(1) - load.rolling(30, min_periods=1).mean().shift(1)

    if fill_lags:
        for col in out.columns:
            if col.startswith("load_lag") or col.startswith("load_roll") or col.startswith("load_mom") or col == "load_same_dow_mean":
                out[col] = out[col].ffill()

    return out


def feature_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Names of the columns usable as model features.

    Returns the canonical ``FEATURE_COLUMNS`` that actually exist in ``df``,
    in a fixed order. The raw weather columns (``temp_avg_c`` etc.) are
    deliberately *not* features — their derived counterparts (``temp_avg``,
    ``temp_range``, ...) are, so the feature set is identical whether rows
    come from :func:`build_features` or from the forecaster's ``_future_row``
    (which only ever constructs the canonical names).
    """
    exclude = {e for e in exclude} if exclude else set()
    exclude.add("load_gwh")
    cols = [c for c in FEATURE_COLUMNS if c in df.columns and c not in exclude]
    return cols


FEATURE_COLUMNS: tuple[str, ...] = (
    # calendar
    "dow", "month", "week_of_year", "quarter", "year", "is_weekend",
    "annual_sin", "annual_cos", "dow_sin", "dow_cos",
    # temperature / degree days
    "temp_avg", "temp_min", "temp_max", "temp_range",
    "heating_degree_days", "cooling_degree_days",
    # radiation / sunshine
    "global_radiation", "sunshine_hours", "clearness", "radiation_x_sunshine",
    # wind
    "wind_speed_avg", "wind_speed_sq",
    # target lags (causal)
    "load_lag_1", "load_lag_2", "load_lag_3",
    "load_lag_7", "load_lag_14", "load_lag_28",
    # rolling / trend (all causal: shifted or trailing)
    "load_roll_7_mean", "load_roll_7_std",
    "load_roll_30_mean", "load_roll_30_std",
    "load_same_dow_mean", "load_mom_7", "load_mom_30",
)


__all__ = ["build_features", "feature_columns", "FEATURE_COLUMNS",
            "HEATING_BASE_C", "COOLING_BASE_C"]
