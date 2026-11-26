"""Walk-forward (origin) backtesting.

We evaluate **honestly**: for each model we train on everything up to time
``t``, predict the next ``horizon`` days, then roll the window forward by one
step (dynamic forecasting). Predictions are always made strictly out-of-time.

Metrics are computed on the pooled out-of-sample forecast rows and compared
against the seasonal-naive baseline. This is the number the README reports.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .config import Settings
from .metrics import evaluate
from .models.baseline import SeasonalNaive


@dataclass
class ModelResult:
    name: str
    metrics: dict[str, float]
    n_forecasts: int


def walk_forward_evaluate(
    df: pd.DataFrame,
    horizon: int = 7,
    val_fraction: float = 0.2,
    min_train_days: int = 730,
    retrain_step: int = 7,
    models: Sequence[str] | None = None,
    settings: Settings | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Dynamic origin backtest over the validation slice.

    Parameters
    ----------
    df: full dataset (demand + weather), indexed by date, ascending.
    horizon: days to forecast per origin.
    val_fraction: fraction of the tail of the series used as the validation zone.
    min_train_days: minimum training history before the first origin.
    retrain_step: retrain every N origins (dynamic); 1 = retrain every origin.
    models: which models to evaluate. Defaults to all available.
    """
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")].reset_index()
    df = df.rename(columns={"index": "date"}).set_index("date")
    df = df.dropna(subset=["load_gwh"])

    n = len(df)
    split = int(n * (1 - val_fraction))
    if split <= min_train_days:
        raise ValueError("Not enough data for backtesting; need more rows.")

    train_base = df.iloc[:split]
    val_zone = df.iloc[split:]

    model_names = models or _available_models()
    results: dict[str, dict[str, list]] = {
        m: {"true": [], "pred": []} for m in (*model_names, "seasonal_naive")
    }

    # Baseline prediction across the validation zone (one-shot, no retrain).
    base = SeasonalNaive()

    origins: list[pd.Timestamp] = []
    last = val_zone.index[-1]
    cursor = val_zone.index[0]
    while cursor <= last:
        origins.append(cursor)
        cursor = cursor + pd.Timedelta(days=retrain_step)

    fitted: dict[str, object] = {}
    for i, origin in enumerate(origins):
        # Everything strictly known at this origin: training data plus the
        # validation-zone actuals observed so far (as in live operation).
        history = df.loc[: origin - pd.Timedelta(days=1)].tail(2000)

        # (Re)train models at every origin (dynamic) to keep it honest.
        for mname in model_names:
            model = _make_model(mname, settings)
            model.fit(history)
            fitted[mname] = model

        # Forecast the next `horizon` days for each origin. The model trains
        # strictly before `origin`, so `origin` itself is the first forecast day.
        target_window = val_zone[origin:].head(horizon)
        true_vals = target_window["load_gwh"]

        for mname in model_names:
            model = fitted[mname]
            pred = model.predict_future(history, horizon=horizon)
            # Align to the true window (by position).
            pred = pred.iloc[: len(true_vals)]
            true_arr = true_vals.values
            pred_arr = pred.values
            results[mname]["true"].extend(np.asarray(true_arr, dtype=float).tolist())
            results[mname]["pred"].extend(np.asarray(pred_arr, dtype=float).tolist())

        # Baseline at this origin: anchor on the last point strictly before the origin.
        known = df["load_gwh"].loc[: origin - pd.Timedelta(days=1)]
        b_pred = base.predict(known, horizon=horizon).iloc[: len(true_vals)]
        b_true = target_window["load_gwh"].values
        results["seasonal_naive"]["true"].extend(b_true.tolist())
        results["seasonal_naive"]["pred"].extend(np.asarray(b_pred.values, dtype=float).tolist())

    # Aggregate metrics.
    rows: list[dict] = []
    for mname in model_names:
        true = np.asarray(results[mname]["true"], dtype=float)
        pred = np.asarray(results[mname]["pred"], dtype=float)
        if len(true) == 0:
            continue
        rows.append({
            "model": mname,
            "mae_gwh": _safe(lambda: evaluate(true, pred)["mae_gwh"]),
            "rmse_gwh": _safe(lambda: evaluate(true, pred)["rmse_gwh"]),
            "mape_pct": _safe(lambda: evaluate(true, pred)["mape_pct"]),
            "smape_pct": _safe(lambda: evaluate(true, pred)["smape_pct"]),
            "nse": _safe(lambda: evaluate(true, pred)["nse"]),
            "n_forecasts": len(true),
        })
    # Baseline row.
    true = np.asarray(results["seasonal_naive"]["true"], dtype=float)
    pred = np.asarray(results["seasonal_naive"]["pred"], dtype=float)
    if len(true):
        rows.append({
            "model": "seasonal_naive",
            "mae_gwh": _safe(lambda: evaluate(true, pred)["mae_gwh"]),
            "rmse_gwh": _safe(lambda: evaluate(true, pred)["rmse_gwh"]),
            "mape_pct": _safe(lambda: evaluate(true, pred)["mape_pct"]),
            "smape_pct": _safe(lambda: evaluate(true, pred)["smape_pct"]),
            "nse": _safe(lambda: evaluate(true, pred)["nse"]),
            "n_forecasts": len(true),
        })

    table = pd.DataFrame(rows).sort_values("rmse_gwh").reset_index(drop=True)
    if verbose:
        _print_report(table)
    return table


def _available_models() -> list[str]:
    names = ["lightgbm"]
    from . import models as _m
    if _m.NBeatsForecaster is not None:
        names.append("nbeats")
    return names


def _make_model(name: str, settings: Settings | None):
    from . import models as _m
    s = settings or Settings.from_env()
    if name == "lightgbm":
        return _m.LGBMDemandForecaster()
    if name == "nbeats":
        return _m.NBeatsForecaster(
            epochs=min(60, s.forecast_horizon * 8), random_state=s.seed
        )
    raise ValueError(f"Unknown model: {name}")


def _safe(fn):
    try:
        return float(fn())
    except Exception:
        return float("nan")


def _print_report(table: pd.DataFrame) -> None:
    import sys
    sys.stdout.write("\n" + "=" * 64 + "\n")
    sys.stdout.write("  Walk-forward backtest (dynamic, out-of-sample)\n")
    sys.stdout.write("=" * 64 + "\n")
    for _, row in table.iterrows():
        sys.stdout.write(
            f"  {row['model']:>12}: RMSE={row['rmse_gwh']:.3f} GWh  "
            f"MAPE={row['mape_pct']:.2f}%  sMAPE={row['smape_pct']:.2f}%  "
            f"N={int(row['n_forecasts'])}\n"
        )
    best = table.iloc[0]
    sys.stdout.write("-" * 64 + "\n")
    sys.stdout.write(f"  Best model (lowest RMSE): {best['model']}\n")
    sys.stdout.write("=" * 64 + "\n\n")


def save_results(table: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    table.to_json(path, orient="records", indent=2)


__all__ = ["walk_forward_evaluate", "ModelResult", "save_results"]
