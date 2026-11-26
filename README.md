<div align="center">

# ⚡ EU Electricity Demand Forecast

**End-to-end ML pipeline for 7-day commodity (electricity) demand forecasting**

`Python · LightGBM · N-BEATS · FastAPI · Docker · CI`

[![CI](https://github.com/Jan-Sael/eu-electricity-demand-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Jan-Sael/eu-electricity-demand-forecast/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://docs.python.org/3/)
[![model](https://img.shields.io/badge/model-LightGBM%20%7C%20N-BEATS-orange)](#model-ladder)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

---

## The problem

Day-ahead electricity prices move with **demand**, and demand is driven by
**weather** (temperature, radiation) and **calendar effects** (weekends,
holidays, seasons). This project builds a production-shaped pipeline that
forecasts **EU (Netherlands) electricity demand 7 days ahead** from daily
weather + calendar features, and serves it behind a REST API.

Why demand, not price? Demand is the *exogenous driver* of the commodity —
it is explainable, feature-importance is meaningful, and it is the signal a
trader or generator actually reasons about.

## Results (walk-forward backtest)

Strict out-of-sample evaluation: the model is **retrained at every origin**
on data available *up to that origin*, then scored on the following 7 days.
No lookahead — validation-zone actuals only enter training after they are
"observed".

| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | sMAPE (%) | NSE | Forecasts |
|---|---|---|---|---|---|---|
| **LightGBM** | **2.78** | **3.56** | **3.28** | **3.21** | **0.968** | 439 |
| Seasonal Naive (baseline) | 3.18 | 3.96 | 3.74 | 3.68 | 0.960 | 439 |

**LightGBM beats the naive baseline by ~10% RMSE** (3.56 vs 3.96 GWh) and
~0.5 pts MAPE — a consistent, honest lift on ~100 GWh/day load levels.
(Backtest window: Jan 2020 – Dec 2025, 2,191 daily rows, real KNMI weather
+ synthetic demand calibrated to it; see [Data sources](#data-sources).)

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        KNMI["KNMI daily weather<br/>(station 260, De Bilt)<br/>free, no API key"]
        ENTSOE["ENTSO-E Transparency<br/>Total Load (A16)<br/>free API token"]
        SYN["Synthetic demand<br/>generator (no-key fallback)"]
    end

    subgraph Ingest["Ingest & Cache"]
        PARQUET[("Parquet cache<br/>data/*.parquet")]
    end

    subgraph Features["Feature engineering"]
        CAL["Calendar<br/>dow/month/quarter/<br/>year, weekend, Fourier"]
        WX["Weather transforms<br/>HDD/CDD, temperature<br/>range, radiation"]
        LAG["Recursive lags &<br/>rolling stats<br/>(recomputed at serve time)"]
    end

    subgraph TrainEval["Train & Evaluate"]
        WF["Walk-forward loop<br/>retrain at every origin<br/>7-day horizon"]
        METRICS["Metrics: MAE · RMSE<br/>MAPE · sMAPE · NSE"]
        BASE["Seasonal Naive<br/>baseline"]
    end

    subgraph Serve["Serve"]
        API["FastAPI<br/>/forecast · /forecast/daily<br/>/metrics · /health"]
        MODEL["Loaded model<br/>(cached dataset)"]
    end

    KNMI --> PARQUET
    ENTSOE --> PARQUET
    SYN --> PARQUET
    PARQUET --> CAL & WX & LAG
    CAL & WX & LAG --> WF
    WF --> METRICS
    CAL & WX --> MODEL
    MODEL --> API
    BASE --> METRICS
```

```mermaid
flowchart TD
    A["Day 0: known history<br/>(load + weather)"] --> B["Origin T"]
    B --> C["Train window:<br/>history up to T-1<br/>(max 2,000 rows)"]
    C --> D["Fit LightGBM"]
    D --> E["Forecast T+1 … T+7<br/>(recursive: preds feed lags)"]
    E --> F["Score vs actuals<br/>at T+1 … T+7"]
    F --> G["Origin T+1:<br/>retrain on T's actuals"]
    G -.-> D
```

## Pipeline stages

| Stage | What happens | Where |
|---|---|---|
| **Ingest** | KNMI daily CSV (self-describing query endpoint) + ENTSO-E Total Load → deduplicated, sorted, Parquet-cached. Synthetic fallback when no token. | `src/demandforecast/data/` |
| **Features** | Calendar (day/month/quarter/Fourier), weather transforms (HDD/CDD, temperature range), **recursive lag & rolling features** that are recomputed at serve time — no lookahead. | `src/demandforecast/features.py` |
| **Train / Evaluate** | Strict walk-forward: retrain at every origin, 7-day horizon, seasonal-naive baseline, metrics table. | `src/demandforecast/evaluate.py` |
| **Serve** | FastAPI, model lazily trained on first request from the cached dataset. | `src/demandforecast/api.py` |

## Quickstart

```bash
# 1. Set up (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the test suite (synthetic data only — no network, no keys)
pytest

# 3a. Synthetic demo (zero credentials):
python -m demandforecast ingest --start 2024-01-01 --end 2025-12-31
python -m demandforecast evaluate --start 2024-01-01 --end 2025-12-31 --horizon 7

# 3b. Real data (KNMI weather is keyless; demand needs a free ENTSO-E token):
cp .env.example .env   # fill ENTSOE_TOKEN
python -m demandforecast ingest --start 2020-01-01 --end 2025-12-31
python -m demandforecast evaluate --start 2020-01-01 --end 2025-12-31 --horizon 7

# 4. Serve the API
python -m demandforecast serve --port 8000
curl -s localhost:8000/forecast | python -m json.tool
```

### Docker

```bash
docker build -t demandforecast .
docker run --rm -p 8000:8000 demandforecast
```

## Model ladder

1. **Seasonal Naive** — last same-day-of-week value. The honest baseline; any model must beat it.
2. **LightGBM** — gradient-boosted trees over the full feature matrix; recursive 7-day forecasting with lag/rolling features recomputed from its own predictions.
3. **N-BEATS** — pure-Python neural additive forecasters (optional `torch`); the differentiator for interview discussion about deep time-series models. Guarded import — the pipeline runs without it.

## Data sources

| Source | What | Key? |
|---|---|---|
| [KNMI](https://www.knmi.nl/) daily weather | `temp`, `wind`, `sunshine`, `radiation`, `precip` — station 260 (De Bilt), data back to 1901 | none |
| [ENTSO-E Transparency](https://transparency.entsoe.eu/) | Total Load per bidding zone (`processType=A16`, e.g. `10YNL----------L`) | free token |
| Synthetic generator | Gaussian-process-ish demand calibrated to real weather; guarantees the full stack runs in CI with zero credentials | n/a |

## Testing & CI

- **Hermetic tests**: the whole suite runs on synthetic data with monkeypatched
  caches — no network, no credentials, no disk assumptions. `29 passed, 1 skipped`
  (skip = optional torch path).
- **GitHub Actions**: matrix over Python 3.11/3.12, pytest + ruff, Docker build check.

## Repository layout

```
src/demandforecast/
├── cli.py            # ingest / evaluate / serve
├── api.py            # FastAPI service
├── evaluate.py       # walk-forward backtest (strict, no lookahead)
├── features.py       # feature matrix + recursive lag/rolling builder
├── metrics.py        # MAE / RMSE / MAPE / sMAPE / NSE
├── config.py         # env-driven Settings
├── data/             # knmi.py · entsoe.py · synthetic.py · cache
└── models/           # baseline.py · lightgbm.py · nbeats.py
tests/                # hermetic pytest suite
docs/decisions/       # architecture decision records
```

## Design decisions (short version)

- **Demand, not price** — price is the residual; demand is the driver.
- **Walk-forward, not k-fold** — time series must be split chronologically; we go further and retrain at every origin so training always includes the validation-zone actuals once observed.
- **Explicit feature contract** — `feature_columns()` is the single source of truth; train/serve use the identical column set.
- **Synthetic fallback by default** — the pipeline is demoable on a laptop in 60 seconds; real data is one env var away.

## Roadmap / honest limitations

- Single zone (NL). Multi-zone (DE/BE/FR) would need per-zone targets and
  cross-zone price features.
- No holiday-calendar features yet (KNMI/ENTSO-E don't expose them; a
  holiday package would close that gap).
- No probabilistic forecasts yet — quantile output (LightGBM) is the natural
  next step for P10/P50/P90 bands.
- N-BEATS is optional (disk-friendly environments skip torch entirely).

## License

MIT — see [LICENSE](LICENSE).
