# ADR-002: Synthetic demand fallback (zero-credential operation)

**Date:** 2026-11
**Status:** Accepted

## Context

Two of our three data sources require credentials or registrations:
ENTSO-E needs a free but human-approved API token, and a fresh clone must
be able to run the entire stack (tests, demo, Docker) without any of them.
A hard dependency on an external API makes CI flaky, the onboarding curve
steep, and the pipeline untestable offline.

## Decision

`load_dataset()` tries sources in order:

1. **Real weather (KNMI)** — keyless, always available.
2. **Real demand (ENTSO-E)** — when `ENTSOE_TOKEN` is set.
3. **Synthetic demand** — a deterministic generator seeded by the actual
   weather (temperature-driven load, annual/weekly seasonality, noise),
   so even the synthetic path is *weather-grounded* and feature-relevant.

The synthetic path is opt-in via `USE_SYNTHETIC=true` for CI and local
dev, and the *default* whenever no token is configured. Tests always
force the synthetic path and monkeypatch any cache.

## Consequences

- **Pro:** The whole project is demoable in <60s on any machine; CI never
  touches the network for data.
- **Pro:** Synthetic demand inherits real weather variation, so model
  behavior (feature importance, weather response) is representative.
- **Con:** Synthetic demand has no real market microstructure (no price
  feedback loops, no policy jumps) — results on synthetic data are a
  *pipeline* validation, not a market forecast. README states this
  explicitly and reports the real-data backtest separately.
- **Con:** The two demand sources must stay schema-identical
  (`load_gwh` + shared weather columns) or downstream code breaks —
  enforced by `tests/test_data.py`.
