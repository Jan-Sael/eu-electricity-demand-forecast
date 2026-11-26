# ADR-001: Walk-forward evaluation with retraining at every origin

**Date:** 2026-11
**Status:** Accepted

## Context

Time series must be evaluated chronologically — k-fold shuffling leaks the
future into the past. A naive single train/test split also hides the biggest
practical question: *how does the model behave when it retrains over time?*
And there is a subtler trap specific to our pipeline: the validation zone
contains days that were "known" once the origin passed them. If training
windows ignore that, the backtest silently underestimates how much data a
real deployment would have had.

## Decision

We evaluate with a strict walk-forward loop:

- Origins step through the validation zone (default: 20% of the tail, one
  origin per day).
- At origin `T`, the training window is **all rows with index < T**
  (capped at the most recent 2,000 rows for runtime), i.e. it *includes*
  validation-zone actuals that were observed before `T`.
- The model is **refit at every origin** — no stale models, no
  `train_base` frozen at the split point.
- The 7-day forecast at `T+1…T+7` is scored against actuals.

## Consequences

- **Pro:** The backtest measures exactly what a deployment would produce:
  a model trained on everything known, scored on the next week. Seasonal
  naive gets the same treatment, so the comparison is fair.
- **Pro:** The dynamic window is the reason the LightGBM-vs-naive gap
  converges to the true ~10% RMSE lift instead of an artifact of a stale
  training window.
- **Con:** Runtime is O(origins × fit). At default size (~63 origins) it is
  ~65s on a laptop; for long windows the CLI should expose a retrain step.
- **Con:** `evaluate` must not accept a pre-fitted model — the loop owns
  model lifecycles.
