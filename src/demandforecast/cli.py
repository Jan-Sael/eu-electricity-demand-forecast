"""Command-line interface for the demand-forecast pipeline.

Subcommands
-----------
  ingest    Fetch demand + weather and cache as Parquet.
  evaluate  Run the walk-forward backtest and print/save the results table.
  serve     Run the FastAPI service.

Examples
--------
  python -m demandforecast ingest --start 2019-01-01 --end 2024-12-31
  python -m demandforecast evaluate --horizon 7 --val-fraction 0.2
  python -m demandforecast serve --port 8000
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import Settings
from .data import load_dataset


def _cmd_ingest(args) -> int:
    s = Settings.from_env()
    df = load_dataset(args.start, args.end, settings=s)
    out = f"data/dataset_{args.start}_{args.end}.parquet"
    df.to_parquet(out)
    print(f"[ingest] {len(df)} rows -> {out}")
    print(f"[ingest] index: {df.index.min()} .. {df.index.max()}")
    print(f"[ingest] columns: {list(df.columns)}")
    return 0


def _cmd_evaluate(args) -> int:
    from .evaluate import walk_forward_evaluate, save_results

    s = Settings.from_env()
    df = load_dataset(args.start, args.end, settings=s)
    df = df.dropna(subset=["load_gwh"])
    if len(df) < 800:
        print("[evaluate] ERROR: need >= 800 rows; run `ingest` first.", file=sys.stderr)
        return 2
    table = walk_forward_evaluate(
        df,
        horizon=args.horizon,
        val_fraction=args.val_fraction,
        models=args.models.split(",") if args.models else None,
        settings=s,
        verbose=True,
    )
    if args.out:
        save_results(table, args.out)
        print(f"[evaluate] results -> {args.out}")
    return 0


def _cmd_serve(args) -> int:
    import uvicorn

    from .api import app

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="demandforecast", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="fetch + cache the dataset")
    ing.add_argument("--start", required=True)
    ing.add_argument("--end", required=True)
    ing.set_defaults(func=_cmd_ingest)

    ev = sub.add_parser("evaluate", help="walk-forward backtest")
    ev.add_argument("--start", required=True)
    ev.add_argument("--end", required=True)
    ev.add_argument("--horizon", type=int, default=7)
    ev.add_argument("--val-fraction", type=float, default=0.2)
    ev.add_argument("--models", default=None, help="comma list, e.g. lightgbm,nbeats")
    ev.add_argument("--out", default=None, help="save results JSON")
    ev.set_defaults(func=_cmd_evaluate)

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
