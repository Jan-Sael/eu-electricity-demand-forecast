"""Cross-pandas-version helpers.

Pandas 3.0 deprecates ``DatetimeIndex.dayofweek`` / ``dayofyear`` in favour of
``day_of_week`` / ``day_of_year``. These helpers work on both pandas 2.x and
3.x so the pipeline runs anywhere. The implementations use plain numpy
arithmetic on the underlying datetime64, so they are immune to the
deprecation on either version.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def dayofweek(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day of week as int array, Monday=0 .. Sunday=6."""
    idx = pd.DatetimeIndex(idx)
    # Ordinal days since the Unix epoch (1970-01-01 was a Thursday -> dow 3).
    ordinal = idx.to_numpy().astype("datetime64[D]").astype(np.int64)
    return (ordinal + 3) % 7


def dayofyear(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day of year (1..366) as int array."""
    idx = pd.DatetimeIndex(idx)
    ordinal = idx.to_numpy().astype("datetime64[D]").astype(np.int64)
    years = np.asarray(idx.year, dtype=np.int64)
    # Jan 1 ordinal per year, cached per unique year (O(1) per distinct year).
    jan1_by_year: dict[int, int] = {}
    jan1_arr = np.empty(len(idx), dtype=np.int64)
    for i, y in enumerate(years.tolist()):
        y = int(y)
        if y not in jan1_by_year:
            jan1_by_year[y] = int(np.array(f"{y}-01-01", dtype="datetime64[D]").view(np.int64))
        jan1_arr[i] = jan1_by_year[y]
    return (ordinal - jan1_arr) + 1


__all__ = ["dayofweek", "dayofyear"]
