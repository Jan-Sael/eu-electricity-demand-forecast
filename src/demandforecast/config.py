"""Configuration for the demand-forecast pipeline.

All settings are read from environment variables (12-factor style) with
sensible defaults so the project runs out of the box. See ``.env.example``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Centralised runtime settings.

    Environment overrides:
      - ``KNMI_STATION``        KNMI station id (260 = De Bilt, reference station)
      - ``KNMI_URL``            base URL for the KNMI daggegevens endpoint
      - ``ENTSOE_TOKEN``        ENTSO-E Transparency API security token
      - ``ENTSOE_AREA``         ENTSO-E bidding-zone area code (10YNL----------L)
      - ``DATA_DIR``            directory for cached raw/parquet data
      - ``FORECAST_HORIZON``    days ahead to forecast (default 7)
      - ``USE_SYNTHETIC``       when true, generate synthetic demand (no key needed)
    """

    knmi_station: int = 260
    knmi_url: str = "https://www.daggegevens.knmi.nl/klimatologie/daggegevens"
    entsoe_token: str | None = None
    entsoe_area: str = "10YNL----------L"
    entsoe_url: str = "https://web-api.tp.entsoe.eu/api"
    data_dir: str = "data"
    forecast_horizon: int = 7
    use_synthetic: bool = False
    seed: int = 42
    request_timeout: float = 30.0
    cache_dir: str = field(init=False)

    def __post_init__(self) -> None:
        self.cache_dir = os.path.join(self.data_dir, "cache")

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.knmi_station = int(os.environ.get("KNMI_STATION", "260"))
        s.knmi_url = os.environ.get("KNMI_URL", s.knmi_url)
        s.entsoe_token = os.environ.get("ENTSOE_TOKEN") or None
        s.entsoe_area = os.environ.get("ENTSOE_AREA", s.entsoe_area)
        s.entsoe_url = os.environ.get("ENTSOE_URL", s.entsoe_url)
        s.data_dir = os.environ.get("DATA_DIR", s.data_dir)
        s.forecast_horizon = int(os.environ.get("FORECAST_HORIZON", "7"))
        s.use_synthetic = _get_bool("USE_SYNTHETIC", False)
        s.seed = int(os.environ.get("SEED", "42"))
        s.request_timeout = float(os.environ.get("REQUEST_TIMEOUT", "30"))
        s.cache_dir = os.path.join(s.data_dir, "cache")
        return s


__all__ = ["Settings"]
