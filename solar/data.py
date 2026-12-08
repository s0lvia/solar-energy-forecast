"""Download and cache hourly weather from Open-Meteo: observed (ERA5) and day-ahead forecasts.

Open-Meteo is free for non-commercial use and needs no API key.
Docs: https://open-meteo.com/en/docs/historical-weather-api
"""
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "shortwave_radiation",  # global horizontal irradiance (GHI), W/m²
    "direct_radiation",
    "diffuse_radiation",
    "temperature_2m",       # °C
    "cloud_cover",          # %
    "relative_humidity_2m", # %
]


PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# Forecasts as they were issued ~24 h ahead (archive starts Jan 2024).
# Docs: https://open-meteo.com/en/docs/previous-runs-api
DAY_AHEAD_VARS = [
    "shortwave_radiation_previous_day1",
    "cloud_cover_previous_day1",
    "temperature_2m_previous_day1",
]


def fetch_hourly(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Observed (reanalysis) hourly weather, indexed by local time."""
    return _fetch(ARCHIVE_URL, HOURLY_VARS, lat, lon, start, end, cache)


def fetch_day_ahead(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Hourly day-ahead weather forecasts, columns renamed to drop the suffix."""
    df = _fetch(PREVIOUS_RUNS_URL, DAY_AHEAD_VARS, lat, lon, start, end, cache)
    return df.rename(columns=lambda c: c.replace("_previous_day1", ""))


def _fetch(url, variables, lat, lon, start, end, cache: Path) -> pd.DataFrame:
    """GET an Open-Meteo endpoint; cache the result as CSV."""
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["time"], index_col="time")

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(variables),
        "timezone": "auto",
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df
