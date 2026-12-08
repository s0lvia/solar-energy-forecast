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


# --- Satellite "actuals" -----------------------------------------------------

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
# Daily satellite-derived (CERES) surface sunlight. Unlike ERA5, it reflects real
# aerosols, so Harmattan dust dimming shows up in it. Free, no key, ~1 week latency.
# Docs: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
NASA_VARS = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "AOD_55", "T2M"]


def fetch_nasa_power(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Daily insolation (kWh/m²/day), clear-sky insolation, aerosol depth, air temp."""
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["time"], index_col="time")
    params = {
        "parameters": ",".join(NASA_VARS),
        "community": "RE",
        "latitude": lat,
        "longitude": lon,
        "start": start.replace("-", ""),
        "end": end.replace("-", ""),
        "format": "JSON",
    }
    resp = requests.get(NASA_POWER_URL, params=params, timeout=120)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "time"
    df = df.replace(-999.0, float("nan"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


# --- Dust ----------------------------------------------------------------------

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
# CAMS atmospheric composition (dust μg/m³, aerosol optical depth). Archive from Aug 2022.
# Docs: https://open-meteo.com/en/docs/air-quality-api
DUST_VARS = ["dust", "aerosol_optical_depth"]


def fetch_dust(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    return _fetch(AIR_QUALITY_URL, DUST_VARS, lat, lon, start, end, cache)


# --- Live data for tomorrow's plan ----------------------------------------------

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_live(lat: float, lon: float, past_days: int = 8) -> tuple:
    """(weather, dust) hourly frames covering the last `past_days` days to tomorrow."""
    common = {"latitude": lat, "longitude": lon, "past_days": past_days,
              "forecast_days": 2, "timezone": "auto"}
    out = []
    for url, variables in [(FORECAST_URL, ["shortwave_radiation", "cloud_cover", "temperature_2m"]),
                           (AIR_QUALITY_URL, DUST_VARS)]:
        resp = requests.get(url, params={**common, "hourly": ",".join(variables)}, timeout=60)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        out.append(df.set_index("time"))
    return tuple(out)
