# Next-day solar energy forecast

Predicts tomorrow's energy output (kWh) of a 5 kW rooftop PV system in Lagos,
using free public weather data from [Open-Meteo](https://open-meteo.com/) (no API key).

## How it works

1. **Data**: `solar/data.py` downloads hourly weather for 2022–2025:
   - *observed* irradiance, temperature, cloud and humidity (ERA5 reanalysis, historical archive API)
   - *day-ahead forecasts*: what the weather models predicted ~24 h before each hour
     (previous-runs API; the archive starts 19 Jan 2024)
2. **PV model**: `solar/pv.py` turns irradiance and temperature into power with a
   transparent formula: capacity × (GHI / 1000) × temperature derate × (1 − 14 % losses).
   Summed per day, it gives daily energy. Observed weather gives the "actual" energy.
   Forecast weather gives a physical energy forecast.
3. **Forecast**: `solar/forecast.py` builds one row per day *D*. The target is energy on
   *D+1*, using only what's known at the end of *D*: past energy, today's weather,
   seasonality, and the forecast for *D+1*.
4. **Evaluate**: train on years before 2025, test on all of 2025 (unseen). Climatology
   is computed from training years only, so no test information leaks in.

![Next-day forecast vs actual, rainy season 2025](docs/lagos_forecast.png)

## Results (test year 2025, 365 days, mean 19.5 kWh/day)

| Method | MAE (kWh) | Skill vs persistence |
|---|---:|---:|
| **Corrected day-ahead forecast** (ridge regression) | **1.85** | **35 %** |
| Gradient boosting + day-ahead forecast | 2.16 | 24 % |
| 7-day average | 2.18 | 23 % |
| Climatology (typical day of year) | 2.26 | 20 % |
| Day-ahead forecast → PV model (raw) | 2.32 | 18 % |
| Gradient boosting, history only | 2.32 | 18 % |
| Persistence (tomorrow = today) | 2.84 | 0 % |

What the results show:

- **History alone has a ceiling.** A boosted model trained on three years of past
  energy can't beat a plain 7-day average: yesterday's sunshine says little
  about tomorrow's clouds.
- **The raw weather forecast is informative but miscalibrated.** It tracks actual output
  best of all inputs (correlation 0.54), but it's biased low and swings too far,
  especially in the June–September rainy season.
- **A simple linear correction fixes most of that.** Correcting the forecast against
  history is a standard technique called *Model Output Statistics*. With only about a
  year of archived forecasts, the regularised linear model beats gradient boosting,
  which overfits on so little data.

![Test-year error by method](docs/lagos_mae.png)

When you run it, charts are saved to `outputs/`: `*_seasonality.png`, `*_forecast.png` (rainy season), and `*_mae.png`.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                                   # Lagos (default)
python run.py --name berlin --lat 52.52 --lon 13.41
python run.py --capacity-kw 10
```

The first run downloads about 3 MB and caches it in `data/`. Delete that folder to re-download.

## Caveats

- "Actual" output is **simulated** from ERA5 reanalysis, not metered from a real
  system. ERA5 is itself a model. Swap in real inverter logs to evaluate against
  ground truth.
- The PV model assumes a horizontal panel. Use [`pvlib`](https://pvlib-python.readthedocs.io/)
  for tilt, azimuth and specific modules.
- "Day-ahead" means each hourly value was forecast about 24 h before that hour, so it's
  approximately what you'd have at the end of the previous day.

## Ideas to extend

- Hourly instead of daily forecasts, or a 2–3 day horizon (`*_previous_day2`, `_day3`)
- Prediction intervals (quantile regression) so you know how confident a forecast is
- Compare several weather models (the `models=` parameter in the Open-Meteo API)
