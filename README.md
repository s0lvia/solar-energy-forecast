# Solar forecasting for Lagos homes, Harmattan dust included

Tells a Lagos household with solar panels, a battery and a petrol generator
**whether they'll need the generator tomorrow**, and roughly how much fuel it will
cost. Under the hood: a day-ahead solar forecast checked honestly against satellite
data, plus a look at how Harmattan dust trips up weather forecasts.

All data is free and public (Open-Meteo, NASA POWER), with no API keys.

```
$ python plan.py
Solar plan for Wednesday 09 December 2026  (lagos, 5 kW system)
────────────────────────────────────────────────────────────
Expected solar:    21.5 kWh   (likely 17.5 – 25.2 kWh)
Your home needs:   15.0 kWh   (9.0 by day, 6.0 at night, 7.5 kWh battery)
Solar covers the whole day above 15.7 kWh
Harmattan season: dust today 146 μg/m³, aerosol depth 0.94
────────────────────────────────────────────────────────────
✅ Generator NOT needed (planning on a cautious 19.5 kWh, 80% confidence)
```

## Findings (tested on all of 2025, never seen in training)

### 1. Weather forecasts miss Harmattan dust, but it can be corrected

![Harmattan forecast error by dust level](docs/lagos_dust_bias.png)

During Harmattan (Dec–Feb), the raw weather forecast **over-predicts solar output as
dust rises**: by about 0.2 kWh/day on low-dust days, but 1.8 kWh/day (around 10%) on
the dustiest third of days. Weather models don't track real-time Saharan dust, so they
expect more sunshine than actually gets through.

The corrected forecast removes that dust-dependent bias: its error is a flat
≈ +0.5 kWh at every dust level. It learns the effect from the season and recent output,
because dust spells last for days. **Adding daily dust readings as extra
inputs did *not* help further** (Harmattan error 1.74 vs 1.59 kWh). With one Harmattan
season of training data, the extra inputs overfit. More seasons of archived forecasts
may change this. Run it again next year.

### 2. The forecast makes better generator calls

For a home using 15 kWh/day (40% after dark) with a 7.5 kWh battery, the generator was
actually needed on **77 of 365 days** in 2025. Deciding the evening before:

| Decision based on | Correct calls | Missed (surprise outage) | False alarms |
|---|---:|---:|---:|
| **Corrected day-ahead forecast** | **79%** | **22** | **53** |
| 7-day average | 65% | 28 | 98 |
| Yesterday's output | 64% | 25 | 106 |

`--confidence` sets the trade-off. At 0.9, missed days drop to 5, but false alarms rise
to 143. Over the year, solar cut this home's generator fuel from about ₦4.4 million to
₦230 thousand (at ₦1,000/L, 0.8 L/kWh).

### 3. Forecast accuracy

![Test-year error by method](docs/lagos_mae.png)

| Method | MAE (kWh/day) | Harmattan | Rest of year | Skill vs persistence |
|---|---:|---:|---:|---:|
| **Corrected day-ahead forecast** | **2.36** | **1.59** | **2.61** | **33%** |
| … + Harmattan dust features | 2.43 | 1.74 | 2.66 | 30% |
| Gradient boosting + forecast + dust | 2.69 | 2.20 | 2.85 | 23% |
| Climatology (typical day of year) | 2.73 | 2.12 | 2.93 | 22% |
| 7-day average | 2.78 | 1.98 | 3.04 | 20% |
| Raw day-ahead forecast → PV model | 2.79 | 2.05 | 3.04 | 20% |
| Gradient boosting, history only | 2.82 | 1.73 | 3.18 | 19% |
| Persistence (tomorrow = today) | 3.49 | 2.53 | 3.81 | 0% |

Mean output in 2025 was 17.9 kWh/day. The rainy season (Jun–Sep) is where forecasting is hardest:

![Next-day forecast vs actual, rainy season 2025](docs/lagos_forecast.png)

## Why the evaluation is honest

Many solar-forecasting tutorials feed the model the *observed* weather of the day it's
predicting, which isn't available in real life. Here:

- The forecast for day D+1 uses only what was known by the end of day D. That
  includes the weather forecast **as it was actually issued a day ahead**
  ([previous-runs API](https://open-meteo.com/en/docs/previous-runs-api)), not a later re-analysis.
- "Actual" output comes from **satellite-measured sunlight** (NASA POWER / CERES),
  which includes real dust. My first version used ERA5 re-analysis, but ERA5 assumes average
  dust levels, so it showed dusty days as *sunnier* (they're cloud-free) and hid the
  effect entirely.
- Training covers years before 2025; 2025 is held out. Seasonal averages come from training years only.

## How it works

| File | What it does |
|---|---|
| `solar/data.py` | Downloads and caches: ERA5 weather, day-ahead forecasts, NASA POWER satellite sunlight, CAMS dust, and live forecasts |
| `solar/pv.py` | Sunlight + temperature → PV output (capacity × irradiance × temperature derate × 86%) |
| `solar/forecast.py` | Inputs, the linear forecast correction ([Model Output Statistics](https://en.wikipedia.org/wiki/Model_output_statistics)), baselines, metrics |
| `solar/household.py` | Daily energy balance (solar → loads → battery → generator), the generator decision, the backtest |
| `solar/plots.py` | Charts |
| `run.py` | Trains, evaluates and saves the model |
| `plan.py` | Tomorrow's plan from live data |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py      # first run downloads ~5 MB, trains, prints results, saves charts to outputs/
python plan.py     # tomorrow's plan (run in the evening)
```

Describe your own home:

```bash
python plan.py --load 12 --night-share 0.5 --battery 5 --petrol-price 1150
python plan.py --confidence 0.9          # more cautious: fewer surprises, more generator runs
```

Another city (trains a separate model):

```bash
python run.py --name abuja --lat 9.06 --lon 7.49
python plan.py --name abuja
```

## Limitations

- Output is **simulated** from satellite sunlight, not metered. Real inverter logs
  (Growatt, Victron, etc.) would be the true test.
- Panels are assumed flat. Use [`pvlib`](https://pvlib-python.readthedocs.io/) for tilt and orientation.
- The household model is simple: one day at a time, and the battery starts each day empty.
- In `plan.py`, the last few days' output is estimated from Open-Meteo, because NASA's
  satellite data arrives about a week late. That's a slightly different source than training used.
- One test year and one training Harmattan season, so the numbers will move as data accumulates.
