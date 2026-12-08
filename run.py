"""End-to-end pipeline: fetch weather → simulate PV → forecast next-day energy → evaluate.

    python run.py                                  # Lagos, 2022-2025, test on 2025
    python run.py --lat 52.52 --lon 13.41 --name berlin
"""
import argparse
from pathlib import Path

import pandas as pd

from solar import data, forecast, plots, pv

ROOT = Path(__file__).parent
WEATHER_DAILY = ["cloud_cover", "relative_humidity_2m", "temperature_2m"]


def to_daily(hourly: pd.DataFrame, capacity_kw: float, weather_cols) -> pd.DataFrame:
    """Simulate PV power hourly, then aggregate to daily energy + mean weather."""
    power = pv.pv_power_kw(hourly["shortwave_radiation"], hourly["temperature_2m"], capacity_kw)
    daily = hourly[weather_cols].resample("D").mean()
    daily["energy_kwh"] = pv.daily_energy_kwh(power)
    complete = hourly["shortwave_radiation"].resample("D").count() == 24
    return daily[complete]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="lagos", help="label for cache/output files")
    p.add_argument("--lat", type=float, default=6.45)
    p.add_argument("--lon", type=float, default=3.39)
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--test-year", type=int, default=2025)
    p.add_argument("--capacity-kw", type=float, default=5.0)
    args = p.parse_args()

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    cache = ROOT / "data"

    # 1. Data: observed weather (the "truth") and day-ahead forecasts
    hourly = data.fetch_hourly(args.lat, args.lon, args.start, args.end, cache / f"{args.name}_hourly.csv")
    nwp_hourly = data.fetch_day_ahead(args.lat, args.lon, args.start, args.end, cache / f"{args.name}_dayahead.csv")
    print(f"Observed: {len(hourly):,} hourly rows, {hourly.index.min():%Y-%m-%d} to {hourly.index.max():%Y-%m-%d}")
    print(f"Day-ahead forecasts available from {nwp_hourly['shortwave_radiation'].first_valid_index():%Y-%m-%d}")

    # 2. PV simulation: actual energy from observations, "forecast energy" from forecasts
    daily = to_daily(hourly, args.capacity_kw, WEATHER_DAILY)
    nwp = to_daily(nwp_hourly.dropna(), args.capacity_kw, ["cloud_cover", "temperature_2m"])
    daily.to_csv(out / f"{args.name}_daily.csv")

    # 3. Features. Climatology comes from training years only (no leakage).
    clim = forecast.climatology(daily.loc[daily.index.year < args.test_year, "energy_kwh"])
    hist = forecast.build_features(daily, clim)            # history only, 2022+
    full = forecast.build_features(daily, clim, nwp=nwp)   # + day-ahead forecast, 2024+

    def split(f):
        target_year = (f.index + pd.Timedelta(days=1)).year  # row D predicts D+1
        return f[target_year < args.test_year], f[target_year == args.test_year]

    hist_train, hist_test = split(hist)
    full_train, full_test = split(full)
    hist_cols = [c for c in hist.columns if c != "y"]
    full_cols = [c for c in full.columns if c != "y"]

    hist_model = forecast.train_model(hist_train[hist_cols], hist_train["y"])
    full_model = forecast.train_model(full_train[full_cols], full_train["y"])
    corrected = forecast.train_correction(full_train, full_train["y"])

    # 4. Evaluate every method on the same test days
    test = full_test.copy()
    test["model"] = corrected.predict(test[forecast.CORRECTION_FEATURES])
    test["model_gbm"] = full_model.predict(test[full_cols])
    test["model_hist"] = hist_model.predict(hist_test.loc[test.index, hist_cols])
    test["nwp_physical"] = test["nwp_energy_kwh"]
    test["persistence"] = test["energy_lag0"]
    test["roll7"] = test["energy_roll7"]

    names = {
        "model": "Corrected day-ahead forecast",
        "model_gbm": "GBM + day-ahead forecast",
        "nwp_physical": "Day-ahead forecast → PV model",
        "model_hist": "GBM, history only",
        "roll7": "7-day average",
        "climatology": "Climatology",
        "persistence": "Persistence (yesterday)",
    }
    scores = pd.DataFrame({names[k]: forecast.metrics(test["y"], test[k]) for k in names}).T
    persist_mae = scores.loc[names["persistence"], "MAE (kWh)"]
    scores["Skill vs persistence (%)"] = (1 - scores["MAE (kWh)"] / persist_mae) * 100
    scores = scores.sort_values("MAE (kWh)")

    print(f"\nTraining days: {len(hist_train):,} (history model), {len(full_train):,} (forecast model)")
    print(f"Test days ({args.test_year}): {len(test):,} | mean daily energy {test['y'].mean():.2f} kWh\n")
    print(scores.round(2).to_string())

    scores.round(3).to_csv(out / f"{args.name}_scores.csv")
    test.to_csv(out / f"{args.name}_test_predictions.csv")

    # 5. Charts
    plots.plot_seasonality(daily.loc[daily.index.year < args.test_year, "energy_kwh"], clim,
                           out / f"{args.name}_seasonality.png")
    plots.plot_forecast(test, out / f"{args.name}_forecast.png",
                        start=f"{args.test_year}-07-01", end=f"{args.test_year}-09-30")
    plots.plot_mae(scores, out / f"{args.name}_mae.png")
    print(f"\nOutputs written to {out}/")


if __name__ == "__main__":
    main()
