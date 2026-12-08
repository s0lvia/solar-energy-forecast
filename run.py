"""Train and evaluate the next-day solar forecast, the Harmattan dust analysis and the
generator-planning backtest. Saves the trained model for `plan.py`.

    python run.py                                  # Lagos, 2022-2025, test on 2025
    python run.py --lat 9.06 --lon 7.49 --name abuja
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from solar import data, forecast, household, plots, pv

ROOT = Path(__file__).parent


def nwp_daily(nwp_hourly: pd.DataFrame, capacity_kw: float) -> pd.DataFrame:
    """Daily aggregates of an hourly weather forecast, incl. the PV energy it implies."""
    h = nwp_hourly.dropna()
    power = pv.pv_power_kw(h["shortwave_radiation"], h["temperature_2m"], capacity_kw)
    daily = h[["cloud_cover", "temperature_2m"]].resample("D").mean()
    daily["energy_kwh"] = pv.daily_energy_kwh(power)
    complete = h["shortwave_radiation"].resample("D").count() == 24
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
    p.add_argument("--confidence", type=float, default=0.8,
                   help="how sure the generator plan should be that solar won't fall short")
    args = p.parse_args()

    out, cache = ROOT / "outputs", ROOT / "data"
    out.mkdir(exist_ok=True)
    loc = (args.lat, args.lon, args.start, args.end)

    # 1. Data
    era = data.fetch_hourly(*loc, cache / f"{args.name}_hourly.csv")
    nwp_h = data.fetch_day_ahead(*loc, cache / f"{args.name}_dayahead.csv")
    sat = data.fetch_nasa_power(*loc, cache / f"{args.name}_nasa_power.csv")
    dust = data.fetch_dust(*loc, cache / f"{args.name}_dust.csv").resample("D").mean()

    # 2. Actual daily energy from satellite sunlight (includes real dust dimming);
    #    observed cloud/temperature from ERA5; day-ahead forecast → forecast energy.
    daily = era[["cloud_cover", "temperature_2m"]].resample("D").mean()
    daily["energy_kwh"] = pv.daily_energy_from_insolation(
        sat["ALLSKY_SFC_SW_DWN"], sat["T2M"], args.capacity_kw)
    daily = daily.dropna()
    nwp = nwp_daily(nwp_h, args.capacity_kw)
    daily.join(dust).to_csv(out / f"{args.name}_daily.csv")
    print(f"Actual energy: {len(daily):,} days | day-ahead forecasts from "
          f"{nwp.index.min():%Y-%m-%d} | dust from {dust.dropna().index.min():%Y-%m-%d}")

    # 3. Features. Climatology comes from training years only (no leakage).
    clim = forecast.climatology(daily.loc[daily.index.year < args.test_year, "energy_kwh"])
    hist = forecast.build_features(daily, clim)                          # history only
    full = forecast.build_features(daily, clim, nwp=nwp, dust=dust)      # + forecast + dust

    def split(f):
        target_year = (f.index + pd.Timedelta(days=1)).year  # row D predicts D+1
        return f[target_year < args.test_year], f[target_year == args.test_year]

    hist_train, hist_test = split(hist)
    train, test = split(full)
    test = test.copy()
    hist_cols = [c for c in hist.columns if c != "y"]
    gbm_cols = [c for c in full.columns if c != "y"]

    corrected = forecast.train_correction(train, train["y"])
    corrected_dust = forecast.train_correction(
        train, train["y"], forecast.CORRECTION_FEATURES + forecast.DUST_FEATURES)
    gbm = forecast.train_model(train[gbm_cols], train["y"])
    gbm_hist = forecast.train_model(hist_train[hist_cols], hist_train["y"])

    # 4. Score every method on the same test days
    test["model"] = corrected.predict(test[corrected.feature_names])
    test["model_dust"] = corrected_dust.predict(test[corrected_dust.feature_names])
    test["model_gbm"] = gbm.predict(test[gbm_cols])
    test["model_hist"] = gbm_hist.predict(hist_test.loc[test.index, hist_cols])
    test["nwp_physical"] = test["nwp_energy_kwh"]
    test["persistence"] = test["energy_lag0"]
    test["roll7"] = test["energy_roll7"]

    names = {
        "model": "Corrected day-ahead forecast",
        "model_dust": "  ... + Harmattan dust features",
        "model_gbm": "GBM + forecast + dust",
        "nwp_physical": "Day-ahead forecast → PV model",
        "model_hist": "GBM, history only",
        "roll7": "7-day average",
        "climatology": "Climatology",
        "persistence": "Persistence (yesterday)",
    }
    harm = (test.index + pd.Timedelta(days=1)).month.isin(forecast.HARMATTAN_MONTHS)
    scores = pd.DataFrame({names[k]: forecast.metrics(test["y"], test[k]) for k in names}).T
    persist_mae = scores.loc[names["persistence"], "MAE (kWh)"]
    scores["Skill vs persistence (%)"] = (1 - scores["MAE (kWh)"] / persist_mae) * 100
    scores["MAE Harmattan"] = [(test[k] - test["y"])[harm].abs().mean() for k in names]
    scores["MAE rest of year"] = [(test[k] - test["y"])[~harm].abs().mean() for k in names]
    scores = scores.sort_values("MAE (kWh)")

    print(f"\nTraining days: {len(hist_train):,} (history model), {len(train):,} (forecast models)")
    print(f"Test days ({args.test_year}): {len(test):,} | mean daily energy {test['y'].mean():.2f} kWh\n")
    print(scores.drop(columns=["RMSE (kWh)", "MAPE (%)"]).round(2).to_string())

    # 5. Harmattan: does the weather forecast miss dust dimming?
    h = test[harm].copy()
    h["aod_level"] = pd.qcut(h["aod_d0"], 3, labels=["Low", "Medium", "High"])
    g = h.groupby("aod_level", observed=True)
    dust_bias = pd.DataFrame({
        "Aerosol depth": g["aod_d0"].mean(),
        "Days": g.size(),
        "Raw forecast error": g.apply(lambda x: (x["nwp_physical"] - x["y"]).mean()),
        "Corrected forecast error": g.apply(lambda x: (x["model"] - x["y"]).mean()),
    })
    dust_bias.index.name = "Dust level (day before)"
    print("\nHarmattan, average forecast error (forecast minus actual, kWh) by dust level:")
    print(dust_bias.round(2).to_string())

    # 6. Generator planning backtest
    home = household.Household()
    plan_methods = {"Corrected day-ahead forecast": "model", "7-day average": "roll7",
                    "Persistence (yesterday)": "persistence"}
    train_preds = {"model": corrected.predict(train[corrected.feature_names]),
                   "roll7": train["energy_roll7"], "persistence": train["energy_lag0"]}
    margins = {n: household.safety_margin(train_preds[k], train["y"], args.confidence)
               for n, k in plan_methods.items()}
    bt = household.backtest(home, test["y"], {n: test[k] for n, k in plan_methods.items()}, margins)
    summary = household.annual_summary(home, test["y"])
    print(f"\nGenerator planning, {args.test_year} ({home.daily_load_kwh:g} kWh/day home, "
          f"{home.battery_kwh:g} kWh battery; solar covers the day above "
          f"{home.solar_needed_kwh():.1f} kWh):")
    print(f"Generator actually needed on {bt.attrs['days_needed']} of {len(test)} days")
    print(bt.round(2).to_string())
    print(f"Fuel: ₦{summary['fuel_cost_with_solar']:,.0f} with solar vs "
          f"₦{summary['fuel_cost_generator_only']:,.0f} on generator alone "
          f"(at ₦{home.petrol_naira_per_litre:,.0f}/L)")

    # 7. Save results, the model for plan.py, and charts
    scores.round(3).to_csv(out / f"{args.name}_scores.csv")
    dust_bias.round(3).to_csv(out / f"{args.name}_dust_bias.csv")
    bt.round(3).to_csv(out / f"{args.name}_generator_backtest.csv")
    test.to_csv(out / f"{args.name}_test_predictions.csv")
    errors = train["y"] - train_preds["model"]
    with open(out / f"{args.name}_model.pkl", "wb") as fh:
        pickle.dump({
            "model": corrected, "climatology": clim, "lat": args.lat, "lon": args.lon,
            "capacity_kw": args.capacity_kw, "trained_through": str(train.index.max().date()),
            "error_quantiles": errors.quantile([0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95]).to_dict(),
        }, fh)

    plots.plot_forecast(test, out / f"{args.name}_forecast.png",
                        start=f"{args.test_year}-07-01", end=f"{args.test_year}-09-30")
    plots.plot_mae(scores, out / f"{args.name}_mae.png")
    plots.plot_dust_bias(dust_bias, out / f"{args.name}_dust_bias.png")
    plots.plot_seasonality(daily.loc[daily.index.year < args.test_year, "energy_kwh"], clim,
                           out / f"{args.name}_seasonality.png")
    print(f"\nOutputs written to {out}/")


if __name__ == "__main__":
    main()
