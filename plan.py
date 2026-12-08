"""Tomorrow's solar forecast and generator plan, from live weather data.

Run `python run.py` once first (it trains and saves the model), then each evening:

    python plan.py
    python plan.py --load 12 --night-share 0.5 --battery 5 --petrol-price 1150
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from solar import data, forecast, household, pv

ROOT = Path(__file__).parent


def main():
    defaults = household.Household()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="lagos", help="which trained model to use (run.py --name)")
    p.add_argument("--load", type=float, default=defaults.daily_load_kwh, help="home use, kWh/day")
    p.add_argument("--night-share", type=float, default=defaults.night_share,
                   help="fraction of daily use after sunset (0-1)")
    p.add_argument("--battery", type=float, default=defaults.battery_kwh, help="usable battery, kWh")
    p.add_argument("--gen-litres-per-kwh", type=float, default=defaults.gen_litres_per_kwh)
    p.add_argument("--petrol-price", type=float, default=defaults.petrol_naira_per_litre, help="₦ per litre")
    p.add_argument("--confidence", type=float, default=0.8, choices=[0.8, 0.9, 0.95],
                   help="how sure the plan should be that solar won't fall short")
    args = p.parse_args()

    model_path = ROOT / "outputs" / f"{args.name}_model.pkl"
    if not model_path.exists():
        raise SystemExit(f"No trained model at {model_path}. Run `python run.py` first.")
    with open(model_path, "rb") as fh:
        saved = pickle.load(fh)

    home = household.Household(
        daily_load_kwh=args.load, night_share=args.night_share, battery_kwh=args.battery,
        gen_litres_per_kwh=args.gen_litres_per_kwh, petrol_naira_per_litre=args.petrol_price)

    # Live data: the last week (model estimates) and tomorrow's forecast
    weather, dust = data.fetch_live(saved["lat"], saved["lon"])
    power = pv.pv_power_kw(weather["shortwave_radiation"], weather["temperature_2m"], saved["capacity_kw"])
    days = weather[["cloud_cover", "temperature_2m"]].resample("D").mean()
    days["energy_kwh"] = pv.daily_energy_kwh(power)
    days = days[weather["shortwave_radiation"].resample("D").count() == 24]

    today = pd.Timestamp.now().normalize()
    tomorrow = today + pd.Timedelta(days=1)
    if tomorrow not in days.index:
        raise SystemExit("Tomorrow's forecast is not available yet; try again shortly.")

    feats = forecast.build_features(days.loc[:today], saved["climatology"], nwp=days.loc[[tomorrow]],
                                    dust=dust.resample("D").mean(), dropna=False)
    row = feats.loc[[today], saved["model"].feature_names]
    if row.isna().any(axis=None):
        raise SystemExit(f"Missing inputs for the forecast: {list(row.columns[row.isna().iloc[0]])}")

    q = saved["error_quantiles"]  # actual minus predicted, on training years
    expected = float(saved["model"].predict(row)[0])
    low, high = expected + q[0.1], expected + q[0.9]
    cautious = expected + q[round(1 - args.confidence, 2)]

    need_kwh = float(home.shortfall_kwh(cautious))
    litres, cost = home.fuel_cost(need_kwh)
    is_harmattan = tomorrow.month in forecast.HARMATTAN_MONTHS
    dust_today = dust.resample("D").mean().loc[today]

    print(f"\nSolar plan for {tomorrow:%A %d %B %Y}  ({args.name}, {saved['capacity_kw']:g} kW system)")
    print("─" * 60)
    print(f"Expected solar:   {expected:5.1f} kWh   (likely {low:.1f} – {high:.1f} kWh)")
    print(f"Your home needs:  {home.daily_load_kwh:5.1f} kWh   "
          f"({home.daily_load_kwh * (1 - home.night_share):.1f} by day, "
          f"{home.daily_load_kwh * home.night_share:.1f} at night, {home.battery_kwh:g} kWh battery)")
    print(f"Solar covers the whole day above {home.solar_needed_kwh():.1f} kWh")
    if is_harmattan:
        print(f"Harmattan season: dust today {dust_today['dust']:.0f} μg/m³, "
              f"aerosol depth {dust_today['aerosol_optical_depth']:.2f}")
    print("─" * 60)
    if need_kwh <= home.min_gen_kwh:
        print(f"✅ Generator NOT needed (planning on a cautious {cautious:.1f} kWh, "
              f"{args.confidence:.0%} confidence)")
    else:
        print(f"⛽ Plan to run the generator: about {need_kwh:.1f} kWh, "
              f"{float(litres):.1f} L of petrol, ≈ ₦{float(cost):,.0f}")
        print(f"   (planning on a cautious {cautious:.1f} kWh of solar, {args.confidence:.0%} confidence)")
    print("\nRecent days are model estimates; see the README for how this was tested.")


if __name__ == "__main__":
    main()
