"""Turn a solar forecast into a decision: will this home need the generator tomorrow?

Daily energy balance for a home with solar, a battery and a petrol generator:

    daytime load   is served directly by solar
    surplus solar  charges the battery (round-trip losses applied)
    night load     is served by the battery
    anything left  must come from the generator

Deliberately simple (one day at a time, battery starts the day empty). All defaults
are assumptions to edit for a real home; see `Household`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Household:
    daily_load_kwh: float = 15.0        # fridge, fans, lights, TV, laptop, pumping...
    night_share: float = 0.4            # fraction of the load used after sunset
    battery_kwh: float = 7.5            # usable battery capacity
    battery_efficiency: float = 0.9     # round-trip
    gen_litres_per_kwh: float = 0.8     # small petrol generator at part load
    petrol_naira_per_litre: float = 1000.0
    min_gen_kwh: float = 0.5            # below this, ration loads instead of running the generator

    def shortfall_kwh(self, solar_kwh):
        """Energy the generator must supply, for a scalar or array of daily solar energy."""
        solar = np.maximum(np.asarray(solar_kwh, dtype=float), 0.0)
        day_load = self.daily_load_kwh * (1 - self.night_share)
        night_load = self.daily_load_kwh * self.night_share
        direct = np.minimum(solar, day_load)
        stored = np.minimum((solar - direct) * self.battery_efficiency, self.battery_kwh)
        return (day_load - direct) + np.maximum(night_load - stored, 0.0)

    def solar_needed_kwh(self) -> float:
        """Solar energy that covers the whole day with no generator."""
        day_load = self.daily_load_kwh * (1 - self.night_share)
        night_load = self.daily_load_kwh * self.night_share
        if night_load > self.battery_kwh:
            return float("inf")
        return day_load + night_load / self.battery_efficiency

    def fuel_cost(self, gen_kwh):
        litres = np.asarray(gen_kwh) * self.gen_litres_per_kwh
        return litres, litres * self.petrol_naira_per_litre


def safety_margin(train_pred: pd.Series, train_actual: pd.Series, confidence: float) -> float:
    """kWh to subtract from a forecast so it is not exceeded `confidence` of the time.

    Taken from the method's own over-forecast errors on the training years.
    """
    return float(np.quantile(train_pred - train_actual, confidence))


def backtest(home: Household, actual: pd.Series, forecasts: dict, margins: dict) -> pd.DataFrame:
    """Score the 'run the generator tomorrow?' call made by each forecast method.

    missed     : generator was needed but the plan said no (unplanned outage)
    false alarm: plan said run it, but solar would have covered the day
    """
    need = home.shortfall_kwh(actual) > home.min_gen_kwh
    rows = {}
    for name, pred in forecasts.items():
        plan = home.shortfall_kwh(pred - margins[name]) > home.min_gen_kwh
        rows[name] = {
            "Correct calls (%)": 100 * (plan == need).mean(),
            "Missed (days)": int((need & ~plan).sum()),
            "False alarms (days)": int((~need & plan).sum()),
            "Safety margin (kWh)": margins[name],
        }
    out = pd.DataFrame(rows).T
    out.attrs["days_needed"] = int(need.sum())
    return out


def annual_summary(home: Household, actual: pd.Series) -> dict:
    """Generator use and fuel spend over the period, vs. running on the generator alone."""
    gen = home.shortfall_kwh(actual)
    _, cost_with_solar = home.fuel_cost(gen.sum())
    _, cost_gen_only = home.fuel_cost(home.daily_load_kwh * len(actual))
    return {
        "days": len(actual),
        "generator_days": int((gen > home.min_gen_kwh).sum()),
        "generator_kwh": float(gen.sum()),
        "fuel_cost_with_solar": float(cost_with_solar),
        "fuel_cost_generator_only": float(cost_gen_only),
    }
