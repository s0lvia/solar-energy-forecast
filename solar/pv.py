"""A simple, transparent PV power model: weather in, AC power out.

This is deliberately simple (horizontal plane, no tilt/transposition) so every
step is easy to follow. Swap in `pvlib` if you need tilt, orientation or a
specific module/inverter model.
"""
import pandas as pd

STC_IRRADIANCE = 1000.0  # W/m², standard test conditions
STC_TEMP = 25.0          # °C


def cell_temperature(ghi: pd.Series, t_air: pd.Series, noct: float = 45.0) -> pd.Series:
    """NOCT model: cells heat up roughly linearly with irradiance."""
    return t_air + (noct - 20.0) / 800.0 * ghi


def pv_power_kw(
    ghi: pd.Series,
    t_air: pd.Series,
    capacity_kw: float = 5.0,
    temp_coeff: float = -0.004,  # power change per °C above 25 °C (typical c-Si)
    system_losses: float = 0.14, # wiring, soiling, inverter, mismatch
) -> pd.Series:
    """Estimated AC output (kW) of a PV system for each timestep."""
    t_cell = cell_temperature(ghi, t_air)
    temp_factor = 1.0 + temp_coeff * (t_cell - STC_TEMP)
    power = capacity_kw * (ghi / STC_IRRADIANCE) * temp_factor * (1.0 - system_losses)
    return power.clip(lower=0.0, upper=capacity_kw)


def daily_energy_kwh(power_kw: pd.Series) -> pd.Series:
    """Hourly kW summed per day = kWh per day."""
    return power_kw.resample("D").sum()


def daily_energy_from_insolation(
    insolation_kwh_m2: pd.Series,
    t_air: pd.Series,
    capacity_kw: float = 5.0,
    temp_coeff: float = -0.004,
    system_losses: float = 0.14,
    noct: float = 45.0,
) -> pd.Series:
    """Daily kWh from daily insolation (kWh/m²): the daily version of `pv_power_kw`.

    Cell temperature uses the average irradiance over the ~8 most productive hours.
    """
    mean_irradiance = insolation_kwh_m2 * 1000.0 / 8.0
    t_cell = t_air + (noct - 20.0) / 800.0 * mean_irradiance
    temp_factor = 1.0 + temp_coeff * (t_cell - STC_TEMP)
    return capacity_kw * insolation_kwh_m2 * temp_factor * (1.0 - system_losses)
