"""Next-day solar energy forecasting: features, baselines, model, metrics.

Task: at the end of day D, predict total PV energy (kWh) for day D+1, using only
information available by then: observations up to D, plus the weather forecast
for D+1 as it was issued about a day ahead (never D+1's observed weather).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Features for the corrected forecast: the raw day-ahead forecast plus a few
# signals that help fix its bias and over-spread.
CORRECTION_FEATURES = [
    "nwp_energy_kwh", "nwp_cloud_cover", "nwp_temperature_2m",
    "climatology", "energy_roll7", "energy_lag0", "doy_sin", "doy_cos",
]


def climatology(daily_kwh: pd.Series, window: int = 15) -> pd.Series:
    """Typical energy for each day-of-year (1-366), smoothed with a circular rolling mean."""
    by_doy = daily_kwh.groupby(daily_kwh.index.dayofyear).mean().reindex(range(1, 367))
    by_doy = by_doy.interpolate(limit_direction="both")
    padded = pd.concat([by_doy.iloc[-window:], by_doy, by_doy.iloc[:window]])
    smooth = padded.rolling(window, center=True, min_periods=1).mean()
    return smooth.iloc[window:-window]


def build_features(daily: pd.DataFrame, clim: pd.Series, nwp: pd.DataFrame = None) -> pd.DataFrame:
    """One row per day D. Target column `y` is energy on D+1.

    `nwp` (optional) is indexed by the day being forecast, with daily aggregates of
    the day-ahead forecast; it is shifted so row D carries the forecast for D+1.
    """
    e = daily["energy_kwh"]
    f = pd.DataFrame(index=daily.index)

    for lag in range(7):  # energy on D, D-1, ..., D-6
        f[f"energy_lag{lag}"] = e.shift(lag)
    f["energy_roll7"] = e.rolling(7).mean()
    f["energy_roll30"] = e.rolling(30).mean()

    # Day D's weather (observed, so legitimately known when forecasting D+1)
    for col in ["cloud_cover", "relative_humidity_2m", "temperature_2m"]:
        f[f"{col}_d0"] = daily[col]
    f["cloud_change"] = daily["cloud_cover"].diff()

    # Seasonality of the target day
    target_day = daily.index + pd.Timedelta(days=1)
    doy = target_day.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["climatology"] = clim.reindex(doy).to_numpy()

    if nwp is not None:
        nwp_next = nwp.reindex(daily.index).shift(-1)
        for col in nwp.columns:
            f[f"nwp_{col}"] = nwp_next[col]

    f["y"] = e.shift(-1)
    return f.dropna()


def train_correction(X: pd.DataFrame, y: pd.Series):
    """Linear correction of the day-ahead forecast (a.k.a. Model Output Statistics).

    With only about one year of archived forecasts, a regularised linear model beats
    tree ensembles: few parameters, little overfitting.
    """
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    model.fit(X[CORRECTION_FEATURES], y)
    return model


def train_model(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingRegressor:
    """Gradient-boosted trees: needs more data than the linear correction."""
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0, random_state=42,
    )
    model.fit(X, y)
    return model


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    err = y_pred - y_true
    return {
        "MAE (kWh)": float(np.abs(err).mean()),
        "RMSE (kWh)": float(np.sqrt((err ** 2).mean())),
        "Bias (kWh)": float(err.mean()),
        "MAPE (%)": float((np.abs(err) / y_true.clip(lower=1e-6)).mean() * 100),
    }
