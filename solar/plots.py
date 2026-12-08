"""Static charts (PNG). Colors: validated categorical slots 1-3, gray text inks."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 120,
})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_seasonality(daily_kwh: pd.Series, clim: pd.Series, path: Path):
    """Daily energy across all years with the smoothed climatology."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(daily_kwh.index.dayofyear, daily_kwh, s=8, color=BLUE, alpha=0.25,
               linewidths=0, label="Daily energy (training years)")
    ax.plot(clim.index, clim, color=ORANGE, lw=2, label="Climatology (training years)")
    ax.set_xlabel("Day of year")
    ax.set_ylabel("kWh / day")
    ax.set_title("Daily PV energy, 5 kW system", loc="left", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left")
    _save(fig, path)


def plot_forecast(test: pd.DataFrame, path: Path, start: str, end: str):
    """Actual vs model vs raw physical forecast for target days in [start, end]."""
    test = test.set_axis(test.index + pd.Timedelta(days=1))  # rows were indexed by issue day D
    t = test.loc[start:end]
    idx = t.index
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(idx, t["y"], color=BLUE, lw=2, label="Actual")
    ax.plot(idx, t["model"], color=ORANGE, lw=2, label="Corrected day-ahead forecast")
    ax.plot(idx, t["nwp_physical"], color=AQUA, lw=1.5, ls="--", label="Day-ahead forecast → PV model")
    ax.set_ylabel("kWh / day")
    ax.set_title(f"Next-day forecast, {idx[0]:%d %b} to {idx[-1]:%d %b %Y} (rainy season, test data)",
                 loc="left", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", ncol=3)
    fig.autofmt_xdate()
    _save(fig, path)


def plot_mae(scores: pd.DataFrame, path: Path):
    """Bar chart of MAE by method, single series so one color and direct labels."""
    s = scores["MAE (kWh)"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = ax.barh(s.index, s.values, color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.2f kWh", padding=4, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute error, kWh / day (lower is better)")
    ax.set_title("Test-year error by method", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s.max() * 1.25)
    _save(fig, path)


def plot_dust_bias(dust_bias: pd.DataFrame, path: Path):
    """Grouped bars: average forecast error by dust level, raw vs corrected."""
    import numpy as np

    x = np.arange(len(dust_bias))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for offset, col, color in [(-w / 2, "Raw forecast error", BLUE),
                               (w / 2, "Corrected forecast error", ORANGE)]:
        bars = ax.bar(x + offset, dust_bias[col], width=w - 0.02, color=color,
                      label=col.replace(" error", ""), edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%+.1f", padding=3, color=TEXT)
    ax.axhline(0, color=TEXT_2, lw=1)
    ax.set_xticks(x, [f"{lvl} dust\n(AOD {a:.2f})" for lvl, a in
                      zip(dust_bias.index, dust_bias["Aerosol depth"])])
    ax.set_ylabel("Forecast − actual, kWh / day")
    ax.set_title("Harmattan: weather forecasts over-predict solar as dust rises",
                 loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0) * 1.2, max(hi, 0) * 1.25)
    ax.legend(loc="upper left")
    _save(fig, path)
