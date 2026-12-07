"""
envs/profiles.py — load, solar and price profiles, and the train/test day split (Animesh)
========================================================================================
Data rows are half-hours from 2012-08-01 00:00 (row 0) on:
    row = day * 48 + step_in_day,    27649 rows = 576 full days (+ 1 row)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from common.spec import STEPS_PER_DAY, N_DAYS_DATA

ROOT = Path(__file__).resolve().parents[1]      # the vvc-hybrid folder
N_ROWS = N_DAYS_DATA * STEPS_PER_DAY + 1        # 27649
DATA_START = "2012-08-01 00:00"


def _path(p: str) -> Path:
    """Config paths are relative to the vvc-hybrid folder."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# -----------------------------------------------------------------------------
# Loads
# -----------------------------------------------------------------------------
def load_profile(feeder: str, load_file: str) -> np.ndarray:
    """Load multipliers, shape (N_ROWS, 580): load i at row t = base kW/kvar
    of load i  x  out[t, i]. Same scaling as the original repo:
    13-bus divides by (column mean x 2), 123-bus by the column mean.
    The CSV is read once and cached as a .npy file next to it (much faster)."""
    csv = _path(load_file)
    cache = csv.with_suffix(".npy")
    if cache.exists():
        ami = np.load(cache)
    else:
        ami = pd.read_csv(csv, header=None).to_numpy(dtype=np.float64)[:N_ROWS]
        np.save(cache, ami)
    factor = 2.0 if str(feeder) == "13" else 1.0
    return ami / (ami.mean(axis=0) * factor)


# -----------------------------------------------------------------------------
# Solar
# -----------------------------------------------------------------------------
def _download_pvgis(n_rows: int) -> np.ndarray:
    """Hourly PV output of 1 kW of panels in London from PVGIS (2012-2014),
    turned into per-unit half-hourly values for our rows."""
    import pvlib
    res = pvlib.iotools.get_pvgis_hourly(
        51.51, -0.13, start=2012, end=2014, pvcalculation=True,
        peakpower=1, loss=14, url="https://re.jrc.ec.europa.eu/api/v5_3/")
    s = res[0]["P"] / 1000.0                          # W per kWp -> per unit
    s.index = s.index.tz_convert(None).floor("h")      # PVGIS times are UTC, at HH:10
    s = s[~s.index.duplicated()].resample("30min").interpolate()
    rows = pd.date_range(DATA_START, periods=n_rows, freq="30min")
    return s.reindex(rows).fillna(0.0).clip(0.0, 1.0).to_numpy()


def _synthetic_solar(n_rows: int, seed: int = 0) -> np.ndarray:
    """Fallback only: a simple London-like curve (day length and peak follow
    the season, a random cloud factor per day). Used when PVGIS is unreachable."""
    rng = np.random.default_rng(seed)
    rows = pd.date_range(DATA_START, periods=n_rows, freq="30min")
    doy = rows.dayofyear.to_numpy()
    hour = rows.hour.to_numpy() + rows.minute.to_numpy() / 60.0
    season = np.cos(2 * np.pi * (doy - 172) / 365.0)            # +1 in June, -1 in December
    day_len = 12.0 + 4.3 * season                               # ~16.3 h June, ~7.7 h Dec (51.5 N)
    peak = 0.55 + 0.30 * season                                 # per-unit clear-sky peak
    sunrise = 12.0 - day_len / 2
    shape = np.clip(np.sin(np.pi * (hour - sunrise) / day_len), 0.0, None)
    cloud = rng.uniform(0.3, 1.0, size=n_rows // 48 + 1)[np.arange(n_rows) // 48]
    return np.clip(peak * shape * cloud, 0.0, 1.0)


_SOLAR_CACHE = {}          # so a failed download is tried and reported only once per run


def solar_profile(solar_file: str) -> np.ndarray:
    """Available solar per unit of panel rating, shape (N_ROWS,), values 0..1.
    1) read solar_file if it exists; 2) else download from PVGIS and save it;
    3) else fall back to a synthetic curve (with a warning, NOT saved)."""
    path = _path(solar_file)
    if path.exists():
        return pd.read_csv(path)["solar_pu"].to_numpy(dtype=np.float64)[:N_ROWS]
    if path in _SOLAR_CACHE:
        return _SOLAR_CACHE[path]
    try:
        g = _download_pvgis(N_ROWS)
        pd.DataFrame({"time": pd.date_range(DATA_START, periods=N_ROWS, freq="30min"),
                      "solar_pu": g}).to_csv(path, index=False)
        print(f"[profiles] PVGIS solar saved to {path}")
    except Exception as e:                                       # no internet, no pvlib, ...
        warnings.warn(f"PVGIS download failed ({type(e).__name__}); using a SYNTHETIC "
                      f"solar curve. Do not report results made with it.")
        g = _synthetic_solar(N_ROWS)
    _SOLAR_CACHE[path] = g
    return g


# -----------------------------------------------------------------------------
# Price
# -----------------------------------------------------------------------------
def price_by_step(price_cfg: dict) -> np.ndarray:
    """Grid price ($/kWh) for each of the 48 steps of a day, from the config:
    offpeak and peak have hour ranges [start, end); mid covers every other hour."""
    out = np.full(STEPS_PER_DAY, float(price_cfg["mid"]["usd_per_kwh"]))
    for band in ("offpeak", "peak"):
        for start, end in price_cfg[band]["hours"]:
            out[int(start * 2):int(end * 2)] = float(price_cfg[band]["usd_per_kwh"])
    return out


# -----------------------------------------------------------------------------
# Train / test split
# -----------------------------------------------------------------------------
# --- OLD (until 2026-12-02): two splits only, train and test -----------------
# def split_days(train_frac: float = 0.7, n_days: int = N_DAYS_DATA):
#     """First 70% of days for training, the rest for testing (never seen)."""
#     n_train = int(round(n_days * train_frac))
#     return np.arange(0, n_train), np.arange(n_train, n_days)

# --- NEW (2026-12-02, Lu's pilot issue 3): train / validation / test ---------
def split_days(train_frac: float = 0.7, val_every: int = 6, n_days: int = N_DAYS_DATA):
    """Three splits of the 576 data days. Returns (train, val, test).

    test : the last 30% of days, UNCHANGED        -> days 403..575      (173 days)
    val  : every `val_every`-th day of the first 70% -> 0, 6, 12, ..., 402 (68 days)
    train: the remaining days of the first 70%     -> 1..5, 7..11, ...  (335 days)

    Why every 6th day: the first 70% is one full year (Aug 2012 - Sep 2013), so
    the validation days are spread over every season; a step of 6 (not 7) also
    lands on a different weekday each time, so weekends are included.
    Example: split_days(0.7, 6) -> (335 days, 68 days, 173 days), no overlap.
    val_every = 0 gives no validation set (train = all of the first 70%)."""
    n_pool = int(round(n_days * train_frac))
    pool = np.arange(0, n_pool)
    val = pool[::val_every] if val_every and val_every > 0 else np.array([], dtype=int)
    train = np.setdiff1d(pool, val)
    test = np.arange(n_pool, n_days)
    return train, val, test
