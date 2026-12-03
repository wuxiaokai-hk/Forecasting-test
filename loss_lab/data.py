"""Data: the target and its drivers, transformed, lagged and standardised, as numpy arrays.

    y[t]     target growth (dlog) or change (diff) in quarter t, in PERCENT (x100)
    X[t, j]  driver j as it enters quarter t's equation (already transformed and lagged), standardised
    ok[t]    False for excluded quarters (e.g. COVID): never used as a target, an origin or inside a training path

Why percent: in decimals the losses are ~1e-5 and the constant/lag columns are on very different scales from the
drivers, which makes gradient descent slow and stopping rules unreliable. Percent units fix both.

Why standardised drivers: a penalty (ridge, lasso) shrinks every coefficient by the same rule, which is only fair
if a one-unit change means the same for every driver. Each b_j then reads "percentage points of quarterly growth
per one standard deviation of driver j". (The mean and sd come from the full sample: with a constant in the model
this only rescales the drivers; it does not move unpenalised forecasts.)

Input CSV (standard library csv reader): one row per quarter, a date column, the target column (a level, e.g. a
balance, or a rate) and the macro columns. Driver specs are "COLUMN|transform|Llag", e.g. "FHPI.ION|dlog|L1".
transforms: dlog (log change), diff (change), yoy (4-quarter log change), diff4 (4-quarter change), lvl (as is).
"""
import csv
from dataclasses import dataclass

import numpy as np


@dataclass
class Data:
    dates: list
    y: np.ndarray
    X: np.ndarray
    ok: np.ndarray
    drivers: list
    target: str
    transform: str           # how y was built from the level: dlog (growth) or diff (change)
    truth: dict = None       # known parameters, for synthetic data only


def transform(x, how):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if how == "dlog":
        out[1:] = np.diff(np.log(x))
    elif how == "diff":
        out[1:] = np.diff(x)
    elif how == "yoy":
        out[4:] = np.log(x[4:]) - np.log(x[:-4])
    elif how == "diff4":
        out[4:] = x[4:] - x[:-4]
    elif how == "lvl":
        out = x.copy()
    else:
        raise ValueError(f"unknown transform '{how}'")
    return out


def lag(x, n):
    out = np.full_like(x, np.nan)
    out[n:] = x[:len(x) - n] if n else x
    return out


def from_csv(path, target, drivers, date_col="date", target_transform="dlog", exclude=(), start=None):
    """Build Data from a CSV. exclude: dates (as written in the file) never used in fitting or scoring.
    start: first date to keep (after transforms and lags, so early rows can feed lags)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    def col(name):
        return np.array([float(r[name]) if r[name] not in ("", "NA", "nan") else np.nan for r in rows])

    dates = [r[date_col] for r in rows]
    y = transform(col(target), target_transform) * 100.0
    X = []
    for spec in drivers:
        c, how, L = spec.split("|")
        X.append(lag(transform(col(c), how), int(L.lstrip("Ll"))))
    X = np.column_stack(X) if X else np.empty((len(rows), 0))
    keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if start:
        keep &= np.array([d >= start for d in dates])
    first = int(np.argmax(keep))                     # drop the leading rows lost to transforms and lags
    dates, y, X = dates[first:], y[first:], X[first:]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & ~np.isin(dates, list(exclude))
    sd = np.nanstd(X[ok], axis=0)
    X = (X - np.nanmean(X[ok], axis=0)) / np.where(sd > 0, sd, 1.0)
    X = np.nan_to_num(X)
    y = np.where(np.isfinite(y), y, 0.0)
    return Data(dates, y, X, ok, list(drivers), target, target_transform)


def synthetic(T=104, seed=0, shift_at=None, shift=0.0, outliers=2, df=4):
    """A known-truth ARDL, so each loss can be checked against what it SHOULD recover.

        y_t = 0.4 + 0.3*y_{t-1} + 0.25*x1_t + 0.10*x2_t - 0.15*x3_t + u_t     (percent; drivers standardised)

    u_t ~ Student-t(df) * 0.35: fat tails, where Huber should beat MSE. `outliers` one-off jumps of +-3 pp
    (mergers, reclassifications) are added on top. shift_at/shift: from that quarter on, the constant rises by
    `shift` (a break: the OLS-bias pattern seen in the macroforecast experiment).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((T, 3))
    for t in range(1, T):
        X[t] = 0.7 * X[t - 1] + rng.normal(size=3) * np.sqrt(1 - 0.49)
    c, rho, b = 0.4, 0.3, np.array([0.25, 0.10, -0.15])
    u = rng.standard_t(df, size=T) * 0.35
    for t in rng.choice(np.arange(10, T - 10), size=outliers, replace=False):
        u[t] += rng.choice([-3.0, 3.0])
    y = np.zeros(T)
    y[0] = c / (1 - rho)
    for t in range(1, T):
        y[t] = c + (shift if shift_at is not None and t >= shift_at else 0.0) + rho * y[t - 1] + X[t] @ b + u[t]
    dates = [f"{2000 + q // 4}Q{q % 4 + 1}" for q in range(T)]
    return Data(dates, y, X, np.ones(T, bool), ["x1", "x2", "x3"], "synthetic", "dlog",
                truth={"const": c, "rho (y lag)": rho, "x1": b[0], "x2": b[1], "x3": b[2]})
