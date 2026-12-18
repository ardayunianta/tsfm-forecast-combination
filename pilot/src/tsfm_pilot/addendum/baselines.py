"""A7 baselines run through the fev windows: AutoETS and MSTL (statsforecast) and LEAR (epftoolbox).

This module runs in the separate environment `.venv-stats`: statsforecast needs pandas < 3, and the frozen code's
environment (`.venv`) must not change. Forecasts are written in the frozen cache layout to
`cache_addendum/<task>/<model>.npz`; `scripts/addendum.py` reads them from the main environment.

Statistical models (ADDENDUM_PLAN.md, A7)
    - statsforecast defaults: `AutoETS(season_length=m)` and `MSTL(season_length=[...])`, whose default trend
      forecaster is AutoETS without seasonality, fitted to trend plus remainder after the seasonal components are
      removed.
    - Seasonal periods from the sampling step: a day and a week of steps for sub-daily data, a week (7) for daily
      data. A period is kept only if the context holds more than two full cycles of it.
    - AutoETS on its own only where the first kept period is 24 or less (hourly and daily tasks).
    - Quantiles on the 21-level grid from the central prediction intervals: level q < 0.5 is the lower bound of
      the 100(1 - 2q)% interval, q > 0.5 the upper bound of the 100(2q - 1)% interval, q = 0.5 the mean.
    - Implementation choices not fixed in the plan (stated in the deviations log): missing target values are
      filled forward, then backward; a series whose fit fails or gives non-finite values falls back to
      statsforecast's SeasonalNaive with its own intervals. Both are counted in the forecast's metadata.

LEAR (Lago et al., 2021), the four-window ensemble of the epftoolbox benchmark
    - Recalibrated for every window on the 56, 84, 1,092 and 1,456 days before it, with the task's two known
      covariates as epftoolbox's exogenous inputs, and the four forecasts averaged.
    - Run from epftoolbox's own `_lear.py` with three compatibility fixes that leave its method unchanged:
        1. the file is loaded on its own, because `epftoolbox.models` also imports the TensorFlow DNN;
        2. `LassoLarsIC` is replaced by `LegacyLassoLarsIC`, which reproduces the scikit-learn < 1.2 behaviour
           epftoolbox was written for: the LARS path on centred columns scaled to unit norm (`normalize=True`),
           and AIC with the noise variance set to var(y) (scikit-learn < 1.1). Current scikit-learn instead
           estimates the noise variance by least squares, which fails when a window has fewer days than LEAR's
           247 inputs (the 56- and 84-day windows);
        3. `predict` takes the single element of each scikit-learn prediction, which the NumPy versions tried
           (2.4.6, 2.5.5) no longer convert to a scalar implicitly.
    - Stored as point forecasts (every quantile level equal). Split-conformal quantiles are added in the analysis
      (`addendum/a7.py`) from earlier windows' residuals.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import QUANTILE_GRID
from . import ROOT

BASELINE_CACHE = ROOT / "cache_addendum"
STAT_MODELS = ("autoets", "mstl")
LEAR_TASKS = ("epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm")
LEAR_WINDOWS = (56, 84, 1092, 1456)  # calibration windows in days
LEAR_MODELS = ("lear",) + tuple(f"lear-{cw}" for cw in LEAR_WINDOWS)
AUTOETS_MAX_SEASON = 24
# Interval levels (percent) whose bounds give the grid quantiles: 10, 20, ..., 90, 98.
INTERVAL_LEVELS: list[int] = sorted({round(100 * abs(1 - 2 * q)) for q in QUANTILE_GRID if abs(q - 0.5) > 1e-9})
# The epftoolbox commit installed in .venv-stats (pip install --no-deps from a clone of github.com/jeslago/epftoolbox).
EPFTOOLBOX_COMMIT = "47d6e0629f65ebd19d3c12cb5689dbad0c2ea078"


# --------------------------------------------------------------------------- statistical models
def seasonal_periods(step_seconds: float, n_context: int) -> list[int]:
    """A day and a week of steps (sub-daily data) or a week (daily data), keeping periods with 2 p < n."""
    per_day = int(round(86400.0 / step_seconds))
    candidates = [7] if per_day <= 1 else [per_day, 7 * per_day]
    return [p for p in candidates if 2 * p < n_context]


def runs_autoets(periods: list[int]) -> bool:
    return bool(periods) and periods[0] <= AUTOETS_MAX_SEASON


def _impute(y: np.ndarray) -> tuple[np.ndarray, int]:
    """Forward fill, then backward fill; an all-missing series becomes zeros."""
    y = np.asarray(y, dtype=np.float64).copy()
    bad = ~np.isfinite(y)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return y, 0
    if n_bad == y.size:
        return np.zeros_like(y), n_bad
    idx = np.where(~bad, np.arange(y.size), 0)
    np.maximum.accumulate(idx, out=idx)
    y = y[idx]
    first = int(np.argmax(np.isfinite(y)))
    y[:first] = y[first]
    return y, n_bad


def _grid_from_intervals(res: dict) -> np.ndarray:
    """[H, Q] quantiles on QUANTILE_GRID from statsforecast's mean and lo-/hi- interval bounds."""
    cols = []
    for q in QUANTILE_GRID:
        if abs(q - 0.5) < 1e-9:
            cols.append(res["mean"])
        elif q < 0.5:
            cols.append(res[f"lo-{round(100 * (1 - 2 * q))}"])
        else:
            cols.append(res[f"hi-{round(100 * (2 * q - 1))}"])
    return np.sort(np.column_stack(cols).astype(np.float64), axis=1)


def _selected_ets(fitted) -> str:
    """The ETS model AutoETS selected, e.g. 'ETS(A,N,A)'; for MSTL, the one fitted to trend plus remainder."""
    model = getattr(fitted, "model_", None)
    if not isinstance(model, dict):
        model = getattr(getattr(fitted, "trend_forecaster", None), "model_", None)
    return str(model.get("method", "?")) if isinstance(model, dict) else "?"


def forecast_series(args: tuple[str, np.ndarray, int, list[int]]) -> tuple[np.ndarray, bool, int, str, str]:
    """One series: (quantiles [H, Q], used fallback, imputed values, error text, selected ETS model).

    `fit` then `predict` gives the same numbers as statsforecast's one-call `forecast` (checked to the last digit on
    three pilot tasks) and also exposes the model that AutoETS selected. Top level so workers can pickle it.
    """
    from statsforecast.models import MSTL, AutoETS, SeasonalNaive

    model, y, horizon, periods = args
    y, n_imputed = _impute(y)
    error = ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model == "autoets":
                m = AutoETS(season_length=periods[0] if periods else 1)
            elif model == "mstl":
                if not periods:
                    raise ValueError("no seasonal period fits in the context")
                m = MSTL(season_length=periods)
            else:
                raise ValueError(f"unknown model {model!r}")
            fitted = m.fit(y)
            q = _grid_from_intervals(fitted.predict(h=horizon, level=INTERVAL_LEVELS))
        if not np.all(np.isfinite(q)):
            raise FloatingPointError("non-finite forecast")
        return q, False, n_imputed, error, _selected_ets(fitted)
    except Exception as exc:  # noqa: BLE001 - any failure falls back, and is counted
        error = f"{type(exc).__name__}: {exc}"[:200]
    season = periods[0] if periods else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = _grid_from_intervals(SeasonalNaive(season_length=season).forecast(y=y, h=horizon, level=INTERVAL_LEVELS))
    q = np.where(np.isfinite(q), q, np.nanmedian(y[-season:]) if y.size else 0.0)
    return q, True, n_imputed, error, "SeasonalNaive"


def _window_series(window, task) -> tuple[list[np.ndarray], float]:
    """Target series of one window in fev's univariate order, and the sampling step in seconds."""
    import fev

    past, _, _ = fev.convert_input_data(window, adapter="pandas", as_univariate=True)
    id_col, ts_col = window.id_column, window.timestamp_column
    ys, step = [], None
    for _, g in past.groupby(id_col, sort=False):
        ys.append(g["target"].to_numpy(dtype=np.float64))
        if step is None:
            t = g[ts_col].to_numpy(dtype="datetime64[s]").astype(np.int64)
            step = float(np.median(np.diff(t))) if t.size > 1 else 86400.0
    return ys, step


def predict_stat(task, model: str, workers: int) -> tuple[list, dict]:
    """Predictions (fev DatasetDicts, one per window) and metadata for AutoETS or MSTL on one task."""
    import fev
    import pandas as pd

    jobs, counts, periods_used = [], [], set()
    for window in task.iter_windows():  # every window's series are queued at once, so all workers stay busy
        ys, step = _window_series(window, task)
        counts.append(len(ys))
        for y in ys:
            periods = seasonal_periods(step, int(np.isfinite(y).sum()))
            periods_used.add(tuple(periods))
            jobs.append((model, y, task.horizon, periods))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(forecast_series, jobs, chunksize=max(1, len(jobs) // (8 * workers))))
    fallbacks = sum(r[1] for r in results)
    imputed = sum(r[2] for r in results)
    errors = [r[3] for r in results if r[3]]
    selected: dict[str, int] = {}
    for r in results:
        selected[r[4]] = selected.get(r[4], 0) + 1
    n_series = len(results)
    predictions, at = [], 0
    for window, n in zip(task.iter_windows(), counts, strict=True):
        q = np.stack([r[0] for r in results[at:at + n]])  # [S, H, Q]
        at += n
        df = pd.DataFrame(q.reshape(-1, len(QUANTILE_GRID)), columns=[str(lv) for lv in QUANTILE_GRID])
        df["predictions"] = df["0.5"]
        predictions.append(fev.utils.convert_forecast_df_to_predictions(
            df, horizon=task.horizon, quantile_levels=list(QUANTILE_GRID), target_columns=window.target_columns))
    meta = {"model": model, "series_windows": n_series, "fallbacks": int(fallbacks), "imputed_values": int(imputed),
            "periods": sorted(list(p) for p in periods_used), "errors": errors[:20], "selected": selected,
            "wall_s": time.monotonic() - start, "workers": workers}
    return predictions, meta


# --------------------------------------------------------------------------- LEAR
@functools.cache
def _lear_module():
    """epftoolbox's `_lear.py`, loaded without `epftoolbox.models.__init__` (which imports TensorFlow)."""
    import epftoolbox

    path = Path(epftoolbox.__file__).parent / "models" / "_lear.py"
    spec = importlib.util.spec_from_file_location("epftoolbox_lear", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LassoLarsIC = _legacy_lasso_lars_ic()
    return mod, path


def _legacy_lasso_lars_ic():
    from sklearn.linear_model import LassoLarsIC

    class LegacyLassoLarsIC(LassoLarsIC):
        """LassoLarsIC as in scikit-learn < 1.2: normalize=True for the path, AIC with noise variance var(y)."""

        def fit(self, X, y, copy_X=None):
            xc = X - X.mean(axis=0)
            norm = np.sqrt((xc ** 2).sum(axis=0))
            norm[norm == 0] = 1.0
            self.noise_variance = float(np.var(y))
            return super().fit(xc / norm, y)

    return LegacyLassoLarsIC


def _compat_lear(mod):
    class CompatLEAR(mod.LEAR):
        """epftoolbox's LEAR; `predict` is its own code with `[0]` on each scikit-learn prediction."""

        def predict(self, X):
            yp = np.zeros(24)
            X[:, :-7] = self.scalerX.transform(X[:, :-7])
            for h in range(24):
                yp[h] = self.models[h].predict(X)[0]
            return self.scalerY.inverse_transform(yp.reshape(1, -1))

    return CompatLEAR


def lear_day(args: tuple) -> np.ndarray:
    """One LEAR forecast of the 24 hours after `day` with calibration window `cw` days. Top level for workers."""
    import pandas as pd

    index_ns, price, exog, day_ns, cw = args
    mod, _ = _lear_module()
    df = pd.DataFrame({"Price": price}, index=pd.DatetimeIndex(index_ns))
    for k, col in enumerate(exog.T, start=1):
        df[f"Exogenous {k}"] = col
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yp = _compat_lear(mod)(calibration_window=cw).recalibrate_and_forecast_next_day(
            df=df, calibration_window=cw, next_day_date=pd.Timestamp(day_ns))
    return np.asarray(yp, dtype=np.float64).ravel()


def predict_lear(task, workers: int) -> tuple[dict[str, list], dict]:
    """Point forecasts of the LEAR ensemble and of each calibration window, as fev predictions per window."""
    import fev
    import pandas as pd

    if task.horizon != 24:
        raise ValueError(f"LEAR forecasts one day of 24 hours; {task.task_name} has horizon {task.horizon}")
    known = list(task.known_dynamic_columns)
    ts_col = task.timestamp_column
    jobs, days = [], []
    for window in task.iter_windows():
        past, future = window.get_input_data()
        if len(past) != 1:
            raise ValueError(f"LEAR expects one series; {task.task_name} has {len(past)}")
        p, f = past[0], future[0]
        idx = np.concatenate([np.asarray(p[ts_col], dtype="datetime64[ns]"),
                              np.asarray(f[ts_col], dtype="datetime64[ns]")])
        if np.any(np.diff(idx.astype(np.int64)) != 3_600_000_000_000):
            raise ValueError(f"{task.task_name}: timestamps are not a regular hourly grid")
        day = idx[len(p[ts_col])]
        if pd.Timestamp(day).hour != 0:
            raise ValueError(f"{task.task_name}: window does not start at midnight ({day})")
        price = np.concatenate([np.asarray(p[task.target_columns[0]], dtype=np.float64), np.full(24, np.nan)])
        exog = np.column_stack([np.concatenate([np.asarray(p[c], dtype=np.float64), np.asarray(f[c], dtype=np.float64)])
                                for c in known])
        days.append(day)
        for cw in LEAR_WINDOWS:
            if len(p[ts_col]) < (cw + 7) * 24:
                raise ValueError(f"{task.task_name}: context shorter than the {cw}-day calibration window")
            jobs.append((idx, price, exog, day, cw))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(lear_day, jobs))
    wall = time.monotonic() - start
    n_cw = len(LEAR_WINDOWS)
    member = {cw: [out[i * n_cw + j] for i in range(len(days))] for j, cw in enumerate(LEAR_WINDOWS)}
    point = {"lear": [np.mean([member[cw][i] for cw in LEAR_WINDOWS], axis=0) for i in range(len(days))]}
    point.update({f"lear-{cw}": member[cw] for cw in LEAR_WINDOWS})
    predictions = {}
    for name, per_window in point.items():
        preds = []
        for window, yp in zip(task.iter_windows(), per_window, strict=True):
            df = pd.DataFrame(np.repeat(yp[:, None], len(QUANTILE_GRID), axis=1),
                              columns=[str(lv) for lv in QUANTILE_GRID])
            df["predictions"] = yp
            preds.append(fev.utils.convert_forecast_df_to_predictions(
                df, horizon=task.horizon, quantile_levels=list(QUANTILE_GRID), target_columns=window.target_columns))
        predictions[name] = preds
    _, path = _lear_module()
    meta = {"calibration_windows": list(LEAR_WINDOWS), "exogenous": known, "days": [str(d)[:10] for d in days],
            "wall_s": wall, "workers": workers, "epftoolbox_commit": EPFTOOLBOX_COMMIT,
            "lear_py_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return predictions, meta


def environment() -> dict[str, str]:
    """Versions of the packages that produce the A7 baselines (recorded at the code freeze)."""
    import sys
    from importlib.metadata import version

    pkgs = ["statsforecast", "statsmodels", "scikit-learn", "numpy", "pandas", "scipy", "fev", "epftoolbox"]
    env = {"python": sys.version.split()[0], "epftoolbox_commit": EPFTOOLBOX_COMMIT}
    for p in pkgs:
        try:
            env[p] = version(p)
        except Exception:  # noqa: BLE001
            env[p] = "not installed"
    return env


def limit_threads() -> None:
    """One BLAS/OpenMP thread per worker process, so parallel workers do not oversubscribe the cores."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
