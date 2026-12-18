"""A covariate-aware quantile LightGBM baseline (the supervised member for hypothesis H4).

Direct multi-horizon design, global across the series of a task, retrained at every window's cutoff on data before
that cutoff:
  - one training example per (series, origin o, step h), target y[o + h]; origins are spaced by the seasonality
    so their phase matches the real forecast origin;
  - features: step h; calendar of the target time; the task's known covariates at the target time; the last value
    and the past-only covariates at the origin; seasonal lags y[t - k s] that are observed at the origin (smallest
    k with k s >= h, the next one, and the weekly-equivalent lag);
  - target and lag values are standardised per (series, origin) by the mean of the last season and the standard
    deviation of the last max(7 s, H) steps, so that series of different magnitude share one model;
  - one LightGBM model per quantile level of the 21-level grid; crossings are removed by sorting.

The fev-bench "LightGBM" leaderboard entry is a point forecast (all quantiles equal), so it cannot stand in here.
"""

from __future__ import annotations

import time

import datasets
import fev
import numpy as np
import pandas as pd

from . import QUANTILE_GRID


class LightGBMQuantile:
    def __init__(
        self,
        num_boost_round: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_rows: int = 200_000,
        min_origins: int = 10,
        max_origins: int = 400,
        retrain_every: int = 1,
        num_threads: int = 0,
        seed: int = 0,
    ):
        self.params = {
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "num_threads": num_threads,
            "seed": seed,
        }
        self.num_boost_round = num_boost_round
        self.max_rows = max_rows
        self.min_origins = min_origins
        self.max_origins = max_origins
        self.retrain_every = retrain_every
        self.training_time = 0.0
        self.inference_time = 0.0

    # ---------------------------------------------------------------- data
    @staticmethod
    def _series(window: fev.EvaluationWindow, task: fev.Task) -> list[dict]:
        past, future, _ = fev.convert_input_data(window, adapter="pandas", as_univariate=True)
        id_col, ts_col = window.id_column, window.timestamp_column
        known = [c for c in task.known_dynamic_columns if c in past.columns]
        past_only = [c for c in task.past_dynamic_columns if c in past.columns]
        series = []
        future_groups = dict(tuple(future.groupby(id_col, sort=False))) if len(future) else {}
        for sid, g in past.groupby(id_col, sort=False):
            f = future_groups.get(sid)
            if f is None:
                raise ValueError(f"no future rows for series {sid}")
            times = pd.DatetimeIndex(pd.concat([g[ts_col], f[ts_col]], ignore_index=True))
            k_all = _numeric(pd.concat([g[known], f[known]], ignore_index=True), known)
            series.append({
                "id": sid,
                "y": pd.to_numeric(g["target"], errors="coerce").to_numpy(dtype=np.float64),
                "known": k_all,
                "past": _numeric(g, past_only),
                "times": times,
            })
        return series

    def _rows(self, s: dict, origins: np.ndarray, horizon: int, season: int):
        """Features, standardised target, and the level and scale used, for the given origins of one series."""
        y, n_hist = s["y"], len(s["y"])
        ys = pd.Series(y)
        level = ys.rolling(season, min_periods=1).mean().to_numpy()
        spread = ys.rolling(max(7 * season, horizon), min_periods=2).std().to_numpy()
        absmean = ys.abs().rolling(max(7 * season, horizon), min_periods=1).mean().to_numpy()

        o = np.repeat(origins, horizon)
        h = np.tile(np.arange(1, horizon + 1), len(origins))
        t = o + h
        lev = level[o]
        sc = spread[o]
        sc = np.where(np.isfinite(sc) & (sc > 0), sc, np.nan)
        sc = np.where(np.isfinite(sc), sc, 1e-3 * (np.nan_to_num(absmean[o]) + 1.0))

        def at(idx: np.ndarray) -> np.ndarray:
            ok = (idx >= 0) & (idx < n_hist)
            out = np.full(idx.shape, np.nan)
            out[ok] = y[idx[ok]]
            return out

        k0 = np.ceil(h / season).astype(int)
        week = 7 * season
        kw = np.ceil(h / week).astype(int)
        times = s["times"][t]
        cols = [
            h,
            times.hour + times.minute / 60.0,
            times.dayofweek,
            times.month,
            times.dayofyear,
            (at(o) - lev) / sc,
            (at(t - k0 * season) - lev) / sc,
            (at(t - (k0 + 1) * season) - lev) / sc,
            (at(t - kw * week) - lev) / sc,
            np.log1p(np.abs(lev)) * np.sign(lev),
            np.log(sc),
        ]
        if s["known"].shape[1]:
            cols += list(s["known"][t].T)
        if s["past"].shape[1]:
            cols += list(s["past"][o].T)
        x = np.column_stack(cols).astype(np.float32)
        target = (at(t) - lev) / sc
        return x, target, lev, sc

    # ---------------------------------------------------------------- fit / predict
    def _fit(self, series: list[dict], horizon: int, season: int):
        import lightgbm as lgb

        per_origin = len(series) * horizon
        n_origins = int(np.clip(self.max_rows // max(per_origin, 1), self.min_origins, self.max_origins))
        xs, ts = [], []
        for s in series:
            last = len(s["y"]) - 1 - horizon  # latest origin whose targets are all observed
            origins = last - season * np.arange(n_origins)
            origins = origins[origins >= season][::-1]
            if origins.size == 0:
                continue
            x, target, _, _ = self._rows(s, origins, horizon, season)
            keep = np.isfinite(target)
            xs.append(x[keep])
            ts.append(target[keep])
        x, target = np.concatenate(xs), np.concatenate(ts)
        data = lgb.Dataset(x, target, free_raw_data=False)
        models = []
        for q in QUANTILE_GRID:
            params = {**self.params, "objective": "quantile", "alpha": q}
            models.append(lgb.train(params, data, num_boost_round=self.num_boost_round))
        return models

    def _predict(self, models, series: list[dict], horizon: int, season: int) -> np.ndarray:
        out = []
        for s in series:
            origin = np.array([len(s["y"]) - 1])
            x, _, lev, sc = self._rows(s, origin, horizon, season)
            q = np.column_stack([m.predict(x) for m in models])  # [H, Q] standardised
            out.append(np.sort(lev[:, None] + sc[:, None] * q, axis=1))
        return np.stack(out)  # [S, H, Q]

    def predict_task(self, task: fev.Task) -> tuple[list[datasets.DatasetDict], float]:
        """Predictions for every window on the 21-level grid; returns (predictions, training + inference seconds)."""
        season = max(1, int(task.seasonality))
        predictions, models = [], None
        start = time.monotonic()
        for i, window in enumerate(task.iter_windows()):
            series = self._series(window, task)
            t0 = time.monotonic()
            if models is None or i % self.retrain_every == 0:
                models = self._fit(series, task.horizon, season)
            t1 = time.monotonic()
            q = self._predict(models, series, task.horizon, season)
            t2 = time.monotonic()
            self.training_time += t1 - t0
            self.inference_time += t2 - t1
            flat = q.reshape(-1, len(QUANTILE_GRID))
            df = pd.DataFrame(flat, columns=[str(lv) for lv in QUANTILE_GRID])
            df["predictions"] = df["0.5"]
            predictions.append(fev.utils.convert_forecast_df_to_predictions(
                df, horizon=task.horizon, quantile_levels=list(QUANTILE_GRID), target_columns=window.target_columns,
            ))
        return predictions, time.monotonic() - start


def _numeric(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.zeros((len(df), 0))
    out = []
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.isna().all() and df[c].notna().any():  # non-numeric: ordinal codes
            v = pd.Series(pd.Categorical(df[c]).codes, index=df.index).replace(-1, np.nan)
        out.append(v.to_numpy(dtype=np.float64))
    return np.column_stack(out)
