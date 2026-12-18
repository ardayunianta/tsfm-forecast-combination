"""Accuracy, calibration and interval metrics on cached quantile forecasts.

Point and quantile accuracy reuse fev's own metric code (SQL, MASE), so task-level numbers on the official nine
quantile levels match the fev-bench leaderboard. Coverage and interval scores are added on top of them.
All forecast arrays are [N, H, D, Q] on QUANTILE_GRID; truth arrays are [N, H, D].
"""

from __future__ import annotations

import numpy as np
from fev.metrics import _abs_seasonal_error_per_item, get_metric

from . import INTERVALS, QUANTILE_GRID, TASK_QUANTILES, level_index
from .cache import Truth

_SQL = get_metric("SQL")
_MASE = get_metric("MASE")
_MEDIAN = level_index(QUANTILE_GRID, 0.5)


def _subset(q: np.ndarray, levels: list[float]) -> np.ndarray:
    return q[..., [level_index(QUANTILE_GRID, lv) for lv in levels]]


def _fev_arrays(truth: Truth, w: int, q: np.ndarray) -> dict[str, np.ndarray]:
    return dict(
        y_true=truth.y_true[w],
        y_pred=q[..., _MEDIAN],
        y_past=truth.y_past[w],
        y_past_lengths=truth.y_past_lengths[w],
    )


def sql(truth: Truth, w: int, q: np.ndarray, levels: list[float] = TASK_QUANTILES) -> float:
    """fev's scaled quantile loss for window `w`, averaged over target dimensions."""
    scores = _SQL.compute(
        **_fev_arrays(truth, w, q),
        q_pred=_subset(q, levels),
        seasonality=truth.seasonality,
        quantile_levels=levels,
        reduce_axes=(0, 1),
    )
    return float(np.mean(scores))


def mase(truth: Truth, w: int, q: np.ndarray) -> float:
    scores = _MASE.compute(
        **_fev_arrays(truth, w, q),
        q_pred=q,
        seasonality=truth.seasonality,
        quantile_levels=list(QUANTILE_GRID),
        reduce_axes=(0, 1),
    )
    return float(np.mean(scores))


def seasonal_scale(truth: Truth, w: int) -> np.ndarray:
    """In-sample mean absolute seasonal difference per item and target [N, D] (NaN if undefined or zero)."""
    s = _abs_seasonal_error_per_item(
        y_past=truth.y_past[w], y_past_lengths=truth.y_past_lengths[w], seasonality=truth.seasonality
    )
    s = np.asarray(s, dtype=np.float64)
    return np.where(s > 0, s, np.nan)


def interval_bounds(q: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
    lo_level, hi_level = INTERVALS[coverage]
    return q[..., level_index(QUANTILE_GRID, lo_level)], q[..., level_index(QUANTILE_GRID, hi_level)]


def covered(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """1.0 where lo <= y <= hi, 0.0 outside, NaN where y is missing. Shape of y."""
    inside = ((y >= lo) & (y <= hi)).astype(np.float64)
    return np.where(np.isfinite(y), inside, np.nan)


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, coverage: float) -> np.ndarray:
    """Winkler / interval score (Gneiting & Raftery 2007): width plus 2/alpha times the miss distance."""
    alpha = 1.0 - coverage
    score = (hi - lo) + (2.0 / alpha) * np.clip(lo - y, 0, None) + (2.0 / alpha) * np.clip(y - hi, 0, None)
    return np.where(np.isfinite(y), score, np.nan)


def window_metrics(truth: Truth, w: int, q: np.ndarray) -> dict[str, float]:
    """All scalar metrics for one window; interval metrics are scaled by the seasonal scale (MSIS-style)."""
    y = truth.y_true[w]
    scale = seasonal_scale(truth, w)[:, None, :]  # [N, 1, D]
    out = {
        "SQL": sql(truth, w, q),
        "SQL_grid": sql(truth, w, q, levels=list(QUANTILE_GRID)),
        "MASE": mase(truth, w, q),
    }
    for c in INTERVALS:
        lo, hi = interval_bounds(q, c)
        pct = int(round(c * 100))
        out[f"cov{pct}"] = float(np.nanmean(covered(y, lo, hi)))
        out[f"msis{pct}"] = float(np.nanmean(interval_score(y, lo, hi, c) / scale))
        out[f"width{pct}"] = float(np.nanmean((hi - lo) / scale))
    return out


def coverage_by_horizon(truth: Truth, windows: list[int], qs: list[np.ndarray], coverage: float) -> np.ndarray:
    """Empirical coverage per horizon step [H], pooled over items, targets and the given windows."""
    hits = []
    for w, q in zip(windows, qs, strict=True):
        lo, hi = interval_bounds(q, coverage)
        hits.append(covered(truth.y_true[w], lo, hi))  # [N, H, D]
    stacked = np.concatenate([h.transpose(1, 0, 2).reshape(h.shape[1], -1) for h in hits], axis=1)
    return np.nanmean(stacked, axis=1)
