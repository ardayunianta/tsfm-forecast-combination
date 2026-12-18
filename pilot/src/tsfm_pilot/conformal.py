"""Conformal wrappers that recalibrate central prediction intervals using earlier evaluation windows only.

fev's evaluation windows of a task are consecutive and do not overlap (step = horizon), so every window before
window t was fully observed at t's forecast time: calibrating on windows 0..t-1 leaks nothing.

Methods (all per horizon step, with scores normalised by each series' seasonal scale so items can be pooled):
    raw    the model's own interval
    split  split conformal around the median: score |y - median| / s           (Lei et al., 2018)
    cqr    conformalized quantile regression: score max(lo - y, y - hi) / s    (Romano et al., 2019)
    aci    adaptive conformal inference on top of the CQR scores               (Gibbs & Candès, 2021)

A single item gives only t scores per horizon step at window t, too few for a 98% quantile. Scores from
neighbouring horizon steps are therefore pooled, widening the neighbourhood until it holds at least `min_scores`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import INTERVALS, QUANTILE_GRID, level_index
from .cache import Truth
from .metrics import interval_bounds, seasonal_scale

METHODS = ("raw", "split", "cqr", "aci")
_MEDIAN = level_index(QUANTILE_GRID, 0.5)


@dataclass
class Intervals:
    """Recalibrated intervals for the evaluated windows of one task: lo[c][i], hi[c][i] are [N, H, D]."""

    windows: list[int]
    lo: dict[float, list[np.ndarray]]
    hi: dict[float, list[np.ndarray]]


def default_burn_in(num_windows: int) -> int:
    """Windows kept for calibration before the first evaluated window: 5 of 20, 2 of 10 or 11."""
    return max(2, num_windows // 4)


def robust_scale(truth: Truth, w: int) -> np.ndarray:
    """Seasonal scale [N, D] with undefined or zero entries replaced by the window's median scale (or 1)."""
    s = seasonal_scale(truth, w)
    fill = np.nanmedian(s) if np.any(np.isfinite(s)) else 1.0
    return np.where(np.isfinite(s), s, fill)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ceil((n + 1) level)-th smallest score, capped at the largest score when that rank exceeds n."""
    scores = np.sort(scores[np.isfinite(scores)])
    n = scores.size
    if n == 0:
        return np.nan
    rank = math.ceil((n + 1) * min(max(level, 0.0), 1.0))
    return float(scores[min(max(rank, 1), n) - 1])


def horizon_quantiles(scores: np.ndarray, levels: np.ndarray, min_scores: int) -> np.ndarray:
    """Per horizon step h, the conformal quantile at levels[h] of the scores at steps h-k..h+k.

    `scores` is [R, H] (rows = earlier windows x items x targets); k grows from 0 until at least `min_scores`
    finite scores are pooled or the whole horizon is used.
    """
    n_rows, horizon = scores.shape
    finite = np.isfinite(scores).sum(axis=0)
    cum = np.concatenate([[0], np.cumsum(finite)])
    out = np.empty(horizon)
    for h in range(horizon):
        k = 0
        while True:
            a, b = max(0, h - k), min(horizon, h + k + 1)
            if cum[b] - cum[a] >= min_scores or (a == 0 and b == horizon):
                break
            k += 1
        out[h] = conformal_quantile(scores[:, a:b].ravel(), levels[h])
    return out


def _as_rows(x: np.ndarray) -> np.ndarray:
    """[N, H, D] -> [N * D, H]."""
    return x.transpose(0, 2, 1).reshape(-1, x.shape[1])


def calibrate(
    truth: Truth,
    qs: list[np.ndarray],
    method: str,
    burn_in: int | None = None,
    min_scores: int = 50,
    aci_gamma: float = 0.05,
) -> Intervals:
    """Intervals at every nominal coverage in INTERVALS for windows burn_in..W-1, calibrated on earlier windows."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    n_windows = len(qs)
    burn_in = default_burn_in(n_windows) if burn_in is None else burn_in
    windows = list(range(burn_in, n_windows))
    scales = [robust_scale(truth, w) for w in range(n_windows)]
    lo_out: dict[float, list[np.ndarray]] = {c: [] for c in INTERVALS}
    hi_out: dict[float, list[np.ndarray]] = {c: [] for c in INTERVALS}

    for c in INTERVALS:
        horizon = qs[0].shape[1]
        alpha_t = np.full(horizon, 1.0 - c)  # ACI's running miscoverage target, one per horizon step
        scores = []
        for w in range(n_windows):
            y, q, s = truth.y_true[w], qs[w], scales[w][:, None, :]
            lo, hi = interval_bounds(q, c)
            med = q[..., _MEDIAN]
            if w >= burn_in:
                if method == "raw":
                    new_lo, new_hi = lo, hi
                else:
                    cal = np.concatenate(scores, axis=0)
                    levels = np.full(horizon, c) if method != "aci" else 1.0 - alpha_t
                    qhat = horizon_quantiles(cal, levels, min_scores)[None, :, None]  # [1, H, 1]
                    if method == "split":
                        new_lo, new_hi = med - qhat * s, med + qhat * s
                    else:
                        new_lo, new_hi = lo - qhat * s, hi + qhat * s
                        new_lo, new_hi = np.minimum(new_lo, new_hi), np.maximum(new_lo, new_hi)
                lo_out[c].append(new_lo)
                hi_out[c].append(new_hi)
                if method == "aci":
                    miss = 1.0 - ((y >= new_lo) & (y <= new_hi)).astype(float)
                    miss = np.where(np.isfinite(y), miss, np.nan)
                    err = np.nanmean(_as_rows(miss), axis=0)  # [H]
                    alpha_t = alpha_t + aci_gamma * ((1.0 - c) - np.nan_to_num(err, nan=1.0 - c))
            # this window's scores become available for later windows
            if method == "split":
                score = np.abs(y - med) / s
            else:
                score = np.maximum(lo - y, y - hi) / s
            scores.append(_as_rows(score))
    return Intervals(windows=windows, lo=lo_out, hi=hi_out)
