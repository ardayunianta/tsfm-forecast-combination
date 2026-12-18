"""Ways to combine the quantile forecasts of several models into one forecast on the same grid.

Every function works on one window at a time: `members` is a list of arrays [N, H, D, Q] on QUANTILE_GRID.
Combiners that learn from data (best-on-past, greedy selection) only ever see windows before the one they combine.
"""

from __future__ import annotations

import numpy as np

from . import QUANTILE_GRID

GRID = np.asarray(QUANTILE_GRID)


def median_ensemble(members: list[np.ndarray]) -> np.ndarray:
    """Element-wise median of the members' quantiles. Keeps quantiles ordered when every member's are."""
    return np.sort(np.median(np.stack(members), axis=0), axis=-1)


def vincentization(members: list[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) average of the members' quantiles at each level, i.e. quantile averaging."""
    stacked = np.stack(members)
    w = np.full(len(members), 1.0 / len(members)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.tensordot(w, stacked, axes=(0, 0))


def linear_pool(members: list[np.ndarray], weights: np.ndarray | None = None, chunk: int = 4096) -> np.ndarray:
    """Quantiles of the mixture of the members' distributions (probability averaging, the linear opinion pool).

    Each member is read as a continuous distribution whose CDF is linear between its grid quantiles, with linear
    tails that reach 0 and 1 at the slope of the outermost segment; tied quantiles are point masses. The mixture CDF
    is then piecewise linear with knots at the union of the members' knots, so its inversion at the grid levels is
    exact. Unlike quantile averaging, this widens the intervals when members disagree.
    """
    m = len(members)
    w = np.full(m, 1.0 / m) if weights is None else np.asarray(weights, dtype=np.float64) / np.sum(weights)
    stacked = np.sort(np.stack(members).astype(np.float64), axis=-1)  # [M, ..., Q]
    shape = stacked.shape[1:-1]
    flat = stacked.reshape(m, -1, len(GRID))  # [M, R, Q]
    out = np.full((flat.shape[1], len(GRID)), np.nan)
    finite = np.all(np.isfinite(flat), axis=(0, 2))
    rows = np.flatnonzero(finite)
    for start in range(0, rows.size, chunk):
        r = rows[start : start + chunk]
        knots = [_extend_tails(flat[k, r]) for k in range(m)]  # each [R, K]
        xs = np.sort(np.concatenate(knots, axis=1), axis=1)  # [R, M*K]
        right = sum(w[k] * _piecewise_cdf(knots[k], xs, strict=False) for k in range(m))
        left = sum(w[k] * _piecewise_cdf(knots[k], xs, strict=True) for k in range(m))
        out[r] = _invert(np.repeat(xs, 2, axis=1), np.stack([left, right], axis=2).reshape(len(r), -1))
    return out.reshape(*shape, len(GRID))


_LEVELS_EXT = np.concatenate([[0.0], GRID, [1.0]])


def _extend_tails(q: np.ndarray) -> np.ndarray:
    """Add the points where a member's CDF reaches 0 and 1, extending its outermost segments: [R, Q] -> [R, Q+2]."""
    lo = q[:, :1] - (q[:, 1:2] - q[:, :1]) * (GRID[0] / (GRID[1] - GRID[0]))
    hi = q[:, -1:] + (q[:, -1:] - q[:, -2:-1]) * ((1.0 - GRID[-1]) / (GRID[-1] - GRID[-2]))
    return np.concatenate([lo, q, hi], axis=1)


def _piecewise_cdf(knots: np.ndarray, x: np.ndarray, strict: bool) -> np.ndarray:
    """CDF through (knots, _LEVELS_EXT) at x [R, P]: F(x) if not strict, the left limit F(x-) if strict."""
    n_knots = knots.shape[1]
    below = (knots[:, None, :] < x[:, :, None]) if strict else (knots[:, None, :] <= x[:, :, None])
    c = below.sum(-1)  # number of knots below x, 0..K
    ci = np.clip(c, 1, n_knots - 1)
    lo = np.take_along_axis(knots, ci - 1, axis=1)
    hi = np.take_along_axis(knots, ci, axis=1)
    gap = hi - lo
    frac = np.clip(np.divide(x - lo, gap, out=np.ones_like(x), where=gap > 0), 0.0, 1.0)
    f = _LEVELS_EXT[ci - 1] + (_LEVELS_EXT[ci] - _LEVELS_EXT[ci - 1]) * frac
    return np.where(c == 0, 0.0, np.where(c == n_knots, 1.0, f))


def _invert(xs: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Quantiles at GRID of a CDF given by points (xs, cdf) [R, P], both nondecreasing along P, cdf from 0 to 1."""
    cdf = np.maximum.accumulate(cdf, axis=1)  # repeated knots (e.g. identical members) would otherwise dip
    out = np.empty((xs.shape[0], len(GRID)))
    for i, p in enumerate(GRID):
        j = np.clip((cdf < p).sum(axis=1), 1, xs.shape[1] - 1)[:, None]
        x0, x1 = np.take_along_axis(xs, j - 1, 1)[:, 0], np.take_along_axis(xs, j, 1)[:, 0]
        f0, f1 = np.take_along_axis(cdf, j - 1, 1)[:, 0], np.take_along_axis(cdf, j, 1)[:, 0]
        step = f1 - f0
        frac = np.divide(p - f0, step, out=np.zeros_like(step), where=step > 0)
        out[:, i] = x0 + np.clip(frac, 0.0, 1.0) * (x1 - x0)
    return out


def scaled_quantile_loss(q: np.ndarray, y: np.ndarray, scale: np.ndarray) -> float:
    """Mean pinball loss over the grid, each item scaled by its seasonal scale [N, D]; ignores missing values.

    A fast stand-in for fev's SQL used as the selection objective; reported results always use fev's SQL.
    """
    diff = y[..., None] - q  # [N, H, D, Q]
    pinball = np.maximum(GRID * diff, (GRID - 1.0) * diff)
    scaled = pinball / scale[:, None, :, None]
    scaled = scaled[np.isfinite(scaled)]
    return float(scaled.mean()) if scaled.size else np.nan


def best_on_past(past_losses: dict[str, list[float]]) -> str:
    """Name of the member with the lowest mean loss over past windows."""
    return min(past_losses, key=lambda name: np.nanmean(past_losses[name]))


def greedy_selection(
    past_members: dict[str, list[np.ndarray]],
    past_truth: list[np.ndarray],
    past_scales: list[np.ndarray],
    steps: int = 100,
) -> dict[str, float]:
    """Caruana et al. (2004) forward selection with replacement, scored by quantile loss on past windows.

    Starts from the single best member, then repeatedly adds (with replacement) the member whose inclusion most
    lowers the loss of the quantile-averaged ensemble. Returns weights (selection counts / steps).
    """
    names = list(past_members)
    counts = {n: 0 for n in names}
    current = [np.zeros_like(q) for q in past_members[names[0]]]  # running sum per past window
    total = 0
    for _ in range(steps):
        best_name, best_loss = None, np.inf
        for n in names:
            loss = np.nanmean([
                scaled_quantile_loss((current[w] + past_members[n][w]) / (total + 1), past_truth[w], past_scales[w])
                for w in range(len(past_truth))
            ])
            if loss < best_loss:
                best_name, best_loss = n, loss
        counts[best_name] += 1
        total += 1
        current = [current[w] + past_members[best_name][w] for w in range(len(past_truth))]
    return {n: c / total for n, c in counts.items()}
