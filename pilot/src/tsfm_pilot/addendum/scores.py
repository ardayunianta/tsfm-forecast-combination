"""Scores used by the addendum: fev's SQL per window, scaled pinball loss, and exact CRPS of piecewise-linear CDFs."""

from __future__ import annotations

import numpy as np

from .. import QUANTILE_GRID, TASK_QUANTILES, level_index
from ..combiners import _extend_tails, _piecewise_cdf
from ..metrics import sql

GRID = np.asarray(QUANTILE_GRID)
TASK_IDX = [level_index(QUANTILE_GRID, lv) for lv in TASK_QUANTILES]


def window_sql(td, name: str) -> np.ndarray:
    """fev's SQL (9 official levels) of forecast `name` for every window of the task [W]."""
    return np.array([sql(td.truth, w, q) for w, q in enumerate(td.forecasts[name])])


def pinball(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Pinball loss of quantiles q [..., L] at `levels` [L] against y [...]: shape [..., L]."""
    diff = y[..., None] - q
    return np.maximum(levels * diff, (levels - 1.0) * diff)


def scaled_pinball(td, w: int, q: np.ndarray, idx: list[int] | None = None) -> np.ndarray:
    """Pinball loss divided by the item's robust seasonal scale, at grid positions `idx`: [N, H, D, L]."""
    idx = TASK_IDX if idx is None else idx
    s = td.scales[w][:, None, :, None]
    return pinball(td.truth.y_true[w], q[..., idx], GRID[idx]) / s


def bracketing_term(y: np.ndarray, members: list[np.ndarray]) -> np.ndarray:
    """A = 1/2 (mean_i |y - q_i| - |y - mean_i q_i|) per element: never negative (ADDENDUM_PLAN.md, A2)."""
    stacked = np.stack(members)  # [M, ..., L]
    return 0.5 * (np.abs(y[None, ..., None] - stacked).mean(axis=0) - np.abs(y[..., None] - stacked.mean(axis=0)))


def _sq_integral(a: np.ndarray, b: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Integral over a segment of length dx of g^2, where g is linear from a to b."""
    return dx * (a * a + a * b + b * b) / 3.0


def crps_terms(y: np.ndarray, members: list[np.ndarray], reference: np.ndarray, scale: np.ndarray,
               chunk: int = 4096) -> dict[str, float]:
    """Exact CRPS on piecewise-linear CDFs (the linear pool's member reading in combiners.py), scaled per item.

    Returns the mean over finite points of: each member's CRPS (averaged over members), the equal-weight linear
    pool's CRPS, the reference's CRPS and the disagreement term sum_{i<j} w_i w_j int (F_i - F_j)^2. The identity
    CRPS(pool) = mean member CRPS - disagreement holds exactly; `identity_residual` reports how closely it does.
    """
    m = len(members)
    w = 1.0 / m
    flat_y = y.reshape(-1)
    flat_s = np.broadcast_to(scale, y.shape).reshape(-1)
    knots = [_flat(q) for q in members]
    ref = _flat(reference)
    ok = np.isfinite(flat_y) & np.all([np.all(np.isfinite(k), axis=1) for k in knots + [ref]], axis=0)
    rows = np.flatnonzero(ok)
    sums = dict(member=0.0, pool=0.0, reference=0.0, disagreement=0.0)
    for start in range(0, rows.size, chunk):
        r = rows[start: start + chunk]
        yy = flat_y[r][:, None]
        ks = [_extend_tails(k[r]) for k in knots]
        kr = _extend_tails(ref[r])
        xs = np.sort(np.concatenate(ks + [kr, yy], axis=1), axis=1)
        a, b = xs[:, :-1], xs[:, 1:]
        dx = b - a
        step_a, step_b = (a >= yy).astype(float), (b > yy).astype(float)
        fa = [_piecewise_cdf(k, a, strict=False) for k in ks]
        fb = [_piecewise_cdf(k, b, strict=True) for k in ks]
        ra, rb = _piecewise_cdf(kr, a, strict=False), _piecewise_cdf(kr, b, strict=True)
        s = flat_s[r]
        member = sum(_sq_integral(fa[i] - step_a, fb[i] - step_b, dx).sum(1) for i in range(m)) / m
        pa, pb = sum(fa) / m, sum(fb) / m
        pool = _sq_integral(pa - step_a, pb - step_b, dx).sum(1)
        refc = _sq_integral(ra - step_a, rb - step_b, dx).sum(1)
        dis = sum(w * w * _sq_integral(fa[i] - fa[j], fb[i] - fb[j], dx).sum(1)
                  for i in range(m) for j in range(i + 1, m))
        sums["member"] += float((member / s).sum())
        sums["pool"] += float((pool / s).sum())
        sums["reference"] += float((refc / s).sum())
        sums["disagreement"] += float((dis / s).sum())
    n = max(rows.size, 1)
    out = {k: v / n for k, v in sums.items()}
    out["identity_residual"] = out["pool"] - (out["member"] - out["disagreement"])
    out["n_points"] = int(rows.size)
    return out


def _flat(q: np.ndarray) -> np.ndarray:
    return np.sort(q.reshape(-1, q.shape[-1]).astype(np.float64), axis=1)
