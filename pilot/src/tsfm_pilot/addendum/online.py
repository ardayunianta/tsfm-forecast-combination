"""A8 of ADDENDUM_PLAN.md: online (BOA) and regression (constrained QRA) combiners, per-level loss, Murphy diagrams.

Both combiners keep one weight vector per quantile level, shared by all items, targets and horizon steps of a task,
and learn only from windows before the one they forecast. Their combined quantiles are sorted across levels so
that they stay ordered.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .. import QUANTILE_GRID
from .lacp import BOA
from .scores import pinball

GRID = np.asarray(QUANTILE_GRID)


def boa_combiner(td, names: list[str]) -> list[np.ndarray]:
    """Pointwise BOA on the pinball loss at each grid level (CRPS learning without smoothing), from equal weights."""
    k = len(names)
    learners = [BOA(k) for _ in GRID]
    out = []
    for w in range(td.num_windows):
        stacked = np.stack([td.forecasts[n][w] for n in names])  # [K, N, H, D, Q]
        weights = np.stack([b.weights for b in learners], axis=1)  # [K, Q]
        agg = np.einsum("kq,k...q->...q", weights, stacked)
        out.append(np.sort(agg, axis=-1))
        y = td.truth.y_true[w]
        s = td.scales[w][:, None, :]
        fin = np.isfinite(y)
        for j, b in enumerate(learners):
            g = (np.where(y < agg[..., j], 1.0, 0.0) - GRID[j]) / s
            diff = agg[..., j][None] - stacked[..., j]
            r = np.array([np.mean((g * diff[i])[fin & np.isfinite(diff[i])]) for i in range(k)])
            b.update(r)
    return out


def qra_combiner(td, names: list[str]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Constrained QRA: per level, non-negative weights summing to one that minimise the scaled pinball loss over
    earlier windows, solved exactly as a linear programme (HiGHS). Fitted only for evaluated windows; other windows
    get equal weights (they are never scored). Returns the forecasts and the weights [Q, K] per window."""
    k = len(names)
    out, weights_out = [], []
    for w in range(td.num_windows):
        stacked = np.stack([td.forecasts[n][w] for n in names])
        if w < td.burn_in:
            wts = np.full((len(GRID), k), 1.0 / k)
        else:
            wts = np.stack([_fit_level(td, names, w, j) for j in range(len(GRID))])
        weights_out.append(wts)
        out.append(np.sort(np.einsum("qk,k...q->...q", wts, stacked), axis=-1))
    return out, weights_out


def _fit_level(td, names: list[str], w: int, j: int) -> np.ndarray:
    xs, ys = [], []
    for v in range(w):
        y = td.truth.y_true[v]
        s = td.scales[v][:, None, :]
        q = np.stack([td.forecasts[n][v][..., j] / s for n in names], axis=-1)  # [N, H, D, K]
        ok = np.isfinite(y) & np.all(np.isfinite(q), axis=-1)
        xs.append(q[ok])
        ys.append((y / s)[ok])
    x, y = np.concatenate(xs), np.concatenate(ys)
    n, k = x.shape
    tau = GRID[j]
    # Primal: min sum tau u+ + (1 - tau) u-  s.t.  x w + u+ - u- = y,  sum w = 1,  w, u+, u- >= 0.
    # Solved through its dual, which has only k constraints instead of n:
    #   max y'd + lam  s.t.  tau - 1 <= d <= tau,  x'd + lam <= 0.
    # The weights are minus the multipliers of the k dual constraints. On kdd_cup_2022_1D (16,884 rows) this
    # returns the same weights and objective as the primal, 50-90 times faster.
    c = np.concatenate([-y, [-1.0]])
    a_ub = np.hstack([x.T, np.ones((k, 1))])
    bounds = np.vstack([np.tile([tau - 1.0, tau], (n, 1)), [[-np.inf, np.inf]]])
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(k), bounds=bounds, method="highs")
    if not res.success:
        return np.full(k, 1.0 / k)
    wts = np.clip(-res.ineqlin.marginals, 0, None)
    return wts / wts.sum() if wts.sum() > 0 else np.full(k, 1.0 / k)


def per_level_loss(td, names: list[str]) -> list[dict]:
    """Mean scaled pinball loss of each forecast at each of the 21 levels over evaluated windows."""
    rows = []
    for name in names:
        tot = np.zeros(len(GRID))
        cnt = np.zeros(len(GRID))
        for w in td.eval_windows:
            loss = pinball(td.truth.y_true[w], td.forecasts[name][w], GRID) / td.scales[w][:, None, :, None]
            fin = np.isfinite(loss)
            tot += np.where(fin, loss, 0).reshape(-1, len(GRID)).sum(0)
            cnt += fin.reshape(-1, len(GRID)).sum(0)
        rows += [{"task": td.task, "forecast": name, "level": float(GRID[j]), "loss": float(tot[j] / max(cnt[j], 1))}
                 for j in range(len(GRID))]
    return rows


def murphy(td, names: list[str], taus=(0.1, 0.5, 0.9), n_theta: int = 200) -> list[dict]:
    """Mean elementary quantile score S_theta = (1{y < x} - tau)(1{theta < x} - 1{theta < y}) on the scaled values,
    over a grid of theta between the 1st and 99th percentiles of the scaled outcomes (Ehm et al. 2016)."""
    from .. import level_index

    ys = np.concatenate([(td.truth.y_true[w] / td.scales[w][:, None, :]).ravel() for w in td.eval_windows])
    fin_all = np.isfinite(ys)
    thetas = np.linspace(*np.quantile(ys[fin_all], [0.01, 0.99]), n_theta)
    rows = []
    for name in names:
        for tau in taus:
            j = level_index(QUANTILE_GRID, tau)
            xs = np.concatenate([(td.forecasts[name][w][..., j] / td.scales[w][:, None, :]).ravel()
                                 for w in td.eval_windows])
            ok = fin_all & np.isfinite(xs)
            x, y = xs[ok], ys[ok]
            a = np.where(y < x, 1.0, 0.0) - tau
            scores = [float(np.mean(a * ((t < x).astype(float) - (t < y).astype(float)))) for t in thetas]
            rows += [{"task": td.task, "forecast": name, "tau": tau, "theta": float(t), "score": sc}
                     for t, sc in zip(thetas, scores)]
    return rows
