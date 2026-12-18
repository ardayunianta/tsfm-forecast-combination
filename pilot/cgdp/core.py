"""Shared pieces for the CGDP go/no-go checks (CHECKS_PLAN.md): exact CRPS and Cramér distances of piecewise-linear
CDFs, the simplex QP, empirical-Bayes gap shrinkage, and the CGDP weights.

Imports the frozen `tsfm_pilot` code read-only; nothing here changes it.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from tsfm_pilot import QUANTILE_GRID, TASK_QUANTILES, level_index
from tsfm_pilot.cache import load_forecasts, load_truth
from tsfm_pilot.combiners import _extend_tails, _piecewise_cdf, linear_pool, vincentization
from tsfm_pilot.conformal import default_burn_in, robust_scale
from tsfm_pilot.metrics import sql

PILOT = Path(__file__).resolve().parents[1]
OUT = PILOT / "results" / "cgdp_checks"
STATS = OUT / "stats"

MODELS = ["chronos-3-small", "chronos-2", "timestral-209m", "chronos-3-base"]
MEMBERS = MODELS[:3]
REF = 3  # index of Chronos-3 Base among MODELS
GRID = np.asarray(QUANTILE_GRID)
TASK_IDX = [level_index(QUANTILE_GRID, lv) for lv in TASK_QUANTILES]
TASK_LEVELS = GRID[TASK_IDX]


def _sq_integral(a: np.ndarray, b: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Integral over a segment of length dx of g^2, where g is linear from a to b."""
    return dx * (a * a + a * b + b * b) / 3.0


def point_stats(y: np.ndarray, qs: list[np.ndarray], chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Exact CRPS of each forecast and the Cramér distance of every pair, per point (unscaled).

    y [P]; qs: K arrays [P, Q] on the 21-level grid. Each forecast is read as the piecewise-linear CDF with linear
    tails used by the frozen linear pool. Returns crps [P, K] and dist [P, K, K]; NaN where y or a forecast is
    missing. Both are exact: between consecutive points of the union of all knots and y every CDF is linear.
    """
    k_models = len(qs)
    p = y.shape[0]
    crps = np.full((p, k_models), np.nan)
    dist = np.full((p, k_models, k_models), np.nan)
    sorted_q = [np.sort(q.astype(np.float64), axis=1) for q in qs]
    ok = np.isfinite(y) & np.all([np.all(np.isfinite(q), axis=1) for q in sorted_q], axis=0)
    rows = np.flatnonzero(ok)
    for start in range(0, rows.size, chunk):
        r = rows[start:start + chunk]
        yy = y[r][:, None]
        knots = [_extend_tails(q[r]) for q in sorted_q]
        xs = np.sort(np.concatenate(knots + [yy], axis=1), axis=1)
        a, b = xs[:, :-1], xs[:, 1:]
        dx = b - a
        step_a, step_b = (a >= yy).astype(float), (b > yy).astype(float)
        fa = [_piecewise_cdf(k, a, strict=False) for k in knots]
        fb = [_piecewise_cdf(k, b, strict=True) for k in knots]
        for i in range(k_models):
            crps[r, i] = _sq_integral(fa[i] - step_a, fb[i] - step_b, dx).sum(1)
            dist[r, i, i] = 0.0
        for i, j in combinations(range(k_models), 2):
            v = _sq_integral(fa[i] - fa[j], fb[i] - fb[j], dx).sum(1)
            dist[r, i, j] = v
            dist[r, j, i] = v
    return crps, dist


def pinball9(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Mean pinball loss over the 9 official levels per point: y [...], q [..., Q] -> [...]."""
    diff = y[..., None] - q[..., TASK_IDX]
    return np.maximum(TASK_LEVELS * diff, (TASK_LEVELS - 1.0) * diff).mean(-1)


def item_mean(x: np.ndarray, n_items: int) -> np.ndarray:
    """Mean over all points of each item, ignoring NaN: x [N*H*D, ...] -> [N, ...]."""
    x = x.reshape(n_items, -1, *x.shape[1:])
    with np.errstate(invalid="ignore"):
        return np.nanmean(x, axis=1)


def build_stats(task: str, extra: dict[str, list[np.ndarray]] | None = None) -> dict[str, np.ndarray]:
    """Per window and series: scaled exact CRPS [W, N, K], scaled distances [W, N, K, K], scaled 9-level pinball
    [W, N, K]; per window: fev SQL of each model, of the quantile average and of the linear pool of the members."""
    truth = load_truth(task)
    fc = {m: load_forecasts(task, m) for m in MODELS}
    names = MODELS + list(extra or {})
    if extra:
        fc.update(extra)
    n_w = truth.num_windows
    n_items = truth.y_true[0].shape[0]
    k = len(names)
    crps = np.full((n_w, n_items, k), np.nan)
    dist = np.full((n_w, n_items, k, k), np.nan)
    pin = np.full((n_w, n_items, k), np.nan)
    sqlw = np.full((n_w, len(MODELS) + 2), np.nan)
    for w in range(n_w):
        y = truth.y_true[w]  # [N, H, D]
        scale = np.broadcast_to(robust_scale(truth, w)[:, None, :], y.shape).reshape(-1)
        qs = [fc[m][w].reshape(-1, len(GRID)) for m in names]
        c, d = point_stats(y.reshape(-1), qs)
        crps[w] = item_mean(c / scale[:, None], n_items)
        dist[w] = item_mean(d / scale[:, None, None], n_items)
        pin[w] = item_mean(np.stack([pinball9(y.reshape(-1), q) for q in qs], axis=1) / scale[:, None], n_items)
        if not extra:
            mem = [fc[m][w] for m in MEMBERS]
            for i, m in enumerate(MODELS):
                sqlw[w, i] = sql(truth, w, fc[m][w])
            sqlw[w, len(MODELS)] = sql(truth, w, vincentization(mem))
            sqlw[w, len(MODELS) + 1] = sql(truth, w, linear_pool(mem))
    return {"crps": crps, "dist": dist, "pin": pin, "sqlw": sqlw, "burn_in": np.array(default_burn_in(n_w)),
            "names": np.array(names)}


def load_stats(task: str) -> dict[str, np.ndarray]:
    path = STATS / f"{task}.npz"
    if not path.exists():
        STATS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **build_stats(task))
    return dict(np.load(path))


def qp_simplex(g: np.ndarray, dmat: np.ndarray) -> np.ndarray:
    """argmin over the simplex of g'w - 1/2 w'Dw (convex when D is a matrix of squared L2 distances), by active sets.

    Every face is tried; each stationary point inside a face is a candidate and the best feasible one wins. With at
    most six candidates this is 63 tiny solves.
    """
    k = len(g)
    best_j, best_w = np.inf, None
    for size in range(1, k + 1):
        for s in combinations(range(k), size):
            s = list(s)
            if size == 1:
                w_s = np.array([1.0])
            else:
                a = np.zeros((size + 1, size + 1))
                a[:size, :size] = dmat[np.ix_(s, s)]
                a[:size, size] = 1.0
                a[size, :size] = 1.0
                rhs = np.concatenate([g[s], [1.0]])
                sol = np.linalg.lstsq(a, rhs, rcond=None)[0]
                w_s = sol[:size]
                if np.any(w_s < -1e-10) or not np.all(np.isfinite(w_s)):
                    continue
                w_s = np.clip(w_s, 0.0, None)
                w_s /= w_s.sum()
            w = np.zeros(k)
            w[s] = w_s
            j = float(g @ w - 0.5 * w @ dmat @ w)
            if j < best_j - 1e-15:
                best_j, best_w = j, w
    return best_w


def mixture_crps(crps: np.ndarray, dmat: np.ndarray, w: np.ndarray) -> float:
    """Exact CRPS of the linear pool with weights w: w'crps - 1/2 w'Dw."""
    return float(w @ crps - 0.5 * w @ dmat @ w)


def mixture_to_ref_distance(dmat: np.ndarray, w: np.ndarray, ref: int) -> float:
    """Cramér distance between the pool sum w_i F_i and F_ref, from the pairwise distances (polarisation)."""
    cross = 0.5 * (dmat[:, [ref]] + dmat[[ref], :] - dmat)  # int (F_i - F_r)(F_j - F_r)
    return float(w @ cross @ w)


def shrunk_gaps(gap_hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical-Bayes gaps from past per-window gaps [V, N, M] (V past windows, N series, M members).

    Returns posterior means and SDs [N, M]. With at least 3 series, each member's gaps are shrunk toward the
    cross-series mean (normal-normal, method of moments); otherwise the raw means and standard errors are used.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.nanmean(gap_hist, axis=0)
        k = np.sum(np.isfinite(gap_hist), axis=0)
        var = np.nanvar(gap_hist, axis=0, ddof=1) if gap_hist.shape[0] > 1 else np.full_like(g, np.nan)
        se2 = np.where(k > 1, var / np.maximum(k, 1), np.nan)
    se2 = np.where(np.isfinite(se2), se2, np.nanmax(se2) if np.any(np.isfinite(se2)) else 0.0)
    n = g.shape[0]
    if n < 3:
        return g, np.sqrt(se2)
    post, sd = np.empty_like(g), np.empty_like(g)
    for m in range(g.shape[1]):
        gm, sm = g[:, m], se2[:, m]
        ok = np.isfinite(gm)
        mu = np.mean(gm[ok]) if ok.any() else 0.0
        tau2 = max(0.0, np.var(gm[ok], ddof=1) - np.mean(sm[ok])) if ok.sum() > 1 else 0.0
        shrink = np.where(tau2 + sm > 0, tau2 / (tau2 + sm), 0.0)
        post[:, m] = np.where(ok, mu + shrink * (gm - mu), mu)
        sd[:, m] = np.sqrt(np.where(tau2 + sm > 0, tau2 * sm / (tau2 + sm), 0.0))
    return post, sd


def cgdp_weights(st: dict[str, np.ndarray], variant: str = "cgdp", ref: int = REF) -> np.ndarray:
    """CGDP weights [W, N, K] for every evaluated window (NaN rows before the burn-in).

    variant: "cgdp" (shrunk gaps, today's D), "cons" (gaps + 1 posterior SD), "pastD" (D averaged over past windows
    of the series), "noD" (D = 0: select the lowest shrunk gap).
    """
    crps, dist = st["crps"], st["dist"]
    n_w, n_items, k = crps.shape
    burn = int(st["burn_in"])
    members = [i for i in range(k) if i != ref]
    weights = np.full((n_w, n_items, k), np.nan)
    for w in range(burn, n_w):
        gap_hist = crps[:w][:, :, members] - crps[:w][:, :, [ref]]
        post, sd = shrunk_gaps(gap_hist)
        if variant == "cons":
            post = post + sd
        for n in range(n_items):
            g = np.zeros(k)
            g[members] = post[n]
            if variant == "pastD":
                with np.errstate(invalid="ignore"):
                    dmat = np.nanmean(dist[:w, n], axis=0)
            elif variant == "noD":
                dmat = np.zeros((k, k))
            else:
                dmat = dist[w, n]
            if not (np.all(np.isfinite(g)) and np.all(np.isfinite(dmat)) and np.all(np.isfinite(crps[w, n]))):
                e = np.zeros(k)
                e[ref] = 1.0
                weights[w, n] = e
                continue
            weights[w, n] = qp_simplex(g, dmat)
    return weights


def readback_sql(task: str, weights: np.ndarray, extra: dict[str, list[np.ndarray]] | None = None) -> np.ndarray:
    """fev SQL per window [W] of the per-series linear pools with the given weights, read back to the 21 levels."""
    truth = load_truth(task)
    names = MODELS + list(extra or {})
    fc = {m: load_forecasts(task, m) for m in MODELS}
    if extra:
        fc.update(extra)
    out = np.full(truth.num_windows, np.nan)
    for w in range(truth.num_windows):
        if not np.all(np.isfinite(weights[w])):
            continue
        q = np.empty_like(fc[names[0]][w])
        for n in range(q.shape[0]):
            wn = weights[w, n]
            top = int(np.argmax(wn))
            if wn[top] > 1 - 1e-9:
                q[n] = fc[names[top]][w][n]
            else:
                use = [i for i in range(len(names)) if wn[i] > 1e-12]
                q[n] = linear_pool([fc[names[i]][w][n:n + 1] for i in use], wn[use])[0]
        out[w] = sql(truth, w, q)
    return out


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x))))
