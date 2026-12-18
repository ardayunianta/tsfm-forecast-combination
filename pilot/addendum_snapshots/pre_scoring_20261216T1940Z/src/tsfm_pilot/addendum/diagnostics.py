"""A5 of ADDENDUM_PLAN.md: conditional coverage diagnostics for one set of intervals on one task.

Every coverage figure is built from per-window counts so that the block bootstrap (resampling whole evaluated
windows, seed 0, 2,000 replicates) can recompute it. Long-horizon coverage follows the frozen definition: the mean
over the last third of horizon steps of the per-step coverage pooled over windows, items and targets.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import xlogy

from .. import QUANTILE_GRID
from . import BOOT_REPS, SEED
from .lacp import N_BLOCKS

GRID = np.asarray(QUANTILE_GRID)


def _counts(td, lo: list[np.ndarray], hi: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Per evaluated window: hits and totals per horizon step, hour block, horizon third and covariate tercile,
    plus lower and upper misses. Arrays are [W_eval, K]."""
    ev = td.eval_windows
    horizon = td.truth.horizon
    third = np.minimum(2, (np.arange(horizon) * 3) // horizon)
    cuts = None
    if td.covariate is not None:
        vals = np.concatenate([td.covariate[w].ravel() for w in ev])
        vals = vals[np.isfinite(vals)]
        if vals.size and np.unique(vals).size > 2:
            cuts = np.quantile(vals, [1 / 3, 2 / 3])
    out = {k: [] for k in ("hit_h", "n_h", "hit_b", "n_b", "hit_t", "n_t", "hit_c", "n_c", "lo_miss", "hi_miss", "n")}
    for i, w in enumerate(ev):
        y = td.truth.y_true[w]
        fin = np.isfinite(y)
        inside = (y >= lo[i]) & (y <= hi[i]) & fin
        n_pts = fin.sum()
        out["hit_h"].append(inside.sum(axis=(0, 2)))
        out["n_h"].append(fin.sum(axis=(0, 2)))
        out["lo_miss"].append(((y < lo[i]) & fin).sum())
        out["hi_miss"].append(((y > hi[i]) & fin).sum())
        out["n"].append(n_pts)
        th = np.broadcast_to(third[None, :, None], y.shape)
        out["hit_t"].append(np.bincount(th[fin], weights=inside[fin], minlength=3))
        out["n_t"].append(np.bincount(th[fin], minlength=3))
        if td.blocks is not None:
            b = np.broadcast_to(td.blocks[w][:, :, None], y.shape)
            out["hit_b"].append(np.bincount(b[fin], weights=inside[fin], minlength=N_BLOCKS))
            out["n_b"].append(np.bincount(b[fin], minlength=N_BLOCKS))
        if cuts is not None:
            cv = np.broadcast_to(td.covariate[w][:, :, None], y.shape)
            ok = fin & np.isfinite(cv)
            k = np.digitize(cv[ok], cuts)
            out["hit_c"].append(np.bincount(k, weights=inside[ok], minlength=3))
            out["n_c"].append(np.bincount(k, minlength=3))
    return {k: np.asarray(v, dtype=float) for k, v in out.items() if len(v)}


def _figures(cnt: dict[str, np.ndarray], idx: np.ndarray, c: float) -> dict[str, float]:
    """Coverage figures from the counts of the evaluated windows at positions idx (repeats allowed)."""
    def ratio(h, n):
        hs, ns = cnt[h][idx].sum(0), cnt[n][idx].sum(0)
        return np.where(ns > 0, hs / np.maximum(ns, 1), np.nan)

    per_h = ratio("hit_h", "n_h")
    horizon = per_h.size
    steps = np.arange(1, horizon + 1)
    n = cnt["n"][idx].sum()
    out = {
        "cov_all": float(cnt["hit_h"][idx].sum() / max(n, 1)),
        "cov_long": float(np.nanmean(per_h[steps > horizon * 2 / 3])),
        "miss_lo": float(cnt["lo_miss"][idx].sum() / max(n, 1)),
        "miss_hi": float(cnt["hi_miss"][idx].sum() / max(n, 1)),
    }
    for j, v in enumerate(ratio("hit_t", "n_t")):
        out[f"cov_third{j + 1}"] = float(v)
    if "hit_b" in cnt:
        blocks = ratio("hit_b", "n_b")
        for j, v in enumerate(blocks):
            out[f"cov_block{j}"] = float(v)
        out["block_err"] = float(np.nanmean(np.abs(blocks - c)))
    if "hit_c" in cnt:
        for j, v in enumerate(ratio("hit_c", "n_c")):
            out[f"cov_tercile{j + 1}"] = float(v)
    out["long_err"] = abs(out["cov_long"] - c)
    out["miss_lo_err"] = abs(out["miss_lo"] - (1 - c) / 2)
    out["miss_hi_err"] = abs(out["miss_hi"] - (1 - c) / 2)
    return out


def coverage_diagnostics(td, lo: list[np.ndarray], hi: list[np.ndarray], c: float,
                         bootstrap: bool = True) -> dict[str, float]:
    """Point values and 95% block-bootstrap intervals (suffixes _lo95, _hi95) of every coverage figure."""
    cnt = _counts(td, lo, hi)
    n_w = len(td.eval_windows)
    point = _figures(cnt, np.arange(n_w), c)
    if not bootstrap:
        return point
    rng = np.random.default_rng(SEED)
    boots = [_figures(cnt, rng.integers(0, n_w, n_w), c) for _ in range(BOOT_REPS)]
    out = dict(point)
    for k in point:
        v = np.array([b[k] for b in boots], dtype=float)
        out[f"{k}_lo95"], out[f"{k}_hi95"] = (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))) \
            if np.isfinite(v).any() else (np.nan, np.nan)
    return out


def christoffersen(td, lo: list[np.ndarray], hi: list[np.ndarray]) -> dict[str, float]:
    """Christoffersen (1998) independence test of the miss sequence along the horizon; transition counts pooled
    over series, targets and evaluated windows. Reported as a p-value, not tested."""
    n = np.zeros((2, 2))
    for i, w in enumerate(td.eval_windows):
        y = td.truth.y_true[w]
        miss = np.where(np.isfinite(y), ((y < lo[i]) | (y > hi[i])).astype(float), np.nan)
        rows = miss.transpose(0, 2, 1).reshape(-1, miss.shape[1])
        a, b = rows[:, :-1], rows[:, 1:]
        ok = np.isfinite(a) & np.isfinite(b)
        for s0 in (0, 1):
            for s1 in (0, 1):
                n[s0, s1] += np.sum(ok & (a == s0) & (b == s1))
    pi = (n[0, 1] + n[1, 1]) / max(n.sum(), 1)
    pi0 = n[0, 1] / max(n[0].sum(), 1)
    pi1 = n[1, 1] / max(n[1].sum(), 1)
    ll0 = xlogy(n[0, 0] + n[1, 0], 1 - pi) + xlogy(n[0, 1] + n[1, 1], pi)
    ll1 = xlogy(n[0, 0], 1 - pi0) + xlogy(n[0, 1], pi0) + xlogy(n[1, 0], 1 - pi1) + xlogy(n[1, 1], pi1)
    lr = max(0.0, 2 * (ll1 - ll0))
    return {"p_miss_after_hit": float(pi0), "p_miss_after_miss": float(pi1), "lr_ind": float(lr),
            "p_ind": float(stats.chi2.sf(lr, 1))}


def quantile_bin_histogram(td, name: str) -> dict[str, float]:
    """Share of outcomes in each of the 22 bins between the 21 grid quantiles, with the bins' nominal share."""
    counts = np.zeros(len(GRID) + 1)
    for w in td.eval_windows:
        y, q = td.truth.y_true[w], np.sort(td.forecasts[name][w], axis=-1)
        fin = np.isfinite(y)
        k = (q[fin] < y[fin][:, None]).sum(axis=1)
        counts += np.bincount(k, minlength=len(GRID) + 1)
    share = counts / max(counts.sum(), 1)
    nominal = np.diff(np.concatenate([[0.0], GRID, [1.0]]))
    out = {f"bin{j:02d}": float(v) for j, v in enumerate(share)}
    out["max_abs_dev"] = float(np.max(np.abs(share - nominal)))
    out["total_abs_dev"] = float(np.sum(np.abs(share - nominal)))
    return out
