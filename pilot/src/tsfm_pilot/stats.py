"""Paired comparisons: bootstrap over windows within a task, Wilcoxon signed-rank across tasks."""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_bootstrap(a: np.ndarray, b: np.ndarray, reps: int = 5000, seed: int = 0) -> dict[str, float]:
    """Mean of a - b over paired windows, its 95% percentile-bootstrap interval, and P(mean diff >= 0).

    Lower is better for both, so a negative mean difference with an interval below zero favours `a`.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if d.size == 0:
        return {"mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_not_better": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, d.size, size=(reps, d.size))].mean(axis=1)
    return {
        "mean_diff": float(d.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_not_better": float(np.mean(boot >= 0)),
        "n": int(d.size),
    }


def wilcoxon_across_tasks(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test of per-task scores a vs b (lower is better), plus win count.

    With n tasks the smallest attainable two-sided p is 2 / 2**n: 0.031 for 6 tasks, so p < 0.05 needs all six
    tasks to agree. The exact distribution is used for small n.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    wins = int(np.sum(a < b))
    if a.size < 2 or np.allclose(a, b):
        return {"statistic": np.nan, "p_value": np.nan, "wins": wins, "n": int(a.size)}
    res = stats.wilcoxon(a, b, alternative="two-sided", method="exact" if a.size <= 25 else "auto")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "wins": wins, "n": int(a.size)}


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1); NaN entries stay NaN."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = ok.size
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def geometric_mean_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Geometric mean of a / b over tasks (below 1 favours a); the aggregation fev-bench uses for skill scores."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    return float(np.exp(np.mean(np.log(a[ok] / b[ok])))) if ok.any() else np.nan
