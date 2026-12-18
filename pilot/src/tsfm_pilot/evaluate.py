"""Evaluate single models, ensembles and conformal wrappers of one task from cached forecasts.

All forecasts are compared on the same evaluated windows (burn_in..W-1); the earlier windows serve only as past
data for the learned combiners and as calibration data for the conformal wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from . import INTERVALS, QUANTILE_GRID, level_index
from .cache import has_forecasts, load_forecasts, load_truth
from .combiners import (
    best_on_past,
    greedy_selection,
    linear_pool,
    median_ensemble,
    scaled_quantile_loss,
    vincentization,
)
from .conformal import METHODS, calibrate, default_burn_in, robust_scale
from .metrics import covered, interval_score, sql, window_metrics

_MEDIAN = level_index(QUANTILE_GRID, 0.5)
COMBINERS = ("ens_median", "ens_mean", "ens_pool", "best_past", "ens_greedy")


@dataclass
class TaskResult:
    windows: pd.DataFrame  # one row per (forecast, window) with every scalar metric
    conformal: pd.DataFrame  # one row per (forecast, method, coverage, window)
    coverage_h: pd.DataFrame  # one row per (forecast, method, coverage, horizon step)
    correlations: pd.DataFrame  # one row per pair of single models
    weights: pd.DataFrame  # greedy-selection weights per window
    full_sql: pd.DataFrame  # SQL of single models over all windows (comparable with the fev-bench leaderboard)
    notes: list[str] = field(default_factory=list)


def combine(
    truth, members: dict[str, list[np.ndarray]], greedy_steps: int = 100
) -> tuple[dict[str, list[np.ndarray]], pd.DataFrame]:
    """Every combiner's forecast for every window, plus the greedy weights.

    Learned combiners at window w use windows < w only. Window 0 has no past, so there they fall back to the
    equal-weight mean (window 0 is never evaluated; it only feeds conformal calibration).
    """
    names = list(members)
    n_windows = truth.num_windows
    scales = [robust_scale(truth, w) for w in range(n_windows)]
    losses = {m: [scaled_quantile_loss(members[m][w], truth.y_true[w], scales[w]) for w in range(n_windows)]
              for m in names}
    out = {c: [] for c in COMBINERS}
    weight_rows = []
    for w in range(n_windows):
        mem = [members[m][w] for m in names]
        mean = vincentization(mem)
        out["ens_median"].append(median_ensemble(mem))
        out["ens_mean"].append(mean)
        out["ens_pool"].append(linear_pool(mem))
        if w == 0:
            out["best_past"].append(mean)
            out["ens_greedy"].append(mean)
            continue
        best = best_on_past({m: losses[m][:w] for m in names})
        out["best_past"].append(members[best][w])
        weights = greedy_selection(
            {m: members[m][:w] for m in names}, truth.y_true[:w], scales[:w], steps=greedy_steps
        )
        out["ens_greedy"].append(vincentization(mem, np.array([weights[m] for m in names])))
        weight_rows += [{"window": w, "member": m, "weight": weights[m], "best_past": m == best} for m in names]
    return out, pd.DataFrame(weight_rows)


def error_correlations(truth, forecasts: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    """Pearson and Spearman correlation of scaled median errors for each pair of single models."""
    errors = {}
    for name, qs in forecasts.items():
        parts = []
        for w, q in enumerate(qs):
            s = robust_scale(truth, w)[:, None, :]
            parts.append(((truth.y_true[w] - q[..., _MEDIAN]) / s).ravel())
        errors[name] = np.concatenate(parts)
    rows = []
    for a, b in combinations(errors, 2):
        ok = np.isfinite(errors[a]) & np.isfinite(errors[b])
        ea, eb = errors[a][ok], errors[b][ok]
        rows.append({
            "model_a": a,
            "model_b": b,
            "pearson": float(np.corrcoef(ea, eb)[0, 1]),
            "spearman": float(pd.Series(ea).corr(pd.Series(eb), method="spearman")),
            "n": int(ok.sum()),
        })
    return pd.DataFrame(rows)


def evaluate_task(
    task_name: str,
    members: list[str],
    comparators: list[str],
    extra_singles: list[str] | None = None,
    greedy_steps: int = 100,
    burn_in: int | None = None,
    conformal_on: list[str] | None = None,
) -> TaskResult:
    """Score the pool's members, their combinations and the comparators on one task.

    `members` form the ensemble; `comparators` (e.g. chronos-3-base) and `extra_singles` are scored alone.
    `conformal_on` lists the forecasts to wrap with every conformal method (default: comparators, members,
    ens_median and ens_greedy).
    """
    truth = load_truth(task_name)
    notes = []
    singles = {}
    for m in members + comparators + (extra_singles or []):
        if has_forecasts(task_name, m):
            singles[m] = load_forecasts(task_name, m)
        else:
            notes.append(f"{task_name}: no cached forecasts for {m}")
    missing_members = [m for m in members if m not in singles]
    if missing_members:
        raise FileNotFoundError(f"{task_name}: pool members not cached: {missing_members}")

    n_windows = truth.num_windows
    burn_in = default_burn_in(n_windows) if burn_in is None else burn_in
    eval_windows = range(burn_in, n_windows)

    combos, weights = combine(truth, {m: singles[m] for m in members}, greedy_steps)
    forecasts = {**singles, **combos}
    kinds = {m: "member" for m in members}
    kinds.update({m: "comparator" for m in comparators})
    kinds.update({m: "single" for m in (extra_singles or [])})
    kinds.update({c: "combiner" for c in combos})

    window_rows = []
    for name, qs in forecasts.items():
        for w in eval_windows:
            window_rows.append({"task": task_name, "forecast": name, "kind": kinds[name], "window": w,
                                **window_metrics(truth, w, qs[w])})

    full_rows = [{"task": task_name, "forecast": m, "SQL_all_windows": float(np.mean([sql(truth, w, q)
                  for w, q in enumerate(qs)]))} for m, qs in singles.items()]

    if conformal_on is None:
        conformal_on = [m for m in comparators + members if m in singles] + ["ens_median", "ens_greedy"]
    targets = conformal_on
    conf_rows, cov_h_rows = [], []
    for name in targets:
        qs = forecasts[name]
        for method in METHODS:
            iv = calibrate(truth, qs, method, burn_in=burn_in)
            for c in INTERVALS:
                hits_h = []
                for i, w in enumerate(iv.windows):
                    y = truth.y_true[w]
                    lo, hi = iv.lo[c][i], iv.hi[c][i]
                    s = robust_scale(truth, w)[:, None, :]
                    hit = covered(y, lo, hi)
                    hits_h.append(hit.transpose(1, 0, 2).reshape(hit.shape[1], -1))
                    conf_rows.append({
                        "task": task_name, "forecast": name, "method": method, "coverage": c, "window": w,
                        "cov": float(np.nanmean(hit)),
                        "msis": float(np.nanmean(interval_score(y, lo, hi, c) / s)),
                        "width": float(np.nanmean((hi - lo) / s)),
                    })
                per_h = np.nanmean(np.concatenate(hits_h, axis=1), axis=1)
                cov_h_rows += [{"task": task_name, "forecast": name, "method": method, "coverage": c,
                                "h": h + 1, "cov": float(v)} for h, v in enumerate(per_h)]

    weights.insert(0, "task", task_name)
    corr = error_correlations(truth, singles)
    corr.insert(0, "task", task_name)
    return TaskResult(
        windows=pd.DataFrame(window_rows),
        conformal=pd.DataFrame(conf_rows),
        coverage_h=pd.DataFrame(cov_h_rows),
        correlations=corr,
        weights=weights,
        full_sql=pd.DataFrame(full_rows),
        notes=notes,
    )
