"""One task's inputs for the addendum: cached forecasts, static ensembles, scales, timestamps and one covariate.

Timestamps and covariates are not in the forecast cache, so they are read from the fev datasets that the pilot runs
already downloaded (Hugging Face offline mode; nothing is fetched).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..cache import has_forecasts, load_forecasts, load_truth, Truth
from ..combiners import linear_pool, median_ensemble, vincentization
from ..conformal import default_burn_in, robust_scale
from . import COMPARATOR, HOUR_BLOCK, POOL


@dataclass
class TaskData:
    task: str
    truth: Truth
    forecasts: dict[str, list[np.ndarray]]  # per window [N, H, D, Q] on the 21-level grid
    burn_in: int
    scales: list[np.ndarray]  # robust seasonal scale per window [N, D]
    timestamps: list[np.ndarray] | None  # per window [N, H] datetime64
    blocks: list[np.ndarray] | None  # per window [N, H] hour block 0..5 (sub-daily tasks only)
    covariate: list[np.ndarray] | None  # per window [N, H] values of the selected known-future covariate
    covariate_name: str | None
    sub_daily: bool
    missing: list[str]

    @property
    def num_windows(self) -> int:
        return self.truth.num_windows

    @property
    def eval_windows(self) -> list[int]:
        return list(range(self.burn_in, self.num_windows))

    def has(self, *names: str) -> bool:
        return all(n in self.forecasts for n in names)


def load_task_data(task: str, with_context: bool = True) -> TaskData:
    truth = load_truth(task)
    forecasts, missing = {}, []
    for m in POOL + [COMPARATOR]:
        if has_forecasts(task, m):
            forecasts[m] = load_forecasts(task, m)
        else:
            missing.append(m)
    if all(m in forecasts for m in POOL):
        forecasts.update(static_ensembles([forecasts[m] for m in POOL]))
    n = truth.num_windows
    ts, blocks, cov, cov_name, sub_daily = (None, None, None, None, False)
    if with_context:
        ts, cov, cov_name = _context(task, truth)
        step = np.diff(ts[0][0]).min() if ts[0].shape[1] > 1 else np.timedelta64(1, "D")
        sub_daily = bool(step < np.timedelta64(1, "D"))
        if sub_daily:
            blocks = [(t.astype("datetime64[h]").astype(np.int64) % 24) // HOUR_BLOCK for t in ts]
    return TaskData(task=task, truth=truth, forecasts=forecasts, burn_in=default_burn_in(n),
                    scales=[robust_scale(truth, w) for w in range(n)], timestamps=ts, blocks=blocks,
                    covariate=cov, covariate_name=cov_name, sub_daily=sub_daily, missing=missing)


def static_ensembles(members: list[list[np.ndarray]]) -> dict[str, list[np.ndarray]]:
    """The frozen code's median ensemble, quantile average and linear pool of the pool members, per window."""
    out = {"ens_median": [], "ens_mean": [], "ens_pool": []}
    for w in range(len(members[0])):
        mem = [m[w] for m in members]
        out["ens_median"].append(median_ensemble(mem))
        out["ens_mean"].append(vincentization(mem))
        out["ens_pool"].append(linear_pool(mem))
    return out


def _context(task: str, truth: Truth) -> tuple[list[np.ndarray], list[np.ndarray] | None, str | None]:
    """Timestamps [N, H] per window, aligned with the cached item order, and the selected covariate."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from ..tasks import load_tasks

    fev_task = load_tasks([task])[task]
    known = list(fev_task.known_dynamic_columns or [])
    targets = list(fev_task.target_columns)
    ts_col, id_col = fev_task.timestamp_column, fev_task.id_column
    timestamps, cov_values, chosen = [], [], None
    for w, window in enumerate(fev_task.iter_windows()):
        past, future = window.get_input_data()
        if w == 0 and known:
            chosen = _select_covariate(past, known, targets)
        rows = {str(r[id_col]): r for r in future}
        ids = truth.item_ids[w]
        h = truth.horizon
        timestamps.append(np.stack([np.asarray(rows[str(i)][ts_col], dtype="datetime64[ms]")[:h] for i in ids]))
        if chosen is not None:
            cov_values.append(np.stack([np.asarray(rows[str(i)][chosen], dtype=np.float64)[:h] for i in ids]))
    return timestamps, (cov_values if chosen is not None else None), chosen


def _select_covariate(past, known: list[str], targets: list[str]) -> str:
    """The known-future covariate with the largest mean |Spearman rho| with the targets on window 0's past data.

    Values are pooled over items. Ties go to the first listed covariate (ADDENDUM_PLAN.md, A5).
    """
    best, best_rho = known[0], -1.0
    for col in known:
        x = np.concatenate([np.asarray(r[col], dtype=np.float64) for r in past])
        rhos = []
        for t in targets:
            y = np.concatenate([np.asarray(r[t], dtype=np.float64) for r in past])
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 10 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                rhos.append(abs(stats.spearmanr(x[ok], y[ok]).statistic))
        rho = float(np.mean(rhos)) if rhos else -1.0
        if rho > best_rho:
            best, best_rho = col, rho
    return best
