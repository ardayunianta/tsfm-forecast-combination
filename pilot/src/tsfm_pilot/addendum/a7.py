"""A7 baselines scored on the frozen inputs (ADDENDUM_PLAN.md, A7; descriptive, no tests).

Reads the forecasts that `addendum/baselines.py` wrote to cache_addendum/ from .venv-stats, checks that their
ground truth equals the frozen cache's, and reports for each task:
    - fev's SQL (9 levels) and MASE over all windows and over the evaluated windows (burn-in onwards) for AutoETS,
      MSTL, the pool members, the median ensemble, Chronos-3 Base and LightGBM-q;
    - LEAR on the price tasks: MASE of its point forecast, and SQL of split-conformal quantiles over the evaluated
      windows. The quantile at level q adds to LEAR's point forecast the conformal q-quantile of the earlier
      windows' residuals (y - forecast) divided by the item's robust seasonal scale, per horizon step, pooling
      neighbouring steps until 50 residuals are pooled (the frozen conformal code's neighbourhood rule). Lower
      levels use the mirrored rank, so both tails keep the finite-sample conformal guarantee;
    - agreement of our LEAR with the forecasts published with epftoolbox for the same days, and of the fev
      truth with epftoolbox's real prices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import QUANTILE_GRID, level_index
from ..cache import CACHE_DIR, has_forecasts, load_forecasts, load_meta, load_truth
from ..conformal import horizon_quantiles
from ..metrics import mase, sql
from . import COMPARATOR, MIN_SCORES, POOL, ROOT
from .baselines import BASELINE_CACHE, LEAR_MODELS, LEAR_WINDOWS, STAT_MODELS

REFERENCE = POOL + [COMPARATOR, "ens_median", "lightgbm-q"]
PUBLISHED = ROOT / "configs" / "epftoolbox_forecasts"
MARKET = {"epf_be": "BE", "epf_de": "DE", "epf_fr": "FR", "epf_np": "NP", "epf_pjm": "PJM"}
PUBLISHED_COLUMN = {"lear": "LEAR Ensemble"} | {f"lear-{cw}": f"LEAR {cw}" for cw in LEAR_WINDOWS}
_MEDIAN = level_index(QUANTILE_GRID, 0.5)


def _same_truth(a, b) -> bool:
    if a.num_windows != b.num_windows:
        return False
    return all(x.shape == y.shape and np.array_equal(x, y, equal_nan=True) for x, y in zip(a.y_true, b.y_true))


def load_baselines(td) -> tuple[dict[str, list[np.ndarray]], list[str]]:
    """Baseline forecasts available for the task, after checking that their truth is the frozen cache's."""
    notes, found = [], {}
    for m in STAT_MODELS + LEAR_MODELS:
        if has_forecasts(td.task, m, root=BASELINE_CACHE):
            found[m] = load_forecasts(td.task, m, root=BASELINE_CACHE)
    if found and not _same_truth(td.truth, load_truth(td.task, root=BASELINE_CACHE)):
        return {}, [f"{td.task}: baseline truth differs from the frozen cache; A7 baselines dropped"]
    if not any(m in found for m in STAT_MODELS):
        notes.append(f"{td.task}: no AutoETS/MSTL forecasts in cache_addendum (run scripts/addendum_baselines.py)")
    return found, notes


def _rows(x: np.ndarray) -> np.ndarray:
    """[N, H, D] -> [N * D, H]."""
    return x.transpose(0, 2, 1).reshape(-1, x.shape[1])


def split_conformal(td, point: list[np.ndarray]) -> list[np.ndarray]:
    """Grid quantiles [N, H, D, Q] for each evaluated window from earlier windows' scaled residuals."""
    horizon = point[0].shape[1]
    out, residuals = [], []
    for w in range(td.num_windows):
        y, p, s = td.truth.y_true[w], point[w][..., _MEDIAN], td.scales[w][:, None, :]
        if w >= td.burn_in:
            cal = np.concatenate(residuals, axis=0)  # [R, H]
            q = np.empty(p.shape + (len(QUANTILE_GRID),))
            for j, lv in enumerate(QUANTILE_GRID):
                if lv >= 0.5:
                    off = horizon_quantiles(cal, np.full(horizon, lv), MIN_SCORES)
                else:
                    off = -horizon_quantiles(-cal, np.full(horizon, 1.0 - lv), MIN_SCORES)
                q[..., j] = p + off[None, :, None] * s
            out.append(np.sort(q, axis=-1))
        residuals.append(_rows((y - p) / s))
    return out


def _stat_meta(task: str, model: str) -> dict:
    """Fallbacks, imputed values and the share of series where AutoETS selected no seasonal component."""
    meta = load_meta(task, model, root=BASELINE_CACHE)
    sel = meta.get("selected", {})
    n = meta.get("series_windows", 0) or 1
    non_seasonal = sum(v for k, v in sel.items() if k.startswith("ETS(") and k.rstrip(")").endswith(",N"))
    return {"periods": str(meta.get("periods")), "fallbacks": meta.get("fallbacks"),
            "imputed": meta.get("imputed_values"), "series_windows": meta.get("series_windows"),
            "selected": ";".join(f"{k}:{v}" for k, v in sorted(sel.items())),
            # MSTL's trend model never has a seasonal component, so the share only means something for AutoETS
            "nonseasonal_share": non_seasonal / n if sel and model == "autoets" else np.nan}


def a7_rows(td, base: dict[str, list[np.ndarray]]) -> list[dict]:
    """One row per (task, forecast): SQL and MASE over all windows and over the evaluated windows."""
    fc = {n: td.forecasts[n] for n in REFERENCE if n in td.forecasts}
    if "lightgbm-q" not in fc and has_forecasts(td.task, "lightgbm-q", root=CACHE_DIR):
        fc["lightgbm-q"] = load_forecasts(td.task, "lightgbm-q")
    fc.update({m: base[m] for m in STAT_MODELS if m in base})
    ev = td.eval_windows
    rows = []
    for name, qs in fc.items():
        s = np.array([sql(td.truth, w, q) for w, q in enumerate(qs)])
        m = np.array([mase(td.truth, w, q) for w, q in enumerate(qs)])
        row = {"task": td.task, "forecast": name, "SQL_all": float(s.mean()), "MASE_all": float(m.mean()),
               "SQL_eval": float(s[ev].mean()), "MASE_eval": float(m[ev].mean()), "quantiles": "model"}
        if name in STAT_MODELS:
            row.update(_stat_meta(td.task, name))
        rows.append(row)
    for name in [n for n in LEAR_MODELS if n in base]:
        m = np.array([mase(td.truth, w, q) for w, q in enumerate(base[name])])
        row = {"task": td.task, "forecast": name, "SQL_all": np.nan, "MASE_all": float(m.mean()),
               "SQL_eval": np.nan, "MASE_eval": float(m[ev].mean()), "quantiles": "none (point)"}
        if name == "lear":
            cq = split_conformal(td, base[name])
            row["SQL_eval"] = float(np.mean([sql(td.truth, w, q) for w, q in zip(ev, cq)]))
            row["quantiles"] = "split conformal on earlier windows"
        rows.append(row)
    return rows


def lear_check(td, base: dict[str, list[np.ndarray]]) -> list[dict]:
    """Our LEAR against the forecasts published with epftoolbox, and fev's truth against its real prices."""
    market = MARKET.get(td.task)
    if market is None or "lear" not in base or td.timestamps is None:
        return []
    pub = pd.read_csv(PUBLISHED / f"Forecasts_{market}_DNN_LEAR_ensembles.csv", index_col=0, parse_dates=True)
    stamps = pd.DatetimeIndex(np.concatenate([t[0] for t in td.timestamps]))
    missing = stamps.difference(pub.index)
    if len(missing):
        return [{"task": td.task, "forecast": "all", "note": f"{len(missing)} timestamps not in the published file"}]
    truth = np.concatenate([td.truth.y_true[w][0, :, 0] for w in range(td.num_windows)])
    real = pub.loc[stamps, "Real price"].to_numpy(dtype=np.float64)
    rows = [{"task": td.task, "forecast": "truth vs real price", "max_abs_diff": float(np.nanmax(np.abs(truth - real))),
             "mean_abs_diff": float(np.nanmean(np.abs(truth - real))), "n_hours": int(truth.size)}]
    for name, col in PUBLISHED_COLUMN.items():
        if name not in base:
            continue
        ours = np.concatenate([base[name][w][0, :, 0, _MEDIAN] for w in range(td.num_windows)])
        theirs = pub.loc[stamps, col].to_numpy(dtype=np.float64)
        h = td.truth.horizon
        theirs_q = [np.repeat(theirs[w * h:(w + 1) * h].reshape(1, h, 1, 1), len(QUANTILE_GRID), axis=-1)
                    for w in range(td.num_windows)]
        rows.append({"task": td.task, "forecast": name, "max_abs_diff": float(np.max(np.abs(ours - theirs))),
                     "mean_abs_diff": float(np.mean(np.abs(ours - theirs))),
                     "MAE_ours": float(np.nanmean(np.abs(ours - truth))),
                     "MAE_published": float(np.nanmean(np.abs(theirs - truth))),
                     "MASE_ours": float(np.mean([mase(td.truth, w, q) for w, q in enumerate(base[name])])),
                     "MASE_published": float(np.mean([mase(td.truth, w, q) for w, q in enumerate(theirs_q)])),
                     "n_hours": int(truth.size)})
    return rows
