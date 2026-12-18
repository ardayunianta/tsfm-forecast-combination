"""A1-A3 of ADDENDUM_PLAN.md: per-task equivalence inputs, the exact loss decomposition, the ex-ante bound, the gate.

Window-level SQL is fev's (9 levels). Per-task values are means over evaluated windows, as in the frozen plan.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .. import QUANTILE_GRID, level_index
from . import COMPARATOR, GATE_TAU, POOL
from .scores import bracketing_term, crps_terms, scaled_pinball, TASK_IDX

_MEDIAN = level_index(QUANTILE_GRID, 0.5)


def diebold_mariano(d: np.ndarray) -> dict[str, float]:
    """DM test on window-level loss differences (one-step-ahead in window units), with the Harvey-Leybourne-Newbold
    small-sample correction and a t(n-1) reference. Two-sided p."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 3 or np.allclose(d, d[0]):
        return {"dm": np.nan, "dm_p": np.nan, "dm_n": n}
    gamma0 = np.mean((d - d.mean()) ** 2)
    dm = d.mean() / np.sqrt(gamma0 / n)
    dm_hln = dm * np.sqrt((n - 1) / n)  # h = 1
    return {"dm": float(dm_hln), "dm_p": float(2 * stats.t.sf(abs(dm_hln), n - 1)), "dm_n": n}


def task_sql_rows(td, sqlw: dict[str, np.ndarray]) -> list[dict]:
    """Per-task mean SQL over evaluated windows for every forecast, plus a DM test against Chronos-3 Base."""
    ev = td.eval_windows
    rows = []
    for name, v in sqlw.items():
        row = {"task": td.task, "forecast": name, "SQL": float(np.mean(v[ev]))}
        if COMPARATOR in sqlw and name != COMPARATOR:
            row.update(diebold_mariano(v[ev] - sqlw[COMPARATOR][ev]))
        rows.append(row)
    return rows


def decomposition(td, sqlw: dict[str, np.ndarray]) -> dict:
    """G, D and C on fev's SQL scale over evaluated windows, with two checks on the identity.

    SQL(ens_mean) - SQL(C3B) = G - D with G = mean_i SQL(member i) - SQL(C3B) and D the scaled bracketing term.
    The checks recompute D directly from the bracketing formula on the robust-scale pinball loss and report (a) the
    largest gap to the difference of losses and (b) the most negative element of A (both should be ~0).
    """
    ev = td.eval_windows
    member_sql = np.mean([sqlw[m][ev].mean() for m in POOL])
    out = {"task": td.task, "mean_member_SQL": float(member_sql),
           "SQL_ens_mean": float(sqlw["ens_mean"][ev].mean()),
           "SQL_ens_median": float(sqlw["ens_median"][ev].mean())}
    out["D"] = out["mean_member_SQL"] - out["SQL_ens_mean"]
    out["C_median"] = out["mean_member_SQL"] - out["SQL_ens_median"]
    if COMPARATOR in sqlw:
        c3b = float(sqlw[COMPARATOR][ev].mean())
        out.update({"SQL_C3B": c3b, "G": out["mean_member_SQL"] - c3b, "D_rel": out["D"] / c3b,
                    "ratio_mean_C3B": out["SQL_ens_mean"] / c3b, "ratio_median_C3B": out["SQL_ens_median"] / c3b})
    gaps, min_a = [], np.inf
    for w in ev:
        mem = [td.forecasts[m][w][..., TASK_IDX] for m in POOL]
        a = bracketing_term(td.truth.y_true[w], mem) / td.scales[w][:, None, :, None]
        direct = np.nanmean(a)
        diff = (np.nanmean([np.nanmean(scaled_pinball(td, w, td.forecasts[m][w])) for m in POOL])
                - np.nanmean(scaled_pinball(td, w, td.forecasts["ens_mean"][w])))
        gaps.append(abs(direct - diff))
        if np.isfinite(a).any():
            min_a = min(min_a, float(np.nanmin(a)))
    out["check_identity_gap"] = float(max(gaps))
    out["check_min_A"] = min_a
    return out


def crps_decomposition(td) -> dict:
    """Linear-pool CRPS identity on piecewise-linear CDFs, pooled over evaluated windows (descriptive)."""
    acc, n = {}, 0
    for w in td.eval_windows:
        t = crps_terms(td.truth.y_true[w], [td.forecasts[m][w] for m in POOL], td.forecasts[COMPARATOR][w],
                       td.scales[w][:, None, :])
        k = t.pop("n_points")
        for key, v in t.items():
            acc[key] = acc.get(key, 0.0) + v * k
        n += k
    out = {f"crps_{k}": v / max(n, 1) for k, v in acc.items()}
    out["task"] = td.task
    out["crps_G"] = out["crps_member"] - out["crps_reference"]
    return out


def _scaled_median_errors(td, name: str, w: int) -> np.ndarray:
    return ((td.truth.y_true[w] - td.forecasts[name][w][..., _MEDIAN]) / td.scales[w][:, None, :]).ravel()


def exante_bound(td) -> dict:
    """Predicted ratio of the equal-weight average to Chronos-3 Base from earlier windows' error second moments.

    At each evaluated window w, the uncentred second-moment matrix S of the pool members' scaled median errors over
    windows < w gives E[(mean error)^2] = 1'S1/9 exactly; under zero-mean Gaussian errors pinball loss is
    proportional to the RMS, so the predicted ratio is sqrt(1'S1/9) / RMS(Chronos-3 Base). Also reports the mean
    pairwise correlation and the equicorrelated closed form 1 - sqrt((1 + (M-1) rho) / M), for reference.
    """
    m = len(POOL)
    preds, rhos = [], []
    for w in td.eval_windows:
        errs = np.stack([np.concatenate([_scaled_median_errors(td, n, v) for v in range(w)])
                         for n in POOL + [COMPARATOR]])
        ok = np.all(np.isfinite(errs), axis=0)
        e = errs[:, ok]
        s = e[:m] @ e[:m].T / e.shape[1]
        rms_ref = np.sqrt(np.mean(e[m] ** 2))
        preds.append(np.sqrt(s.sum() / m ** 2) / rms_ref)
        c = np.corrcoef(e[:m])
        rhos.append(np.mean(c[np.triu_indices(m, 1)]))
    rho = float(np.mean(rhos))
    return {"task": td.task, "predicted_ratio": float(np.mean(preds)), "mean_rho_past": rho,
            "equicorrelated_max_gain": float(1 - np.sqrt((1 + (m - 1) * rho) / m))}


def gate(td, sqlw: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """Combine-or-not gate: ens_mean when D_hat - G_hat > GATE_TAU on earlier windows, else Chronos-3 Base.

    Returns the per-task summary and the gate's window-level SQL [W] (NaN before the burn-in).
    """
    member = np.mean([sqlw[m] for m in POOL], axis=0)
    g_w = member - sqlw[COMPARATOR]
    d_w = member - sqlw["ens_mean"]
    gate_sql = np.full(td.num_windows, np.nan)
    choices = []
    for w in td.eval_windows:
        combine = (d_w[:w].mean() - g_w[:w].mean()) > GATE_TAU
        choices.append(combine)
        gate_sql[w] = sqlw["ens_mean"][w] if combine else sqlw[COMPARATOR][w]
    ev = td.eval_windows
    s_mean, s_ref = sqlw["ens_mean"][ev].mean(), sqlw[COMPARATOR][ev].mean()
    oracle = min(s_mean, s_ref)
    s_gate = float(np.mean(gate_sql[ev]))
    return ({"task": td.task, "SQL_gate": s_gate, "share_combined": float(np.mean(choices)),
             "oracle_choice": "ens_mean" if s_mean < s_ref else COMPARATOR, "regret": s_gate - oracle,
             "regret_rel": (s_gate - oracle) / oracle}, gate_sql)
