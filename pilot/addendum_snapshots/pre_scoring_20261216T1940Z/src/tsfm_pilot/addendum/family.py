"""Family A of ADDENDUM_PLAN.md: eight exploratory tests with Holm-Bonferroni across the family.

Non-superiority tests (A1, A2-boa, A2-qra) predict x > (1 - DELTA) y: the combiner's SQL exceeds 98% of Chronos-3
Base's, i.e. its gain is below DELTA. They use an exact one-sided Wilcoxon signed-rank test on
log(x / y) - log(1 - DELTA) and report twice the one-sided p, so every p in the family is compared with 0.05.
The other tests predict x < y and use the frozen plan's exact two-sided Wilcoxon with a direction check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..confirm import _signed_rank_direction
from ..stats import geometric_mean_ratio, holm
from . import ALPHA, BOOT_REPS, COMPARATOR, DELTA, EPSILON, SEED

TESTS: tuple[dict, ...] = (
    dict(id="A1", kind="nonsup", x="ens_median", claim="the median ensemble's SQL gain over Chronos-3 Base is < 2%"),
    dict(id="A2-boa", kind="nonsup", x="boa_pool", claim="BOA (pool) gains < 2% SQL over Chronos-3 Base"),
    dict(id="A2-qra", kind="nonsup", x="qra_pool", claim="QRA-c (pool) gains < 2% SQL over Chronos-3 Base"),
    *(dict(id=f"A4-{tag}-{int(c * 100)}", kind="cov", forecast=f, level=c,
           claim=f"LA-CP brings {f}'s long-horizon {c:.0%} coverage closer to nominal than frozen ACI")
      for tag, f in (("C3B", COMPARATOR), ("ens", "ens_median")) for c in (0.9, 0.98)),
    dict(id="A5-C3B-80", kind="block", forecast=COMPARATOR, level=0.8,
         claim="LA-CP lowers Chronos-3 Base's mean hour-block 80% coverage error compared with frozen ACI"),
)


def _exact_wilcoxon(d: np.ndarray, alternative: str) -> float:
    d = d[np.isfinite(d)]
    if d.size < 2 or np.allclose(d, 0):
        return np.nan
    return float(stats.wilcoxon(d, alternative=alternative, method="exact" if d.size <= 25 else "auto").pvalue)


def gmean_ratio_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    r = np.log(x / y)
    rng = np.random.default_rng(SEED)
    boots = [np.exp(np.mean(r[rng.integers(0, r.size, r.size)])) for _ in range(BOOT_REPS)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def run_family_a(sql_task: pd.DataFrame, cov: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """One row per test on the given tasks. `sql_task`: task, forecast, SQL. `cov`: task, forecast, method,
    level, long_err, block_err."""
    sql = sql_task[sql_task.task.isin(tasks)].pivot_table(index="task", columns="forecast", values="SQL")
    rows = []
    for t in TESTS:
        row = {"id": t["id"], "claim": t["claim"], "kind": t["kind"]}
        if t["kind"] == "nonsup":
            if t["x"] not in sql or COMPARATOR not in sql:
                d = pd.DataFrame(columns=["x", "y"])
            else:
                d = sql[[t["x"], COMPARATOR]].dropna()
                d.columns = ["x", "y"]
            x, y = d.x.to_numpy(float), d.y.to_numpy(float)
            shifted = np.log(x / y) - np.log(1 - DELTA)
            p_one = _exact_wilcoxon(shifted, "greater")
            row.update(n_tasks=len(d), agree=int(np.sum(x > (1 - DELTA) * y)),
                       effect=geometric_mean_ratio(x, y), effect_kind="gmean x/y",
                       direction="as predicted" if _signed_rank_direction(np.zeros_like(shifted), shifted) > 0
                       else "against",
                       p=min(1.0, 2 * p_one) if np.isfinite(p_one) else np.nan)
            if len(d) >= 2:
                row["ci_lo95"], row["ci_hi95"] = gmean_ratio_ci(x, y)
                r = np.log(x / y)
                row["tost_p"] = max(_exact_wilcoxon(r - np.log(1 - DELTA), "greater"),
                                    _exact_wilcoxon(r - np.log(1 + DELTA), "less"))
        else:
            col = "long_err" if t["kind"] == "cov" else "block_err"
            c = cov[cov.task.isin(tasks) & (cov.forecast == t["forecast"]) & np.isclose(cov.level, t["level"])]
            d = c.pivot_table(index="task", columns="method", values=col)
            d = d[["lacp", "aci"]].dropna() if {"lacp", "aci"} <= set(d.columns) else pd.DataFrame(columns=["lacp", "aci"])
            x, y = d["lacp"].to_numpy(float), d["aci"].to_numpy(float)
            p = np.nan
            if len(d) >= 2 and not np.allclose(x, y):
                p = float(stats.wilcoxon(x, y, alternative="two-sided",
                                         method="exact" if len(d) <= 25 else "auto").pvalue)
            eps = EPSILON[t["level"]]
            row.update(n_tasks=len(d), agree=int(np.sum(x < y)), effect=float(np.mean(x - y)) if len(d) else np.nan,
                       effect_kind="mean x-y", direction="as predicted" if _signed_rank_direction(x, y) > 0
                       else "against", p=p, within_eps_x=int(np.sum(x <= eps)), within_eps_y=int(np.sum(y <= eps)))
        row["mean_x"] = float(np.mean(x)) if len(x) else np.nan
        row["mean_y"] = float(np.mean(y)) if len(y) else np.nan
        row["tasks"] = ",".join(d.index)
        row["missing"] = ",".join(sorted(set(tasks) - set(d.index)))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["holds"] = (out.p_holm < ALPHA) & (out.direction == "as predicted")
    return out
