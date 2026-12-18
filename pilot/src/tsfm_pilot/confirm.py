"""Pre-specified tests of H1-H4 for the 18-task run, frozen on 16 Dec 2026 before any held-out result was seen.

ANALYSIS_PLAN.md states the plan in words; this module is its executable form. Every test compares two per-task
values x and y, where the hypothesis predicts x < y. Each test reports how many tasks agree with the prediction,
an exact two-sided Wilcoxon signed-rank p-value across tasks, and a Holm-Bonferroni adjusted p-value within its
family. The primary family is the three tests the decision rule uses (H1, H3a for Chronos-3 Base at 80%, H3b at
80%); the other nine form the secondary family. A test "holds" when its adjusted p is below ALPHA and the signed
ranks favour x < y.

The confirmatory tasks are the 12 energy/weather covariate tasks outside the pilot (HELD_OUT). The same family on
all evaluated tasks is reported only as description, since six of those tasks shaped this plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .stats import geometric_mean_ratio, holm
from .tasks import ENERGY_COVARIATE_TASKS, PILOT_TASKS

ALPHA = 0.05
HELD_OUT: list[str] = [t for t in ENERGY_COVARIATE_TASKS if t not in PILOT_TASKS]
COMPARATOR = "chronos-3-base"
ENSEMBLE = "ens_median"
EXTRA = "lightgbm-q"
LEVELS = (0.8, 0.9, 0.98)
DECISION_LEVEL = 0.8  # the report named 80% and 95%; the 21-level grid has no 95% interval, so 80% decides


@dataclass(frozen=True)
class Test:
    id: str
    hypothesis: str
    claim: str  # what x < y means, in words
    x: str  # description of the side predicted lower
    y: str
    kind: str  # "sql", "corr", "cov_err" or "msis"
    level: float | None = None
    ratio_effect: bool = True  # report a geometric-mean ratio (positive scales) or a mean difference
    primary: bool = False  # primary tests decide the paper; Holm runs within the primary and secondary families


FAMILY: tuple[Test, ...] = (
    Test("H1", "H1", "the pool's median ensemble has lower SQL than Chronos-3 Base",
         ENSEMBLE, COMPARATOR, "sql", primary=True),
    Test("H2", "H2", "Chronos-3 Small errors correlate less with Timestral-209M than with Chronos-2",
         "r(chronos-3-small, timestral-209m)", "r(chronos-3-small, chronos-2)", "corr", ratio_effect=False),
    *(Test(f"H3a-C3B-{int(c * 100)}", "H3a", f"ACI brings Chronos-3 Base's long-horizon {c:.0%} coverage closer "
           "to nominal than its raw intervals", f"{COMPARATOR} aci", f"{COMPARATOR} raw", "cov_err", c,
           ratio_effect=False, primary=c == DECISION_LEVEL) for c in LEVELS),
    *(Test(f"H3a-ens-{int(c * 100)}", "H3a", f"ACI brings the median ensemble's long-horizon {c:.0%} coverage "
           "closer to nominal than its raw intervals", f"{ENSEMBLE} aci", f"{ENSEMBLE} raw", "cov_err", c,
           ratio_effect=False) for c in LEVELS),
    *(Test(f"H3b-{int(c * 100)}", "H3b", f"after ACI, the median ensemble's {c:.0%} intervals score better "
           "(lower scaled interval score) than Chronos-3 Base's", f"{ENSEMBLE} aci", f"{COMPARATOR} aci", "msis", c,
           primary=c == DECISION_LEVEL) for c in LEVELS),
    Test("H4", "H4", "adding LightGBM to the pool lowers the median ensemble's SQL (all tasks, not only prices)",
         f"{ENSEMBLE}+{EXTRA}", ENSEMBLE, "sql"),
)


def long_horizon_coverage(cov_h: pd.DataFrame) -> pd.DataFrame:
    """Coverage over the last third of horizon steps, per task, forecast, method and nominal level."""
    last = cov_h[cov_h.h > cov_h.groupby("task").h.transform("max") * 2 / 3]
    return last.groupby(["task", "forecast", "method", "coverage"], as_index=False)["cov"].mean()


def _per_task(test: Test, win: pd.DataFrame, corr: pd.DataFrame, cov_long: pd.DataFrame,
              conf: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Columns task, x, y for the tasks that have both values."""
    if test.kind == "sql":
        s = win[win.task.isin(tasks)].groupby(["task", "forecast"]).SQL.mean().unstack()
        cols = [test.x, test.y]
    elif test.kind == "corr":
        c = corr[corr.task.isin(tasks)].copy()
        pair = c.apply(lambda r: frozenset((r.model_a, r.model_b)), axis=1)
        s = pd.DataFrame({
            test.x: c[pair == frozenset(("chronos-3-small", "timestral-209m"))].set_index("task").pearson,
            test.y: c[pair == frozenset(("chronos-3-small", "chronos-2"))].set_index("task").pearson,
        })
        cols = [test.x, test.y]
    elif test.kind == "cov_err":
        forecast = test.x.split(" ")[0]
        c = cov_long[cov_long.task.isin(tasks) & (cov_long.forecast == forecast)
                     & np.isclose(cov_long.coverage, test.level)]
        s = c.assign(err=(c["cov"] - test.level).abs()).pivot_table(index="task", columns="method", values="err")
        s = s.rename(columns={"aci": test.x, "raw": test.y})
        cols = [test.x, test.y]
    elif test.kind == "msis":
        c = conf[conf.task.isin(tasks) & (conf.method == "aci") & np.isclose(conf.coverage, test.level)]
        s = c.groupby(["task", "forecast"]).msis.mean().unstack()
        s = s.rename(columns={ENSEMBLE: test.x, COMPARATOR: test.y})
        cols = [test.x, test.y]
    else:
        raise ValueError(test.kind)
    if any(col not in s.columns for col in cols):
        return pd.DataFrame(columns=["task", "x", "y"])
    out = s[cols].dropna().reset_index()
    out.columns = ["task", "x", "y"]
    return out


def _signed_rank_direction(x: np.ndarray, y: np.ndarray) -> float:
    """Sum of signed ranks of y - x: positive when the ranks favour x < y."""
    d = y - x
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float(np.sum(r * np.sign(d)))


def run_family(win: pd.DataFrame, corr: pd.DataFrame, cov_long: pd.DataFrame, conf: pd.DataFrame,
               tasks: list[str], family: tuple[Test, ...] = FAMILY) -> pd.DataFrame:
    """One row per test: tasks used, agreement, effect, raw and Holm-adjusted p, and whether it holds."""
    rows = []
    for t in family:
        d = _per_task(t, win, corr, cov_long, conf, tasks)
        x, y = d.x.to_numpy(float), d.y.to_numpy(float)
        n = len(d)
        p = np.nan
        if n >= 2 and not np.allclose(x, y):
            p = float(stats.wilcoxon(x, y, alternative="two-sided",
                                     method="exact" if n <= 25 else "auto").pvalue)
        effect = geometric_mean_ratio(x, y) if (t.ratio_effect and n) else (float(np.mean(x - y)) if n else np.nan)
        rows.append({
            "id": t.id, "family": "primary" if t.primary else "secondary", "hypothesis": t.hypothesis,
            "level": t.level, "claim": t.claim, "x": t.x, "y": t.y,
            "n_tasks": n, "agree": int(np.sum(x < y)), "mean_x": float(np.mean(x)) if n else np.nan,
            "mean_y": float(np.mean(y)) if n else np.nan,
            "effect": effect, "effect_kind": "gmean x/y" if t.ratio_effect else "mean x-y",
            "direction": "as predicted" if _signed_rank_direction(x, y) > 0 else "against",
            "p": p, "tasks": ",".join(d.task),
            "missing": ",".join(sorted(set(tasks) - set(d.task))),
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for fam in ("primary", "secondary"):
        sel = out.family == fam
        out.loc[sel, "p_holm"] = holm(out.loc[sel, "p"].to_numpy())
    out["holds"] = (out.p_holm < ALPHA) & (out.direction == "as predicted")
    out["significant_against"] = (out.p_holm < ALPHA) & (out.direction == "against")
    return out


def decision(res: pd.DataFrame) -> list[str]:
    """The report's decision rule applied to the held-out family (see ANALYSIS_PLAN.md)."""
    get = res.set_index("id")
    h1 = bool(get.loc["H1", "holds"])
    h3a = bool(get.loc[f"H3a-C3B-{int(DECISION_LEVEL * 100)}", "holds"])
    h3b = bool(get.loc[f"H3b-{int(DECISION_LEVEL * 100)}", "holds"])
    lines = []
    if h1:
        lines.append("H1 holds: the ensemble paper. Scale up (GIFT-Eval Energy and Nature) and target IJF or "
                     "Applied Energy.")
    elif h3a:
        lines.append("H1 fails, H3a holds at 80% for Chronos-3 Base: the coverage paper, \"Chronos-3 alone is "
                     "accurate but miscalibrated\".")
    else:
        lines.append("H1 and H3a fail: the compute-audited negative result (IJF replication scope or TMLR).")
    lines.append(f"H3b at 80% {'holds' if h3b else 'does not hold'}: the ensemble "
                 f"{'does' if h3b else 'does not'} give better-scoring intervals than Chronos-3 Base after ACI.")
    if bool(get.loc["H1", "significant_against"]):
        lines.append("H1 is significant in the opposite direction: the ensemble is worse than Chronos-3 Base.")
    return lines


def to_markdown(res: pd.DataFrame) -> str:
    cols = ["id", "family", "n_tasks", "agree", "mean_x", "mean_y", "effect", "effect_kind", "direction", "p", "p_holm",
            "holds"]
    return res[cols].to_markdown(index=False, floatfmt=".4f")
