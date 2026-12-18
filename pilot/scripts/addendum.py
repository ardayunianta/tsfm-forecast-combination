"""Run the pre-specified exploratory analyses of ADDENDUM_PLAN.md.

    .venv/bin/python scripts/addendum.py --tasks pilot             # development and debugging (the only use allowed
                                                                   # before the code freeze)
    .venv/bin/python scripts/addendum.py --tasks all --out results/addendum   # once, after the code freeze

Any task outside the pilot is refused unless every addendum file is hashed in ADDENDUM_CODE.sha256 and the hashes
check out (ADDENDUM_PLAN.md, ground rules 1-2). Writes CSVs and addendum_summary.md to --out.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Timestamps and covariates come from the fev datasets already on disk; never fetch anything.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from tsfm_pilot import QUANTILE_GRID  # noqa: E402
from tsfm_pilot.addendum import COMPARATOR, DELTA, LEVELS, POOL, verify_code_freeze  # noqa: E402
from tsfm_pilot.addendum.a7 import a7_rows, lear_check, load_baselines  # noqa: E402
from tsfm_pilot.addendum.data import load_task_data  # noqa: E402
from tsfm_pilot.addendum.decomposition import (  # noqa: E402
    crps_decomposition, decomposition, exante_bound, gate, task_sql_rows)
from tsfm_pilot.addendum.diagnostics import (  # noqa: E402
    christoffersen, coverage_diagnostics, quantile_bin_histogram)
from tsfm_pilot.addendum.family import run_family_a  # noqa: E402
from tsfm_pilot.addendum.lacp import VARIANTS, la_calibrate  # noqa: E402
from tsfm_pilot.addendum.online import boa_combiner, murphy, per_level_loss, qra_combiner  # noqa: E402
from tsfm_pilot.addendum.scores import window_sql  # noqa: E402
from tsfm_pilot.conformal import calibrate  # noqa: E402
from tsfm_pilot.confirm import HELD_OUT  # noqa: E402
from tsfm_pilot.metrics import interval_score  # noqa: E402
from tsfm_pilot.tasks import PILOT_TASKS, resolve_task_names  # noqa: E402

MAIN_METHODS = ("raw", "aci", "lacp")  # bootstrapped; the ablations get point values only
CONFORMAL_ON = (COMPARATOR, "ens_median")


def interval_summary(td, lo, hi, c) -> dict[str, float]:
    ms, wd = [], []
    for i, w in enumerate(td.eval_windows):
        s = td.scales[w][:, None, :]
        ms.append(np.nanmean(interval_score(td.truth.y_true[w], lo[i], hi[i], c) / s))
        wd.append(np.nanmean((hi[i] - lo[i]) / s))
    return {"msis": float(np.mean(ms)), "width": float(np.mean(wd))}


def run_task(task: str, bootstrap: bool, log) -> dict[str, list]:
    t0 = time.time()
    out = {k: [] for k in ("sql", "decomp", "crps", "bound", "gate", "conformal", "christoffersen", "pit", "levels",
                           "murphy", "qra_weights", "a7", "a7_lear", "notes")}
    td = load_task_data(task)
    base, a7_notes = load_baselines(td)
    out["notes"] += a7_notes
    out["a7"] += a7_rows(td, base)
    out["a7_lear"] += lear_check(td, base)
    if not td.has(*POOL):
        out["notes"].append(f"{task}: dropped, pool members missing: {td.missing}")
        return out
    has_ref = td.has(COMPARATOR)
    if not has_ref:
        out["notes"].append(f"{task}: {COMPARATOR} missing; every analysis that needs it is skipped")
    sets = {"pool": POOL} | ({"pool_c3b": POOL + [COMPARATOR]} if has_ref else {})
    for tag, names in sets.items():
        td.forecasts[f"boa_{tag}"] = boa_combiner(td, names)
        qra, wts = qra_combiner(td, names)
        td.forecasts[f"qra_{tag}"] = qra
        for w in td.eval_windows:
            out["qra_weights"] += [{"task": task, "set": tag, "window": w, "level": float(QUANTILE_GRID[j]),
                                    "member": n, "weight": float(wts[w][j, k])}
                                   for j in range(wts[w].shape[0]) for k, n in enumerate(names)]
    log(f"  {task}: combiners done ({time.time() - t0:.0f}s)")
    sqlw = {name: window_sql(td, name) for name in td.forecasts}
    out["decomp"].append(decomposition(td, sqlw))
    if has_ref:
        out["crps"].append(crps_decomposition(td))
        out["bound"].append(exante_bound(td))
        g, gate_sql = gate(td, sqlw)
        out["gate"].append(g)
        sqlw["gate"] = gate_sql
    out["sql"] += task_sql_rows(td, sqlw)
    log(f"  {task}: A1-A3 done ({time.time() - t0:.0f}s)")

    for name in [f for f in CONFORMAL_ON if f in td.forecasts]:
        frozen = {m: calibrate(td.truth, td.forecasts[name], m, burn_in=td.burn_in) for m in ("raw", "aci")}
        for c in LEVELS:
            methods = {m: (frozen[m].lo[c], frozen[m].hi[c]) for m in frozen}
            for v, cfg in VARIANTS.items():
                methods[v] = la_calibrate(td, name, c, cfg)
            for m, (lo, hi) in methods.items():
                row = {"task": task, "forecast": name, "method": m, "level": c, "sub_daily": td.sub_daily,
                       "covariate": td.covariate_name}
                row.update(coverage_diagnostics(td, lo, hi, c, bootstrap=bootstrap and m in MAIN_METHODS))
                row.update(interval_summary(td, lo, hi, c))
                out["conformal"].append(row)
                if np.isclose(c, 0.8) and m in MAIN_METHODS:
                    out["christoffersen"].append({"task": task, "forecast": name, "method": m,
                                                  **christoffersen(td, lo, hi)})
        out["pit"].append({"task": task, "forecast": name, **quantile_bin_histogram(td, name)})
    log(f"  {task}: A4-A5 done ({time.time() - t0:.0f}s)")

    level_names = [n for n in POOL + [COMPARATOR, "ens_median", "ens_mean", "ens_pool", "boa_pool", "boa_pool_c3b",
                                      "qra_pool", "qra_pool_c3b"] if n in td.forecasts]
    out["levels"] += per_level_loss(td, level_names)
    if has_ref:
        out["murphy"] += murphy(td, [COMPARATOR, "ens_median", "boa_pool_c3b"])
    log(f"  {task}: A8 done ({time.time() - t0:.0f}s)")
    return out


def published_baselines(tasks: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A7 context table (published fev-bench SQL over all windows) and fev's trained-on-this-dataset flags (A6)."""
    frames = [pd.read_csv(p) for p in sorted((ROOT / "configs" / "fev_results").glob("*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    d = d[d.task_name.isin(tasks)]
    sql = d.pivot_table(index="task_name", columns="model_name", values="test_error")
    leak = d[["model_name", "task_name", "trained_on_this_dataset"]].sort_values(["model_name", "task_name"])
    return sql, leak


def fmt(df: pd.DataFrame, cols=None, floatfmt=".4f") -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    return (df[cols] if cols else df).to_markdown(index=False, floatfmt=floatfmt) + "\n"


def write_summary(path: Path, res: dict[str, pd.DataFrame], fam: pd.DataFrame, family_tasks: list[str],
                  family_label: str, notes: list[str]) -> None:
    sql = res["sql"]
    lines = ["# Addendum analyses (ADDENDUM_PLAN.md, frozen 2026-12-16 17:59 UTC)", "",
             f"Tasks run: {', '.join(sorted(sql.task.unique()))}.", "",
             f"Family A computed on: {family_label} ({len(family_tasks)} tasks).", ""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    lines += ["## Family A (exploratory; Holm across eight tests)", "",
              fmt(fam, ["id", "n_tasks", "agree", "mean_x", "mean_y", "effect", "effect_kind", "direction", "p",
                        "p_holm", "holds"]),
              "Non-superiority rows hold when the combiner's SQL exceeds (1 - δ) × Chronos-3 Base's, δ = "
              f"{DELTA:.0%}; their p is twice the one-sided p.", ""]
    a1 = fam[fam.id == "A1"]
    if len(a1) and "ci_lo95" in a1:
        r = a1.iloc[0]
        lines += [f"A1 descriptive: geometric-mean SQL ratio {r.effect:.4f} (95% bootstrap over tasks "
                  f"{r.get('ci_lo95', np.nan):.4f}-{r.get('ci_hi95', np.nan):.4f}); TOST p {r.get('tost_p', np.nan):.4f}.",
                  ""]
    piv = sql.pivot_table(index="task", columns="forecast", values="SQL")
    lines += ["## SQL over evaluated windows (A1, A3, A8)", "", piv.reset_index().to_markdown(index=False,
                                                                                            floatfmt=".4f"), ""]
    dm = sql[sql.forecast == "ens_median"][["task", "dm", "dm_p", "dm_n"]] if "dm" in sql else None
    lines += ["### Per-task Diebold-Mariano, median ensemble vs Chronos-3 Base (HLN; positive = ensemble worse)", "",
              fmt(dm)]
    lines += ["## A2 decomposition on fev's SQL scale", "",
              fmt(res["decomp"], [c for c in ["task", "mean_member_SQL", "SQL_C3B", "G", "D", "D_rel", "C_median",
                                              "ratio_mean_C3B", "check_identity_gap", "check_min_A"]
                                  if c in res["decomp"]]),
              "### Linear-pool CRPS identity (scaled CRPS)", "",
              fmt(res["crps"], [c for c in ["task", "crps_member", "crps_pool", "crps_disagreement", "crps_reference",
                                            "crps_G", "crps_identity_residual"] if c in res["crps"]]),
              "### Ex-ante bound", ""]
    b = res["bound"]
    if len(b):
        dd = res["decomp"].set_index("task")
        b = b.assign(realised_ratio=b.task.map(dd["ratio_mean_C3B"]))
        rho = b[["predicted_ratio", "realised_ratio"]].corr(method="spearman").iloc[0, 1]
        same = int(np.sum((b.predicted_ratio > 1) == (b.realised_ratio > 1)))
        lines += [fmt(b), f"Spearman(predicted, realised) = {rho:.3f}; same side of 1 on {same} of {len(b)} tasks.", ""]
    lines += ["## A3 gate", "", fmt(res["gate"])]
    conf = res["conformal"]
    main = conf[conf.method.isin(MAIN_METHODS)]
    cols = [c for c in ["task", "forecast", "method", "level", "cov_long", "long_err", "block_err", "miss_lo",
                        "miss_hi", "msis", "width"] if c in main]
    lines += ["## A4-A5 conformal and conditional coverage (raw, frozen ACI, LA-CP)", "", fmt(main, cols)]
    if len(conf):
        agg = conf.groupby(["forecast", "method", "level"])[[c for c in ["long_err", "block_err", "miss_lo_err",
                                                                         "miss_hi_err", "msis"] if c in conf]].mean()
        lines += ["### Mean over tasks, every method and ablation (C8 table)", "",
                  agg.reset_index().to_markdown(index=False, floatfmt=".4f"), ""]
    lines += ["### Christoffersen independence of 80% misses along the horizon", "", fmt(res["christoffersen"])]
    pit = res["pit"]
    lines += ["### Quantile-bin histogram deviation (raw forecasts)", "",
              fmt(pit, ["task", "forecast", "max_abs_dev", "total_abs_dev"] if len(pit) else None)]
    lv = res["levels"]
    if len(lv):
        ref = lv[lv.forecast == COMPARATOR].set_index(["task", "level"]).loss
        lv = lv.assign(rel=lv.loss / lv.set_index(["task", "level"]).index.map(ref))
        g = lv.groupby(["forecast", "level"]).rel.apply(lambda v: float(np.exp(np.mean(np.log(v))))).unstack()
        lines += ["## A8 per-level loss relative to Chronos-3 Base (geometric mean over tasks)", "",
                  g.reset_index().to_markdown(index=False, floatfmt=".3f"), ""]
    lines += a7_summary(res.get("a7"), res.get("a7_lear"))
    lines += ["## A6-A7 published fev-bench context (SQL over all windows) and leakage flags", "",
              "See published_sql.csv and leakage_flags.csv.", ""]
    path.write_text("\n".join(lines))


def a7_summary(a7: pd.DataFrame | None, check: pd.DataFrame | None) -> list[str]:
    """A7 tables: baselines against Chronos-3 Base, LEAR on the price tasks, and the LEAR agreement check."""
    if a7 is None or len(a7) == 0:
        return ["## A7 baselines", "", "_none_", ""]
    lines = ["## A7 baselines (descriptive)", ""]
    stat = a7[a7.quantiles == "model"]
    for metric in ("SQL_all", "MASE_all"):
        piv = stat.pivot_table(index="task", columns="forecast", values=metric)
        lines += [f"### {metric.replace('_all', '')} over all windows", "",
                  piv.reset_index().to_markdown(index=False, floatfmt=".4f"), ""]
        if COMPARATOR in piv:
            rel = piv.div(piv[COMPARATOR], axis=0)
            gm = np.exp(np.log(rel).mean()).rename("geo-mean ratio to C3B")
            n = rel.notna().sum().rename("tasks")
            wins = (rel < 1).sum().rename("better than C3B")
            lines += [pd.concat([gm, n, wins], axis=1).reset_index().to_markdown(index=False, floatfmt=".3f"), ""]
    lear = a7[a7.forecast.str.startswith("lear")]
    if len(lear):
        ref = a7[a7.forecast.isin([COMPARATOR, "ens_median", "lightgbm-q"]) & a7.task.isin(lear.task.unique())]
        both = pd.concat([lear, ref])
        lines += ["### LEAR on the price tasks", "",
                  "MASE over all windows; SQL over the evaluated windows (LEAR's quantiles are split-conformal from "
                  "earlier windows, so it has none before the burn-in).", "",
                  both.pivot_table(index="task", columns="forecast", values="MASE_all").reset_index()
                  .to_markdown(index=False, floatfmt=".4f"), "",
                  both.pivot_table(index="task", columns="forecast", values="SQL_eval").reset_index()
                  .to_markdown(index=False, floatfmt=".4f"), ""]
    if check is not None and len(check):
        lines += ["### Our LEAR against the forecasts published with epftoolbox (same days)", "",
                  check.to_markdown(index=False, floatfmt=".4f"), ""]
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["pilot"])
    p.add_argument("--out", default=None)
    p.add_argument("--no-bootstrap", action="store_true", help="skip the block bootstrap (faster debugging)")
    a = p.parse_args()
    tasks = resolve_task_names(a.tasks)
    outside = [t for t in tasks if t not in PILOT_TASKS]
    if outside:
        ok, msg = verify_code_freeze()
        if not ok:
            sys.exit(f"refusing to run on non-pilot tasks {outside}: {msg}")
        print(msg)
    out_dir = Path(a.out) if a.out else ROOT / "results" / ("addendum" if outside else "addendum_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    def log(msg):
        print(msg, flush=True)

    acc: dict[str, list] = {}
    for t in tasks:
        log(f"{t}")
        for k, v in run_task(t, not a.no_bootstrap, log).items():
            acc.setdefault(k, []).extend(v)
    notes = acc.pop("notes")
    res = {k: pd.DataFrame(v) for k, v in acc.items()}
    held = [t for t in tasks if t in HELD_OUT]
    family_tasks, label = (held, "the held-out tasks") if held else (tasks, "pilot tasks, for debugging only")
    cov = res["conformal"][["task", "forecast", "method", "level", "long_err"]
                           + (["block_err"] if "block_err" in res["conformal"] else [])]
    if "block_err" not in cov:
        cov = cov.assign(block_err=np.nan)
    fam = run_family_a(res["sql"], cov, family_tasks)
    for k, df in res.items():
        df.to_csv(out_dir / f"{k}.csv", index=False)
    fam.to_csv(out_dir / "family_a.csv", index=False)
    pub, leak = published_baselines(tasks)
    pub.to_csv(out_dir / "published_sql.csv")
    leak.to_csv(out_dir / "leakage_flags.csv", index=False)
    write_summary(out_dir / "addendum_summary.md", res, fam, family_tasks, label, notes)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
