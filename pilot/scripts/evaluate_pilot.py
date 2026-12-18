"""Score cached forecasts and test hypotheses H1-H4.

    python scripts/evaluate_pilot.py                      # pilot tasks, default pool and comparator
    python scripts/evaluate_pilot.py --tasks epf_de       # one task (smoke test)
    python scripts/evaluate_pilot.py --extra lightgbm-q   # also score the LightGBM baseline and test H4
    python scripts/evaluate_pilot.py --tasks all --extra lightgbm-q --out results/full18   # the 18-task run

The pre-specified tests of ANALYSIS_PLAN.md (tsfm_pilot.confirm) run on the held-out tasks that were evaluated,
and again on all evaluated tasks as description only.

Writes CSVs and results/summary.md. Tasks without cached forecasts for every pool member are skipped with a note.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_pilot import cache, confirm
from tsfm_pilot.evaluate import evaluate_task
from tsfm_pilot.models import POOL
from tsfm_pilot.stats import geometric_mean_ratio, paired_bootstrap, wilcoxon_across_tasks
from tsfm_pilot.tasks import ENERGY_COVARIATE_TASKS, PILOT_TASKS, resolve_task_names

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPF = [t for t in ENERGY_COVARIATE_TASKS if t.startswith("epf_")]


def published_sql(model: str, task: str) -> float:
    path = Path(__file__).resolve().parents[1] / "configs" / "fev_results" / f"{model}.csv"
    if not path.exists():
        return np.nan
    df = pd.read_csv(path)
    row = df[df.task_name == task]
    return float(row.SQL.iloc[0]) if len(row) else np.nan


def fmt(x: float, digits: int = 4) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def h1_table(win: pd.DataFrame, ensemble: str, comparator: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for task, g in win.groupby("task"):
        a = g[g.forecast == ensemble].sort_values("window").SQL.to_numpy()
        b = g[g.forecast == comparator].sort_values("window").SQL.to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        rows.append({"task": task, "sql_ens": a.mean(), "sql_cmp": b.mean(), "ratio": a.mean() / b.mean(),
                     **paired_bootstrap(a, b)})
    t = pd.DataFrame(rows)
    across = wilcoxon_across_tasks(t.sql_ens, t.sql_cmp) if len(t) else {}
    across["gmean_ratio"] = geometric_mean_ratio(t.sql_ens, t.sql_cmp) if len(t) else np.nan
    return t, across


def confirmatory_section(win, corr, cov_long, conf, out: Path) -> list[str]:
    """The pre-specified family on the held-out tasks (confirmatory) and on every evaluated task (description)."""
    evaluated = sorted(win.task.unique())
    held = [t for t in confirm.HELD_OUT if t in evaluated]
    lines = ["## Pre-specified tests (ANALYSIS_PLAN.md, frozen 16 Dec 2026)", "",
             "Each test predicts x < y per task. agree: tasks that agree; p: exact two-sided Wilcoxon across tasks; "
             f"p_holm: Holm-adjusted within its family ({sum(t.primary for t in confirm.FAMILY)} primary tests, "
             f"{sum(not t.primary for t in confirm.FAMILY)} secondary); holds: p_holm < {confirm.ALPHA} in the "
             "predicted direction. Only the primary tests feed the decision rule.", ""]
    lines += ["| id | family | x | y | claim |", "|---|---|---|---|---|"]
    lines += [f"| {t.id} | {'primary' if t.primary else 'secondary'} | {t.x} | {t.y} | {t.claim} |"
              for t in confirm.FAMILY] + [""]
    if held:
        res = confirm.run_family(win, corr, cov_long, conf, held)
        res.to_csv(out / "confirmatory_heldout.csv", index=False)
        lines += [f"### Confirmatory: {len(held)} held-out tasks", "", confirm.to_markdown(res), ""]
        lines += ["Decision rule:", ""] + [f"- {d}" for d in confirm.decision(res)] + [""]
        gaps = res[res.missing != ""]
        if len(gaps):
            lines += ["Tasks missing from a test (a forecast was not available):", ""]
            lines += [f"- {r.id}: {r.missing}" for r in gaps.itertuples()] + [""]
    else:
        lines += ["No held-out task was evaluated, so there is no confirmatory result in this run.", ""]
    res_all = confirm.run_family(win, corr, cov_long, conf, evaluated)
    res_all.to_csv(out / "confirmatory_all_tasks.csv", index=False)
    lines += [f"### Description only: all {len(evaluated)} evaluated tasks", "",
              "Six pilot tasks shaped the plan, so these p-values are not confirmatory.", "",
              confirm.to_markdown(res_all), ""]
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=PILOT_TASKS, help="task names, or 'pilot' / 'all'")
    p.add_argument("--members", nargs="+", default=POOL)
    p.add_argument("--comparator", default="chronos-3-base")
    p.add_argument("--extra", nargs="*", default=[], help="other cached forecasts to score alone, e.g. lightgbm-q")
    p.add_argument("--greedy-steps", type=int, default=100)
    p.add_argument("--out", default=str(RESULTS))
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {k: [] for k in ("windows", "conformal", "coverage_h", "correlations", "weights", "full_sql")}
    notes = []
    h4_parts = []
    for task in resolve_task_names(args.tasks):
        missing = [m for m in args.members if not cache.has_forecasts(task, m)]
        if missing:
            notes.append(f"{task}: skipped, pool members not cached: {missing}")
            continue
        res = evaluate_task(task, args.members, [args.comparator], extra_singles=args.extra,
                            greedy_steps=args.greedy_steps)
        notes += res.notes
        for k in parts:
            parts[k].append(getattr(res, k))
        for extra in args.extra:  # H4: the same pool plus one extra member
            if cache.has_forecasts(task, extra):
                res4 = evaluate_task(task, args.members + [extra], [], greedy_steps=args.greedy_steps,
                                     conformal_on=[])
                w4 = res4.windows[res4.windows.kind == "combiner"].copy()
                w4["forecast"] = w4.forecast + f"+{extra}"
                h4_parts.append(w4)
        print(f"{task}: done", flush=True)

    if not parts["windows"]:
        raise SystemExit("nothing to evaluate: " + "; ".join(notes))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    for k, df in tables.items():
        df.to_csv(out / f"{k}.csv", index=False)
    win = tables["windows"]
    if h4_parts:
        win = pd.concat([win] + h4_parts, ignore_index=True)
        pd.concat(h4_parts).to_csv(out / "windows_h4.csv", index=False)

    lines = ["# Summary", "", f"Tasks: {', '.join(sorted(win.task.unique()))}", ""]
    lines += ["## Mean SQL over evaluated windows (lower is better)", ""]
    pivot = win.pivot_table(index="forecast", columns="task", values="SQL", aggfunc="mean")
    task_cols = list(pivot.columns)
    if args.comparator in pivot.index:
        ref = pivot.loc[args.comparator, task_cols].to_numpy()
        pivot["gmean_ratio"] = [geometric_mean_ratio(pivot.loc[f, task_cols].to_numpy(), ref) for f in pivot.index]
        pivot = pivot.sort_values("gmean_ratio")
    lines += [f"gmean_ratio: geometric mean over tasks of SQL / SQL of {args.comparator}.", ""]
    lines += [pivot.to_markdown(floatfmt=".4f"), ""]

    lines += ["## H1: does the pool's median ensemble beat " + args.comparator + "?", ""]
    for ens in ("ens_median", "ens_greedy"):
        t, across = h1_table(win, ens, args.comparator)
        if t.empty:
            continue
        t.to_csv(out / f"h1_{ens}.csv", index=False)
        lines += [f"### {ens}", "", t.to_markdown(index=False, floatfmt=".4f"), "",
                  f"Wins {across.get('wins')}/{across.get('n')} tasks; Wilcoxon p = {fmt(across.get('p_value'))}; "
                  f"geometric-mean SQL ratio = {fmt(across.get('gmean_ratio'))}.", ""]

    corr = tables["correlations"]
    if not corr.empty:
        lines += ["## H2: error correlation between single models (scaled median errors)", "",
                  corr.groupby(["model_a", "model_b"], as_index=False)[["pearson", "spearman"]].mean()
                  .to_markdown(index=False, floatfmt=".3f"), ""]
        wts = tables["weights"]
        if not wts.empty:
            lines += ["Mean greedy weight per member:", "",
                      wts.groupby(["task", "member"]).weight.mean().unstack().to_markdown(floatfmt=".2f"), ""]

    cov_long = confirm.long_horizon_coverage(tables["coverage_h"])
    cov_long.to_csv(out / "coverage_long_horizon.csv", index=False)
    lines += ["## H3: coverage over the last third of the horizon", ""]
    for c in sorted(cov_long.coverage.unique()):
        sub = cov_long[cov_long.coverage == c].pivot_table(index=["forecast", "method"], columns="task",
                                                             values="cov")
        sub.index = [f"{f} / {m}" for f, m in sub.index]
        lines += [f"Nominal {c:.0%}:", "", sub.to_markdown(floatfmt=".3f"), ""]
    conf = tables["conformal"]
    width = conf.groupby(["forecast", "method", "coverage"], as_index=False)[["cov", "msis", "width"]].mean()
    width.to_csv(out / "conformal_summary.csv", index=False)
    lines += ["Mean coverage, scaled interval score and scaled width over tasks and evaluated windows:", "",
              width.to_markdown(index=False, floatfmt=".3f"), ""]

    if h4_parts:
        lines += ["## H4: adding an extra member, electricity-price tasks", ""]
        epf = win[win.task.isin(EPF)]
        for extra in args.extra:
            for ens in ("ens_median", "ens_greedy"):
                t, across = h1_table(epf, f"{ens}+{extra}", ens)
                if not t.empty:
                    lines += [f"{ens} with vs without {extra}:", "", t.to_markdown(index=False, floatfmt=".4f"),
                              "", f"Wins {across.get('wins')}/{across.get('n')}; Wilcoxon p = "
                              f"{fmt(across.get('p_value'))}.", ""]

    lines += confirmatory_section(win, tables["correlations"], cov_long, conf, out)

    full = tables["full_sql"].copy()
    full["SQL_published"] = [published_sql(f, t) for f, t in zip(full.forecast, full.task)]
    lines += ["## Leaderboard check: SQL over all windows vs published fev-bench", "",
              full.to_markdown(index=False, floatfmt=".4f"), ""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
