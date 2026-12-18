"""Write the paper's tables and in-text numbers from the pilot's result files.

    ../pilot/.venv/bin/python make_tables.py

Reads ../pilot/results (the six-task pilot) and, when it exists, ../pilot/results/full18 (the 18-task run). Writes
tables/*.tex and tables/macros.tex. Nothing in the paper's tables is typed by hand except the model facts in
MODELS, which come from the model cards.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
RES = PILOT / "results"
FULL = RES / "full18"
OUT = HERE / "tables"

PILOT_TASKS = ["entsoe_1H", "epf_de", "epf_np", "proenfo_gfc14", "solar_with_weather_1H", "kdd_cup_2022_1D"]
ALL_TASKS = ["entsoe_15T", "entsoe_30T", "entsoe_1H", "epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm",
             "proenfo_gfc12", "proenfo_gfc14", "proenfo_gfc17", "solar_with_weather_15T", "solar_with_weather_1H",
             "kdd_cup_2022_10T", "kdd_cup_2022_30T", "kdd_cup_2022_1D", "uci_air_quality_1H", "uci_air_quality_1D"]

# name, parameters (M), role, licence; from the Hugging Face model cards (16 Dec 2026)
MODELS = [
    ("Chronos-3 Small", 155.6, "pool", "Apache-2.0"),
    ("Chronos-2", 119.5, "pool", "Apache-2.0"),
    ("Timestral-209M", 209.3, "pool", "Modified MIT (revenue cap)"),
    ("Chronos-3 Base", 473.4, "comparator", "Apache-2.0"),
    ("Quantile LightGBM", None, "extra member (H4)", "MIT (library)"),
]
KEY = {"chronos-3-small": "Chronos-3 Small", "chronos-2": "Chronos-2", "timestral-209m": "Timestral-209M",
       "chronos-3-base": "Chronos-3 Base", "lightgbm-q": "Quantile LightGBM"}
FORECAST_LABEL = {
    "chronos-3-base": "Chronos-3 Base (473M)", "chronos-3-small": "Chronos-3 Small", "timestral-209m": "Timestral-209M",
    "chronos-2": "Chronos-2", "lightgbm-q": "Quantile LightGBM", "ens_median": "Median ensemble",
    "ens_mean": "Quantile average", "ens_pool": "Linear pool", "best_past": "Best on past windows",
    "ens_greedy": "Greedy selection", "ens_median+lightgbm-q": "Median ensemble + LightGBM",
}


def tex(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def num(x, d=3) -> str:
    return "--" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def pval(p) -> str:
    if p is None or not math.isfinite(p):
        return "--"
    return f"{p:.3f}" if p >= 0.001 else r"$<$0.001"


def gmean_ratio(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    return float(np.exp(np.mean(np.log(a[ok] / b[ok])))) if ok.any() else float("nan")


def short(task: str) -> str:
    return tex(task.replace("solar_with_weather", "solar").replace("kdd_cup_2022", "kdd").replace("uci_air_quality", "uci_air")
               .replace("proenfo_", ""))


def table(path: str, header: list[str], rows: list[list[str]], align: str, caption: str, label: str,
          note: str = "", size: str = r"\small") -> None:
    lines = [r"\begin{table}[t]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines += [rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}"]
    lines += [r"\end{table}", ""]
    (OUT / path).write_text("\n".join(lines))


def tasks_table(macros: dict) -> None:
    cfg = {t["dataset_config"]: t for t in yaml.safe_load((PILOT / "configs" / "fev_bench_tasks.yaml").read_text())["tasks"]}
    rows = []
    for t in ALL_TASKS:
        c = cfg[t]
        w = c["num_windows"]
        burn = max(2, w // 4)
        known = c.get("known_dynamic_columns") or []
        past = c.get("past_dynamic_columns") or []
        cov = []
        if known:
            cov.append(f"{len(known)} known")
        if past:
            cov.append(f"{len(past)} past")
        rows.append([tex(t), str(c["horizon"]), str(w), str(w - burn), ", ".join(cov) or "--",
                     "pilot" if t in PILOT_TASKS else "held-out"])
    table("tab_tasks.tex", ["Task", "Horizon", "Windows", "Evaluated", "Dynamic covariates", "Set"], rows,
          "lrrrll", "The 18 fev-bench energy and weather tasks with covariates. The first quarter of each task's windows "
          "(at least two) only feeds the learned combiners and the conformal calibration; every method is scored on "
          "the remaining windows.", "tab:tasks")
    macros["NumTasks"] = str(len(ALL_TASKS))


def models_table(macros: dict) -> None:
    rows = [[n, "--" if p is None else f"{p:.1f}", r, tex(l)] for n, p, r, l in MODELS]
    pool = sum(p for _, p, r, _ in MODELS if r == "pool")
    rows.insert(3, [r"\textit{Pool total}", f"{pool:.1f}", "", ""])
    table("tab_models.tex", ["Model", "Parameters (M)", "Role", "Licence"], rows, "lrll",
          "Models. All four foundation models accept known-future and past covariates and are used zero-shot.",
          "tab:models")
    macros["PoolParams"] = f"{pool:.1f}"


def pilot_sql_table(macros: dict) -> None:
    win = pd.concat([pd.read_csv(RES / "windows.csv"), pd.read_csv(RES / "windows_h4.csv")])
    piv = win.groupby(["forecast", "task"]).SQL.mean().unstack()[PILOT_TASKS]
    order = ["chronos-3-base", "chronos-3-small", "timestral-209m", "chronos-2", "lightgbm-q", "ens_median", "ens_mean",
             "ens_pool", "best_past", "ens_greedy", "ens_median+lightgbm-q"]
    piv = piv.loc[[o for o in order if o in piv.index]]
    ref = piv.loc["chronos-3-base"]
    best = piv.min(axis=0)
    rows = []
    for f, r in piv.iterrows():
        cells = [rf"\textbf{{{num(v)}}}" if np.isclose(v, best[t]) else num(v) for t, v in r.items()]
        rows.append([FORECAST_LABEL[f]] + cells + [num(gmean_ratio(r.values, ref.values))])
        if f == "lightgbm-q":
            rows.append([r"\multicolumn{8}{l}{\textit{Combinations of the 484M pool}}"])
    table("tab_pilot_sql.tex", ["Forecast"] + [short(t) for t in PILOT_TASKS] + ["Ratio"], rows, "l" + "r" * 7,
          "Pilot: mean SQL over evaluated windows (lower is better; best per task in bold). Ratio: geometric mean over "
          "tasks of SQL relative to Chronos-3 Base.", "tab:pilot-sql", size=r"\footnotesize")
    for key, f in [("PilotRatioMedian", "ens_median"), ("PilotRatioGreedy", "ens_greedy"),
                   ("PilotRatioSmall", "chronos-3-small"), ("PilotRatioBestPast", "best_past"),
                   ("PilotRatioChronosTwo", "chronos-2"), ("PilotRatioLightGBM", "lightgbm-q"),
                   ("PilotRatioTimestral", "timestral-209m")]:
        macros[key] = num(gmean_ratio(piv.loc[f].values, ref.values))
    macros["PilotMedianWorsePct"] = f"{(gmean_ratio(piv.loc['ens_median'].values, ref.values) - 1) * 100:.1f}"
    macros["PilotSmallWorsePct"] = f"{(gmean_ratio(piv.loc['chronos-3-small'].values, ref.values) - 1) * 100:.1f}"
    for t in ("epf_de", "epf_np"):
        macros["PilotHFour" + t.split("_")[1].upper()] = f"{(piv.loc['ens_median+lightgbm-q', t] / piv.loc['ens_median', t] - 1) * 100:.1f}"
    for key, f in [("PilotRatioMean", "ens_mean"), ("PilotRatioPool", "ens_pool")]:
        macros[key] = num(gmean_ratio(piv.loc[f].values, ref.values))
    conf = pd.read_csv(RES / "conformal.csv")
    conf = conf[np.isclose(conf.coverage, 0.8)].groupby(["forecast", "method", "task"])[["width", "cov"]].mean()
    conf = conf.groupby(["forecast", "method"]).mean()  # every task weighs the same
    macros["PilotWidthEnsRaw"] = f"{conf.loc[('ens_median', 'raw'), 'width']:.2f}"
    macros["PilotWidthCBRaw"] = f"{conf.loc[('chronos-3-base', 'raw'), 'width']:.2f}"
    macros["PilotWidthEnsAci"] = f"{conf.loc[('ens_median', 'aci'), 'width']:.2f}"
    macros["PilotWidthCBAci"] = f"{conf.loc[('chronos-3-base', 'aci'), 'width']:.2f}"
    macros["PilotCovEnsRawAll"] = f"{conf.loc[('ens_median', 'raw'), 'cov']:.2f}"
    macros["PilotCovCBRawAll"] = f"{conf.loc[('chronos-3-base', 'raw'), 'cov']:.2f}"
    wts = pd.read_csv(RES / "weights.csv").groupby(["task", "member"]).weight.mean().unstack()
    macros["PilotChronosTwoMaxWeight"] = f"{wts['chronos-2'].max():.2f}"
    corr = pd.read_csv(RES / "correlations.csv")
    pair = corr.apply(lambda r: frozenset((r.model_a, r.model_b)), axis=1)
    mean_r = corr.groupby(pair).pearson.mean()
    macros["PilotCorrSmallBase"] = f"{mean_r[frozenset(('chronos-3-small', 'chronos-3-base'))]:.2f}"
    lg = [v for k, v in mean_r.items() if "lightgbm-q" in k]
    macros["PilotCorrLightGBMMin"], macros["PilotCorrLightGBMMax"] = f"{min(lg):.2f}", f"{max(lg):.2f}"
    cov = pd.read_csv(RES / "coverage_long_horizon.csv")
    raw = cov[(cov.forecast == "chronos-3-base") & (cov.method == "raw") & np.isclose(cov.coverage, 0.8)].set_index("task")["cov"]
    macros["PilotCBRawMin"], macros["PilotCBRawMinTask"] = f"{raw.min():.2f}", tex(raw.idxmin())
    macros["PilotCBRawMax"], macros["PilotCBRawMaxTask"] = f"{raw.max():.2f}", tex(raw.idxmax())
    full = pd.read_csv(RES / "full_sql.csv")
    pub = {}
    for m in KEY:
        p = PILOT / "configs" / "fev_results" / f"{m}.csv"
        if p.exists():
            d = pd.read_csv(p)
            pub.update({(m, t): s for t, s in zip(d.task_name, d.SQL)})
    diffs = [abs(r.SQL_all_windows - pub[(r.forecast, r.task)]) for r in full.itertuples() if (r.forecast, r.task) in pub]
    macros["LeaderboardMaxDiff"] = f"{max(diffs):.4f}"
    macros["LeaderboardPairs"] = str(len(diffs))


TEST_LABEL = {
    "H1": "H1", "H2": "H2", "H3a-C3B-80": r"H3a, C3B, 80\%", "H3a-C3B-90": r"H3a, C3B, 90\%",
    "H3a-C3B-98": r"H3a, C3B, 98\%", "H3a-ens-80": r"H3a, ens., 80\%", "H3a-ens-90": r"H3a, ens., 90\%",
    "H3a-ens-98": r"H3a, ens., 98\%", "H3b-80": r"H3b, 80\%", "H3b-90": r"H3b, 90\%", "H3b-98": r"H3b, 98\%",
    "H4": "H4",
}


def tests_rows(df: pd.DataFrame) -> list[list[str]]:
    rows = []
    for fam in ("primary", "secondary"):
        sub = df[df.family == fam]
        rows.append([rf"\multicolumn{{8}}{{l}}{{\textit{{{fam.capitalize()} family}}}}"])
        for r in sub.itertuples():
            eff = num(r.effect, 3) if r.effect_kind.startswith("gmean") else f"{r.effect:+.3f}"
            rows.append([TEST_LABEL[r.id], f"{r.agree}/{r.n_tasks}", num(r.mean_x), num(r.mean_y), eff,
                         pval(r.p), pval(r.p_holm), r"\checkmark" if r.holds else ""])
    return rows


def tests_tables(macros: dict) -> None:
    hdr = ["Test", "Agree", "Mean $x$", "Mean $y$", "Effect", "$p$", "$p_{\\mathrm{Holm}}$", "Holds"]
    pilot = pd.read_csv(RES / "confirmatory_all_tasks.csv")
    table("tab_pilot_tests.tex", hdr, tests_rows(pilot), "lrrrrrrc",
          "Pilot (six tasks, descriptive): the pre-specified family. Each test predicts $x<y$ per task; Agree counts "
          "tasks in the predicted direction. Effect is the geometric-mean ratio $x/y$ for SQL and interval score, and "
          "the mean difference $x-y$ for coverage errors and correlations. With six tasks the smallest attainable "
          "two-sided $p$ is 0.031.", "tab:pilot-tests", size=r"\footnotesize")
    g = pilot.set_index("id")
    macros["PilotHOneP"] = pval(g.loc["H1", "p"])
    macros["PilotHOneAgree"] = str(g.loc["H1", "agree"])
    macros["PilotHThreeACBP"] = pval(g.loc["H3a-C3B-80", "p"])
    macros["PilotHThreeAEnsP"] = pval(g.loc["H3a-ens-80", "p"])
    macros["PilotHThreeACBRaw"] = f"{g.loc['H3a-C3B-80', 'mean_y'] * 100:.1f}"
    macros["PilotHThreeACBAci"] = f"{g.loc['H3a-C3B-80', 'mean_x'] * 100:.1f}"
    macros["PilotHThreeAEnsRaw"] = f"{g.loc['H3a-ens-80', 'mean_y'] * 100:.1f}"
    macros["PilotHThreeAEnsAci"] = f"{g.loc['H3a-ens-80', 'mean_x'] * 100:.1f}"
    macros["PilotHThreeBRatio"] = num(g.loc["H3b-80", "effect"])
    macros["PilotHTwoX"] = num(g.loc["H2", "mean_x"], 2)
    macros["PilotHTwoY"] = num(g.loc["H2", "mean_y"], 2)
    macros["PilotHFourRatio"] = num(g.loc["H4", "effect"])

    conf_path = FULL / "confirmatory_heldout.csv"
    if conf_path.exists():
        held = pd.read_csv(conf_path)
        table("tab_confirmatory.tex", hdr, tests_rows(held), "lrrrrrrc",
              "Confirmatory tests on the held-out tasks, as frozen in the analysis plan (Holm correction within each "
              "family).", "tab:confirmatory", size=r"\footnotesize")
        macros["ConfirmStatus"] = "done"
    else:
        (OUT / "tab_confirmatory.tex").write_text(
            "\\begin{table}[t]\\centering\\caption{Confirmatory tests on the 12 held-out tasks.}\\label{tab:confirmatory}\n"
            "\\tbd{Pending: written by make\\_tables.py once results/full18 exists.}\\end{table}\n")
        macros["ConfirmStatus"] = "pending"


def coverage_table() -> None:
    cov = pd.read_csv(RES / "coverage_long_horizon.csv")
    cov["err"] = (cov["cov"] - cov["coverage"]).abs()
    rows = []
    for f in ["chronos-3-base", "chronos-3-small", "timestral-209m", "chronos-2", "ens_median", "ens_greedy"]:
        cells = []
        for lvl in (0.8, 0.9, 0.98):
            for m in ("raw", "split", "cqr", "aci"):
                s = cov[(cov.forecast == f) & np.isclose(cov.coverage, lvl) & (cov.method == m)]
                cells.append(f"{s.err.mean() * 100:.1f}")
        rows.append([FORECAST_LABEL[f]] + cells)
    hdr = ["Forecast"] + [m for _ in range(3) for m in ("raw", "split", "CQR", "ACI")]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Pilot: mean absolute coverage error (percentage points) over the last third of the horizon, "
             r"averaged over the six tasks.}", r"\label{tab:pilot-coverage}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{l" + "r" * 12 + "}", r"\toprule",
             r" & \multicolumn{4}{c}{80\%} & \multicolumn{4}{c}{90\%} & \multicolumn{4}{c}{98\%} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}", " & ".join(hdr) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    (OUT / "tab_pilot_coverage.tex").write_text("\n".join(lines))


def compute_table(macros: dict) -> None:
    t = pd.read_csv(RES / "timings.csv")
    t = t[t.task.isin(PILOT_TASKS)].drop_duplicates(["model", "task", "device"], keep="last")
    smoke = PILOT / "kaggle" / "runs" / "smoke"
    t4 = {}
    for g in ("gpu0", "gpu1"):
        log = smoke / f"{g}.log"
        if log.exists():
            for line in log.read_text().splitlines():
                if "] epf_de:" in line and "inference" in line:
                    m = line.split("]")[0].strip("[")
                    t4[m] = float(line.split("inference ")[1].split("s")[0])
    rows = []
    minutes = {}
    for m, label in KEY.items():
        dev = "cpu" if m == "lightgbm-q" else "mps"
        s = t[(t.model == m) & (t.device == dev) & t.task.isin(PILOT_TASKS)]
        total = s.inference_s.sum() if s.task.nunique() == len(PILOT_TASKS) else float("nan")
        minutes[m] = total / 60
        epf_mac = s[s.task == "epf_de"].inference_s
        rows.append([label, "CPU" if dev == "cpu" else "Apple M2 Pro GPU", num(total / 60, 1),
                     num(float(epf_mac.iloc[0]), 1) if len(epf_mac) else "--", num(t4.get(m, float("nan")), 1),
                     num(s.peak_rss_gb.max(), 1) if len(s) else "--"])
    table("tab_compute.tex", ["Model", "Mac device", "Pilot total (min)", r"\texttt{epf\_de} Mac (s)",
                              r"\texttt{epf\_de} T4 (s)", "Peak RSS (GB)"], rows, "llrrrr",
          "Compute. Inference time on the Mac summed over the six pilot tasks, and on one task (EPF Germany) on the Mac "
          "and on one NVIDIA T4. LightGBM time includes retraining at every window.", "tab:compute",
          size=r"\footnotesize")
    pool = sum(minutes[m] for m in ("chronos-3-small", "chronos-2", "timestral-209m"))
    macros["PilotPoolMinutes"] = f"{pool:.1f}"
    macros["PilotBaseMinutes"] = f"{minutes['chronos-3-base']:.1f}"
    macros["PilotLightGBMMinutes"] = f"{minutes['lightgbm-q']:.1f}"


HELD_OUT = [t for t in ALL_TASKS if t not in PILOT_TASKS]


def heldout_tables(macros: dict) -> None:
    """Held-out SQL by forecast, per-task H1, confirmatory numbers for the text, leaderboard check and T4 compute."""
    if not (FULL / "confirmatory_heldout.csv").exists():
        return
    parts = [pd.read_csv(FULL / "windows.csv")]
    if (FULL / "windows_h4.csv").exists():
        parts.append(pd.read_csv(FULL / "windows_h4.csv"))
    piv = pd.concat(parts).groupby(["forecast", "task"]).SQL.mean().unstack()
    order = ["chronos-3-base", "chronos-3-small", "timestral-209m", "chronos-2", "lightgbm-q", "ens_median", "ens_mean",
             "ens_pool", "best_past", "ens_greedy", "ens_median+lightgbm-q"]
    piv = piv.loc[[o for o in order if o in piv.index]]
    ref = piv.loc["chronos-3-base"]
    rows = []
    for f, r in piv.iterrows():
        held = r[HELD_OUT]
        better = int(np.sum(held.values < ref[HELD_OUT].values)) if f != "chronos-3-base" else None
        rows.append([FORECAST_LABEL[f], num(gmean_ratio(held.values, ref[HELD_OUT].values)),
                     "--" if better is None else f"{better}/{len(HELD_OUT)}",
                     num(gmean_ratio(r[ALL_TASKS].values, ref[ALL_TASKS].values))])
        if f == "lightgbm-q":
            rows.append([r"\multicolumn{4}{l}{\textit{Combinations of the 484M pool}}"])
    table("tab_heldout_sql.tex", ["Forecast", "Ratio, 12 held-out", "Better than C3B", "Ratio, all 18"], rows, "lrrr",
          "SQL relative to Chronos-3 Base (geometric mean over tasks of the ratio of mean SQL over evaluated windows; "
          "below 1 is better). Better than C3B: held-out tasks on which the forecast has the lower SQL. Only the median "
          "ensemble (H1) and the median ensemble with LightGBM (H4) were tested; the other rows are descriptive.",
          "tab:heldout-sql", size=r"\footnotesize")
    for key, f in [("HeldRatioSmall", "chronos-3-small"), ("HeldRatioTimestral", "timestral-209m"),
                   ("HeldRatioChronosTwo", "chronos-2"), ("HeldRatioLightGBM", "lightgbm-q"),
                   ("HeldRatioMean", "ens_mean"), ("HeldRatioPool", "ens_pool"), ("HeldRatioBestPast", "best_past"),
                   ("HeldRatioGreedy", "ens_greedy")]:
        macros[key] = num(gmean_ratio(piv.loc[f, HELD_OUT].values, ref[HELD_OUT].values))
    combos = [f for f in ("ens_median", "ens_mean", "ens_pool", "best_past", "ens_greedy") if f in piv.index]
    best = min(combos, key=lambda f: gmean_ratio(piv.loc[f, HELD_OUT].values, ref[HELD_OUT].values))
    macros["HeldBestCombiner"] = FORECAST_LABEL[best].lower()
    macros["HeldBestCombinerRatio"] = num(gmean_ratio(piv.loc[best, HELD_OUT].values, ref[HELD_OUT].values))

    h1 = pd.read_csv(FULL / "h1_ens_median.csv").set_index("task").loc[HELD_OUT]
    rows = [[tex(t), num(r.sql_ens), num(r.sql_cmp), num(r.ratio), f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]", str(int(r.n))]
            for t, r in h1.iterrows()]
    table("tab_heldout_h1.tex", ["Task", "Median ens.", "C3B", "Ratio", "95\\% CI of difference", "Windows"], rows,
          "lrrrcr", "Median ensemble against Chronos-3 Base on each held-out task: mean SQL over evaluated windows, their "
          "ratio, and a paired bootstrap interval for the mean per-window difference (ensemble minus Chronos-3 Base; "
          "negative favours the ensemble).", "tab:heldout-h1", size=r"\footnotesize")
    wins = h1[h1.ratio < 1].index.tolist()
    macros["HeldEnsWinTasks"] = ", ".join(rf"\texttt{{{tex(t)}}}" for t in wins)
    macros["HeldWorstTask"] = rf"\texttt{{{tex(h1.ratio.idxmax())}}}"
    macros["HeldWorstRatio"] = num(h1.ratio.max(), 2)
    macros["HeldBestTask"] = rf"\texttt{{{tex(h1.ratio.idxmin())}}}"
    macros["HeldBestRatio"] = num(h1.ratio.min(), 2)
    macros["HeldClearLosses"] = str(int((h1.ci_low > 0).sum()))
    macros["HeldClearWins"] = str(int((h1.ci_high < 0).sum()))

    g = pd.read_csv(FULL / "confirmatory_heldout.csv").set_index("id")
    pct = lambda v: f"{v * 100:.1f}"  # noqa: E731
    macros["HeldHOneAgree"] = str(int(g.loc["H1", "agree"]))
    macros["HeldHOneRatio"] = num(g.loc["H1", "effect"])
    macros["HeldMedianWorsePct"] = f"{(g.loc['H1', 'effect'] - 1) * 100:.1f}"
    macros["HeldHOneP"] = pval(g.loc["H1", "p"])
    for tag, key in [("CB", "H3a-C3B-80"), ("CBNinety", "H3a-C3B-90"), ("CBNinetyEight", "H3a-C3B-98"),
                     ("Ens", "H3a-ens-80"), ("EnsNinety", "H3a-ens-90"), ("EnsNinetyEight", "H3a-ens-98")]:
        macros[f"HeldHThreeA{tag}Raw"] = pct(g.loc[key, "mean_y"])
        macros[f"HeldHThreeA{tag}Aci"] = pct(g.loc[key, "mean_x"])
        macros[f"HeldHThreeA{tag}Agree"] = str(int(g.loc[key, "agree"]))
        macros[f"HeldHThreeA{tag}P"] = pval(g.loc[key, "p"])
        macros[f"HeldHThreeA{tag}PHolm"] = pval(g.loc[key, "p_holm"])
    for tag, key in [("", "H3b-80"), ("Ninety", "H3b-90"), ("NinetyEight", "H3b-98")]:
        macros[f"HeldHThreeB{tag}Ratio"] = num(g.loc[key, "effect"])
        macros[f"HeldHThreeB{tag}WorsePct"] = f"{(g.loc[key, 'effect'] - 1) * 100:.1f}"
        macros[f"HeldHThreeB{tag}Agree"] = str(int(g.loc[key, "agree"]))
        macros[f"HeldHThreeB{tag}P"] = pval(g.loc[key, "p"])
        macros[f"HeldHThreeB{tag}PHolm"] = pval(g.loc[key, "p_holm"])
    macros["HeldHOnePHolm"] = pval(g.loc["H1", "p_holm"])
    macros["HeldHTwoX"] = num(g.loc["H2", "mean_x"], 2)
    macros["HeldHTwoY"] = num(g.loc["H2", "mean_y"], 2)
    macros["HeldHTwoAgree"] = str(int(g.loc["H2", "agree"]))
    macros["HeldHTwoP"] = pval(g.loc["H2", "p"])
    macros["HeldHTwoPHolm"] = pval(g.loc["H2", "p_holm"])
    macros["HeldHFourRatio"] = num(g.loc["H4", "effect"])
    macros["HeldHFourWorsePct"] = f"{(g.loc['H4', 'effect'] - 1) * 100:.1f}"
    macros["HeldHFourAgree"] = str(int(g.loc["H4", "agree"]))
    macros["HeldHFourP"] = pval(g.loc["H4", "p"])
    macros["HeldHFourPHolm"] = pval(g.loc["H4", "p_holm"])
    macros["HeldNumTasks"] = str(len(HELD_OUT))
    a18 = pd.read_csv(FULL / "confirmatory_all_tasks.csv").set_index("id")
    for tag, key in [("HOne", "H1"), ("HThreeACB", "H3a-C3B-80"), ("HThreeACBNinety", "H3a-C3B-90"),
                     ("HThreeAEnsNinety", "H3a-ens-90"), ("HThreeB", "H3b-80")]:
        macros[f"All{tag}Agree"] = str(int(a18.loc[key, "agree"]))
        macros[f"All{tag}PHolm"] = pval(a18.loc[key, "p_holm"])

    full = pd.read_csv(FULL / "full_sql.csv")
    pub = {}
    for m in KEY:
        p = PILOT / "configs" / "fev_results" / f"{m}.csv"
        if p.exists():
            d = pd.read_csv(p)
            pub.update({(m, t): s for t, s in zip(d.task_name, d.SQL)})
    diffs = [abs(r.SQL_all_windows - pub[(r.forecast, r.task)]) for r in full.itertuples()
             if r.task in HELD_OUT and (r.forecast, r.task) in pub]
    macros["HeldLeaderboardMaxDiff"] = f"{max(diffs):.4f}"
    macros["HeldLeaderboardPairs"] = str(len(diffs))

    # T4 compute: only tasks on which all four foundation models ran on CUDA (one Chronos-2 held-out run was made on
    # the Mac during setup), so the comparison is on one device type.
    import json
    fms = ("chronos-3-small", "chronos-2", "timestral-209m", "chronos-3-base")
    meta = {(t, m): json.loads((PILOT / "cache" / t / f"{m}.json").read_text()) for t in HELD_OUT for m in fms}
    same = [t for t in HELD_OUT if all(meta[(t, m)]["device"] == "cuda" for m in fms)]
    secs = {m: sum(meta[(t, m)]["inference_s"] for t in same) for m in fms}
    pool = sum(secs[m] for m in fms[:3])
    macros["HeldComputeTasks"] = str(len(same))
    macros["HeldPoolMinutes"] = f"{pool / 60:.0f}"
    macros["HeldBaseMinutes"] = f"{secs['chronos-3-base'] / 60:.0f}"
    macros["HeldTimestralMinutes"] = f"{secs['timestral-209m'] / 60:.0f}"
    macros["HeldPoolOverBase"] = f"{pool / secs['chronos-3-base']:.1f}"


# ---------------------------------------------------------------------------------------------------------------
# Pre-specified exploratory analyses (ADDENDUM_PLAN.md). Read from ../pilot/results/addendum, written by the frozen
# addendum code. Until that directory exists every number is a red \tbd marker; the pilot's development output is
# never used for a number in the paper.
ADD = RES / "addendum"
TBD = r"\tbd{addendum}"
ADD_TESTS = [  # id, macro tag, short claim
    ("A1", "AOne", r"Median ensemble gains $<2\%$ over C3B"),
    ("A2-boa", "ATwoBoa", r"BOA (pool) gains $<2\%$ over C3B"),
    ("A2-qra", "ATwoQra", r"QRA-c (pool) gains $<2\%$ over C3B"),
    ("A4-C3B-90", "AFourCBNinety", r"LA-CP closer to nominal than ACI: C3B, 90\%"),
    ("A4-C3B-98", "AFourCBNinetyEight", r"LA-CP closer to nominal than ACI: C3B, 98\%"),
    ("A4-ens-90", "AFourEnsNinety", r"LA-CP closer to nominal than ACI: ensemble, 90\%"),
    ("A4-ens-98", "AFourEnsNinetyEight", r"LA-CP closer to nominal than ACI: ensemble, 98\%"),
    ("A5-C3B-80", "AFiveCB", r"LA-CP lowers hour-block error: C3B, 80\%"),
]
ADD_LABEL = {**FORECAST_LABEL, "chronos-3-base": "Chronos-3 Base", "boa_pool": "BOA (pool)", "qra_pool": "QRA-c (pool)",
             "boa_pool_c3b": "BOA (pool + C3B)", "qra_pool_c3b": "QRA-c (pool + C3B)", "gate": "Combine-or-not gate",
             "autoets": "AutoETS", "mstl": "MSTL", "lear": "LEAR (4-window ensemble)"}
PUBLISHED_CONTEXT = ["Chronos-3 (Large)", "TiRex-2", "TimesFM-2.5", "TabPFN-TS-3", "CatBoost", "TFT", "PatchTST", "DeepAR",
                     "Seasonal Naive"]
LEVEL_TAG = {0.8: "Eighty", 0.9: "Ninety", 0.98: "NinetyEight"}
METHOD_TAG = {"raw": "Raw", "aci": "Aci", "lacp": "Lacp", "agaci": "Agaci"}
METHOD_LABEL = {"raw": "Raw", "aci": "Frozen ACI", "lacp": "LA-CP", "agaci": "AgACI", "lacp-no_step": "LA-CP without level step",
                "lacp-no_two_sided": "without two-sided scores", "lacp-no_pool98": "without pooling at 98\\%",
                "lacp-no_gpd": "without Pareto tail", "lacp-no_mondrian": "without hour blocks"}
FC_TAG = {"chronos-3-base": "CB", "ens_median": "Ens"}


def _pts(x) -> str:
    return num(x * 100, 1)


def _true(v) -> bool:
    return v == "True" if isinstance(v, str) else bool(v)


def addendum_tables(macros: dict, src: Path = ADD, held: list[str] | None = None) -> None:
    """Family A, the A2/A3 decomposition, A4/A5 conformal summaries, A7 baselines, LEAR and the LA-CP ablation."""
    held = HELD_OUT if held is None else held
    fam = pd.read_csv(src / "family_a.csv").set_index("id")
    rows = []
    for tid, tag, claim in ADD_TESTS:
        r = fam.loc[tid]
        if r.kind == "nonsup":
            effect = f"{r.effect:.3f} [{r.ci_lo95:.3f}, {r.ci_hi95:.3f}]"
            macros[f"Add{tag}Ratio"] = num(r.effect)
            macros[f"Add{tag}Lo"], macros[f"Add{tag}Hi"] = num(r.ci_lo95), num(r.ci_hi95)
            macros[f"Add{tag}TostP"] = pval(r.tost_p)
            macros[f"Add{tag}GainPct"] = f"{(1 - r.effect) * 100:.1f}"
        else:
            effect = f"{_pts(r.mean_x)} vs {_pts(r.mean_y)}"
            macros[f"Add{tag}X"], macros[f"Add{tag}Y"] = _pts(r.mean_x), _pts(r.mean_y)
            macros[f"Add{tag}EpsX"], macros[f"Add{tag}EpsY"] = str(int(r.within_eps_x)), str(int(r.within_eps_y))
        holds = _true(r.holds)
        macros[f"Add{tag}Agree"], macros[f"Add{tag}N"] = str(int(r.agree)), str(int(r.n_tasks))
        macros[f"Add{tag}P"], macros[f"Add{tag}PHolm"] = pval(r.p), pval(r.p_holm)
        macros[f"Add{tag}Holds"] = "holds" if holds else "does not hold"
        rows.append([rf"\texttt{{{tid}}}", claim, str(int(r.n_tasks)), str(int(r.agree)), effect, pval(r.p), pval(r.p_holm),
                     "yes" if holds else "no"])
    held_ids = [tid for tid, _, _ in ADD_TESTS if _true(fam.loc[tid, "holds"])]
    macros["AddAHoldCount"] = str(len(held_ids))
    macros["AddAHoldList"] = ", ".join(rf"\texttt{{{t}}}" for t in held_ids) if held_ids else "none"
    table("tab_addendum_tests.tex", ["Test", "Claim", "Tasks", "Agree", "Effect", "$p$", "Holm $p$", "Holds"], rows,
          "llrrcrrc", "Family A: pre-specified exploratory tests on the held-out tasks (exact Wilcoxon signed-rank tests, "
          "Holm correction across the eight). Effect: for A1 and A2, the geometric-mean SQL ratio to Chronos-3 Base over "
          "evaluated windows with a 95\\% bootstrap interval over tasks; for A4 and A5, the mean coverage error of LA-CP "
          "against the frozen ACI in percentage points. Agree: tasks whose signed difference lies on the predicted side.",
          "tab:addendum-tests", size=r"\footnotesize")

    # A2 decomposition, A2 bound and A3 gate, per held-out task
    dec = pd.read_csv(src / "decomp.csv").set_index("task").loc[held]
    bnd = pd.read_csv(src / "bound.csv").set_index("task").loc[held]
    gate = pd.read_csv(src / "gate.csv").set_index("task").loc[held]
    rows = [[tex(t), num(r.SQL_C3B), num(r.G), num(r.D), f"{r.D_rel * 100:.1f}", num(r.ratio_mean_C3B),
             num(bnd.loc[t, "predicted_ratio"]), f"{gate.loc[t, 'share_combined'] * 100:.0f}"] for t, r in dec.iterrows()]
    table("tab_addendum_decomp.tex", ["Task", "SQL C3B", "$G$", "$D$", "$D$/SQL (\\%)", "Avg./C3B", "Predicted",
                                      "Gate combines (\\%)"], rows, "lrrrrrrr",
          "Why the pool does not pay: exact decomposition of the quantile average's SQL into the accuracy gap $G$ (mean "
          "member SQL minus that of Chronos-3 Base) and the disagreement term $D$, so that "
          "$\\mathrm{SQL}_{\\text{avg}}-\\mathrm{SQL}_{\\text{C3B}}=G-D$. Avg./C3B: realised SQL ratio of the quantile "
          "average; Predicted: the ex-ante ratio from earlier windows' error covariance; Gate combines: share of windows on "
          "which the combine-or-not gate chose the quantile average. All over evaluated windows.",
          "tab:addendum-decomp", size=r"\footnotesize")
    macros["AddDRelMin"], macros["AddDRelMax"] = f"{dec.D_rel.min() * 100:.1f}", f"{dec.D_rel.max() * 100:.1f}"
    macros["AddDRelMedian"] = f"{dec.D_rel.median() * 100:.1f}"
    macros["AddGRelMedian"] = f"{(dec.G / dec.SQL_C3B).median() * 100:.1f}"
    macros["AddGRelMin"], macros["AddGRelMax"] = (f"{(dec.G / dec.SQL_C3B).min() * 100:.0f}",
                                                  f"{(dec.G / dec.SQL_C3B).max() * 100:.0f}")
    macros["AddDLtGTasks"] = str(int((dec.D < dec.G).sum()))
    macros["AddMeanWinTasks"] = str(int((dec.ratio_mean_C3B < 1).sum()))
    macros["AddCMedNegTasks"] = str(int((dec.C_median < 0).sum()))
    macros["AddIdentityGapMax"] = f"{dec.check_identity_gap.abs().max():.1e}"
    both = pd.concat([bnd.predicted_ratio, dec.ratio_mean_C3B], axis=1)
    macros["AddBoundSpearman"] = num(both.corr(method="spearman").iloc[0, 1], 2)
    macros["AddBoundSameSide"] = str(int(((both.predicted_ratio < 1) == (both.ratio_mean_C3B < 1)).sum()))
    macros["AddRhoPastMedian"] = num(bnd.mean_rho_past.median(), 2)
    macros["AddGateRatio"] = num(gmean_ratio(gate.SQL_gate.values, dec.SQL_C3B.values))
    macros["AddGateShareMean"] = f"{gate.share_combined.mean() * 100:.0f}"
    macros["AddGateRegretMean"] = f"{gate.regret_rel.mean() * 100:.1f}"
    macros["AddGateOracleEns"] = str(int((gate.oracle_choice != "chronos-3-base").sum()))
    crps = pd.read_csv(src / "crps.csv").set_index("task").loc[held]
    macros["AddPoolDRelMedian"] = f"{(crps.crps_disagreement / crps.crps_reference).median() * 100:.1f}"

    # A4/A5 conformal summaries, mean over held-out tasks
    conf = pd.read_csv(src / "conformal.csv")
    conf = conf[conf.task.isin(held)]
    for (fc, method, level), g in conf.groupby(["forecast", "method", "level"]):
        if fc not in FC_TAG or method not in METHOD_TAG:
            continue
        base = f"{FC_TAG[fc]}{METHOD_TAG[method]}{LEVEL_TAG[round(level, 2)]}"
        macros[f"AddLong{base}"] = _pts(g.long_err.mean())
        macros[f"AddBlock{base}"] = _pts(g[g.sub_daily].block_err.mean())
        macros[f"AddTailLo{base}"] = _pts(g.miss_lo_err.mean())
        macros[f"AddTailHi{base}"] = _pts(g.miss_hi_err.mean())
        macros[f"AddMissLo{base}"] = _pts(g.miss_lo.mean())
        macros[f"AddMissHi{base}"] = _pts(g.miss_hi.mean())
    piv = conf.pivot_table(index=["forecast", "method", "task"], columns="level", values=["long_err", "block_err", "msis"])

    def cell(fc, method, what, level, sub=False):
        s = piv.loc[(fc, method)][(what, level)]
        if sub:
            s = s[conf.query("forecast == @fc and method == @method and level == @level").set_index("task").sub_daily]
        return s

    rows = []
    for fc in ("chronos-3-base", "ens_median"):
        rows.append([rf"\multicolumn{{7}}{{l}}{{\textit{{{ADD_LABEL[fc]}}}}}"])
        for method in ("raw", "aci", "lacp", "agaci"):
            msis = [num(gmean_ratio(cell(fc, method, "msis", lv).values, cell(fc, "aci", "msis", lv).values)) for lv in (0.9, 0.98)]
            rows.append([METHOD_LABEL[method]] + [_pts(cell(fc, method, "long_err", lv).mean()) for lv in (0.8, 0.9, 0.98)]
                        + [_pts(cell(fc, method, "block_err", 0.8, sub=True).mean())] + msis)
        for lv in (0.9, 0.98):
            macros[f"AddMsis{FC_TAG[fc]}Lacp{LEVEL_TAG[lv]}"] = num(gmean_ratio(cell(fc, "lacp", "msis", lv).values,
                                                                              cell(fc, "aci", "msis", lv).values))
    table("tab_addendum_conformal.tex", ["Method", "80\\%", "90\\%", "98\\%", "Hour block, 80\\%", "MSIS/ACI, 90\\%",
                                         "MSIS/ACI, 98\\%"], rows, "lrrrrrr",
          "Conformal layers on the held-out tasks: mean absolute long-horizon coverage error at each level and mean "
          "absolute hour-block coverage error at 80\\% on the sub-daily tasks (percentage points), and the geometric-mean "
          "ratio of the scaled interval score to that of the frozen ACI (below 1 is better).",
          "tab:addendum-conformal", size=r"\footnotesize")

    rows = []
    for fc in ("chronos-3-base", "ens_median"):
        rows.append([rf"\multicolumn{{5}}{{l}}{{\textit{{{ADD_LABEL[fc]}}}}}"])
        for method in ("lacp", "lacp-no_step", "lacp-no_two_sided", "lacp-no_pool98", "lacp-no_gpd", "lacp-no_mondrian", "agaci"):
            rows.append([METHOD_LABEL[method], _pts(cell(fc, method, "long_err", 0.9).mean()),
                         _pts(cell(fc, method, "long_err", 0.98).mean()), _pts(cell(fc, method, "block_err", 0.8, sub=True).mean()),
                         num(gmean_ratio(cell(fc, method, "msis", 0.98).values, cell(fc, "lacp", "msis", 0.98).values))])
    table("tab_addendum_ablation.tex", ["Variant", "90\\%", "98\\%", "Hour block, 80\\%", "MSIS/LA-CP, 98\\%"], rows, "lrrrr",
          "LA-CP with each component removed in turn, and AgACI, on the held-out tasks: mean absolute long-horizon "
          "coverage error, mean absolute hour-block error at 80\\% on the sub-daily tasks (percentage points), and the "
          "geometric-mean ratio of the 98\\% interval score to that of the full LA-CP.", "tab:addendum-ablation",
          size=r"\footnotesize")

    ch = pd.read_csv(src / "christoffersen.csv")
    ch = ch[ch.task.isin(held) & (ch.forecast == "chronos-3-base")]
    for method in ("raw", "aci", "lacp"):
        macros[f"AddChristReject{METHOD_TAG[method]}"] = str(int((ch[ch.method == method].p_ind < 0.05).sum()))
    macros["AddChristN"] = str(ch.task.nunique())

    # A7 baselines (all windows) and A8 combiners (evaluated windows)
    a7 = pd.read_csv(src / "a7.csv")
    sql_all = a7.pivot_table(index="forecast", columns="task", values="SQL_all")
    pub = pd.read_csv(src / "published_sql.csv").set_index("task_name").T
    all_tasks = [t for t in ALL_TASKS if t in sql_all.columns]

    def ratio_row(label, s, ref, key=None):
        h = [t for t in held if t in s.index and np.isfinite(s[t])]
        a = [t for t in all_tasks if t in s.index and np.isfinite(s[t])]
        rh, ra = gmean_ratio(s[h].values, ref[h].values), gmean_ratio(s[a].values, ref[a].values)
        better = int(np.sum(s[h].values < ref[h].values))
        if key:
            macros[f"Add{key}Ratio"], macros[f"Add{key}Tasks"] = num(rh), str(len(h))
            macros[f"Add{key}Better"], macros[f"Add{key}RatioAll"] = str(better), num(ra)
        is_ref = s is ref or s.equals(ref)
        return [label, num(rh), str(len(h)), "--" if is_ref else f"{better}/{len(h)}", num(ra), str(len(a))]

    ref = sql_all.loc["chronos-3-base"]
    rows = [[r"\multicolumn{6}{l}{\textit{Run here, all windows}}"]]
    for f, key in [("chronos-3-base", None), ("chronos-3-small", None), ("ens_median", None), ("lightgbm-q", None),
                   ("autoets", "AutoETS"), ("mstl", "MSTL")]:
        rows.append(ratio_row(ADD_LABEL[f], sql_all.loc[f], ref, key))
    rows.append([r"\multicolumn{6}{l}{\textit{Published fev-bench scores, all windows}}"])
    pref = pub.loc["Chronos-3 (Base)"]
    for m in PUBLISHED_CONTEXT:
        if m in pub.index:
            rows.append(ratio_row(m, pub.loc[m], pref, "Pub" + "".join(c for c in m if c.isalpha())))
    sq = pd.read_csv(src / "sql.csv").pivot_table(index="forecast", columns="task", values="SQL")
    rows.append([r"\multicolumn{6}{l}{\textit{Online combiners, evaluated windows only}}"])
    sref = sq.loc["chronos-3-base"]
    for f, key in [("ens_median", "EvalMedian"), ("ens_mean", "EvalMean"), ("boa_pool", "BoaPool"), ("qra_pool", "QraPool"),
                   ("boa_pool_c3b", "BoaPoolCB"), ("qra_pool_c3b", "QraPoolCB"), ("gate", "Gate")]:
        rows.append(ratio_row(ADD_LABEL[f], sq.loc[f], sref, key))
    # descriptive: a single diverged AutoETS task dominates its geometric mean, so name it and give the rest
    ae = (sql_all.loc["autoets"] / ref)[[t for t in held if t in sql_all.columns]].dropna()
    worst = ae.idxmax()
    macros["AddAutoETSWorstTask"] = r"\texttt{" + worst.replace("_", r"\_") + "}"
    macros["AddAutoETSWorstRatio"] = f"{ae[worst]:,.0f}"
    macros["AddAutoETSWorstSQL"] = f"{sql_all.loc['autoets', worst]:,.0f}"
    macros["AddAutoETSWorstRefSQL"] = num(ref[worst], 2)
    macros["AddAutoETSRatioRest"] = num(float(np.exp(np.log(ae.drop(worst)).mean())))
    macros["AddAutoETSRatioMedian"] = num(float(ae.median()))
    diverged = (f" AutoETS's ratio is dominated by {macros['AddAutoETSWorstTask']}, where its forecasts diverged "
                f"(ratio {macros['AddAutoETSWorstRatio']}); without that task it is {macros['AddAutoETSRatioRest']}."
                if ae[worst] > 100 else "")
    table("tab_addendum_baselines.tex", ["Forecast", "Ratio, held-out", "Tasks", "Better than C3B", "Ratio, all", "Tasks"],
          rows, "lrrrrr", "Baselines and online combiners: SQL relative to Chronos-3 Base (geometric mean over tasks of "
          "the ratio; below 1 is better). The first two blocks use all windows, the combiners only the windows after "
          "their burn-in. AutoETS runs only on tasks with a daily period of at most 24 steps." + diverged +
          " Published rows are fev-bench's per-task scores as submitted, shown as context; fev-bench's own aggregates "
          "replace scores on flagged model--task pairs with those of Chronos-Bolt (Base) \\citep{shchur2025fevbench}. "
          "TimesFM-2.5 is flagged as trained on four of the tasks (\\cref{tab:addendum-leakage}).", "tab:addendum-baselines", size=r"\footnotesize")
    st = a7[a7.forecast == "autoets"].set_index("task")
    st_h = st.loc[[t for t in held if t in st.index]]
    macros["AddAutoETSNonseasonalTasks"] = str(int((st_h.nonseasonal_share >= 0.5).sum()))
    macros["AddAutoETSNonseasonalMedian"] = f"{st_h.nonseasonal_share.median() * 100:.0f}"
    stat = a7[a7.forecast.isin(["autoets", "mstl"])]
    macros["AddStatFallbacks"] = str(int(stat.fallbacks.fillna(0).sum()))
    macros["AddStatSeriesWindows"] = str(int(stat.series_windows.fillna(0).sum()))
    macros["AddStatImputedTasks"] = str(int((stat.groupby("task").imputed.max().fillna(0) > 0).sum()))

    # LEAR on the five price tasks (all held-out except epf_de and epf_np)
    lear = pd.read_csv(src / "a7_lear.csv")
    price = [t for t in ALL_TASKS if t.startswith("epf_") and t in set(lear.task)]
    m = a7.pivot_table(index="forecast", columns="task", values="MASE_all")
    se = a7.pivot_table(index="forecast", columns="task", values="SQL_eval")
    le = lear[lear.forecast == "lear"].set_index("task")
    long = lear[lear.forecast.isin(["lear-1092", "lear-1456"])]
    truth = lear[lear.forecast.str.startswith("truth")].set_index("task")
    rows = []
    for t in price:
        lw = long[long.task == t].mean_abs_diff
        rows.append([tex(t), num(m.loc["lear", t]), num(le.loc[t, "MASE_published"]), num(m.loc["chronos-3-base", t]),
                     num(se.loc["lear", t]), num(se.loc["chronos-3-base", t]), num(lw.max(), 3),
                     "yes" if t in PILOT_TASKS else "no"])
    table("tab_addendum_lear.tex", ["Task", "LEAR", "LEAR, published", "C3B", "LEAR", "C3B", "Agreement", "Pilot"], rows,
          "lrrrrrrc", "LEAR on the five price tasks. Columns 2--4: MASE over all windows of our LEAR ensemble, of the "
          "forecasts published with epftoolbox for the same days, and of Chronos-3 Base. Columns 5--6: SQL over evaluated "
          "windows, with split-conformal quantiles for LEAR. Agreement: the larger mean absolute difference (EUR/MWh, "
          "USD/MWh for PJM) between our and the published 1,092- and 1,456-day forecasts.", "tab:addendum-lear",
          size=r"\footnotesize")
    macros["AddLearMASERatio"] = num(gmean_ratio(m.loc["lear", price].values, m.loc["chronos-3-base", price].values))
    macros["AddLearPubMASERatio"] = num(gmean_ratio(le.loc[price, "MASE_published"].values, m.loc["chronos-3-base", price].values))
    macros["AddLearBetterTasks"] = str(int(np.sum(m.loc["lear", price].values < m.loc["chronos-3-base", price].values)))
    macros["AddLearPubBetterTasks"] = str(int(np.sum(le.loc[price, "MASE_published"].values
                                                     < m.loc["chronos-3-base", price].values)))
    macros["AddLearSQLRatio"] = num(gmean_ratio(se.loc["lear", price].values, se.loc["chronos-3-base", price].values))
    macros["AddLearLongDiffMax"] = num(long.mean_abs_diff.max(), 3)
    macros["AddLearOursVsPub"] = num(gmean_ratio(m.loc["lear", price].values, le.loc[price, "MASE_published"].values))
    macros["AddLearTruthMaxDiff"] = num(truth.max_abs_diff.max(), 3)
    macros["AddLearNumTasks"] = str(len(price))

    # A8 decision value: per-level loss relative to Chronos-3 Base, geometric mean over held-out tasks
    lv = pd.read_csv(src / "levels.csv")
    lv = lv[lv.task.isin(held)].pivot_table(index=["forecast", "level"], columns="task", values="loss")
    for f, key in [("ens_median", "Median"), ("boa_pool_c3b", "BoaPoolCB"), ("chronos-3-small", "Small")]:
        for q, qt in [(0.1, "Ten"), (0.5, "Fifty"), (0.9, "Ninety")]:
            macros[f"AddLevel{key}{qt}"] = num(gmean_ratio(lv.loc[(f, q)].values, lv.loc[("chronos-3-base", q)].values))
    rel = {f: [gmean_ratio(lv.loc[(f, q)].values, lv.loc[("chronos-3-base", q)].values) for q in sorted(set(lv.index.get_level_values(1)))]
           for f in ("ens_median", "boa_pool_c3b")}
    macros["AddLevelMedianBelowOne"] = str(int(np.sum(np.array(rel["ens_median"]) < 1)))
    macros["AddLevelBoaBelowOne"] = str(int(np.sum(np.array(rel["boa_pool_c3b"]) < 1)))

    # A8 Murphy diagrams (Ehm et al. 2016): on how many held-out tasks one forecast's elementary-score curve lies
    # below the other's everywhere on the theta grid, and on what share of the grid the challenger is lower
    mu = pd.read_csv(src / "murphy.csv")
    mu = mu[mu.task.isin(held)].pivot_table(index=["task", "tau", "theta"], columns="forecast", values="score").reset_index()
    for f, key in [("ens_median", "Median"), ("boa_pool_c3b", "BoaPoolCB")]:
        for q, qt in [(0.1, "Ten"), (0.5, "Fifty"), (0.9, "Ninety")]:
            shares, dom_c3b, dom_f = [], 0, 0
            for _, gq in mu[mu.tau == q].groupby("task"):
                diff = gq[f] - gq["chronos-3-base"]
                tol = 1e-9 * gq["chronos-3-base"].abs().max()
                lower, higher = float((diff < -tol).mean()), float((diff > tol).mean())
                shares.append(lower)
                dom_c3b += lower == 0
                dom_f += higher == 0
            macros[f"AddMurphy{key}Share{qt}"] = f"{np.median(shares) * 100:.0f}"
            macros[f"AddMurphy{key}Cross{qt}"] = str(len(shares) - dom_c3b - dom_f)
            macros[f"AddMurphy{key}DomCB{qt}"] = str(dom_c3b)
            macros[f"AddMurphy{key}Dom{qt}"] = str(dom_f)
        macros["AddMurphyTasks"] = str(mu.task.nunique())

    # C8 as pre-specified: gap between the mean hour-block error and the mean long-horizon marginal error at 80%,
    # on the held-out sub-daily tasks (percentage points)
    cf = pd.read_csv(src / "conformal.csv")
    cf = cf[cf.task.isin(held) & cf.sub_daily & (cf.level == 0.8)]
    for f, fk in [("chronos-3-base", "CB"), ("ens_median", "Ens")]:
        for meth, mk in [("raw", "Raw"), ("aci", "Aci"), ("lacp", "Lacp")]:
            d = cf[(cf.forecast == f) & (cf.method == meth)]
            macros[f"AddGap{fk}{mk}Eighty"] = num((d.block_err.mean() - d.long_err.mean()) * 100, 1)
            macros[f"AddGapLong{fk}{mk}Eighty"] = num(d.long_err.mean() * 100, 1)

    # A3, descriptive: how much of the gate's geometric-mean gain comes from its single best task
    gr = (sq.loc["gate"] / sq.loc["chronos-3-base"])[[t for t in held if t in sq.columns]]
    best = gr.idxmin()
    macros["AddGateBestTask"] = r"\texttt{" + best.replace("_", r"\_") + "}"
    macros["AddGateBestRatio"] = num(float(gr[best]))
    macros["AddGateRatioRest"] = num(float(np.exp(np.log(gr.drop(best)).mean())))
    macros["AddStatus"] = "done"


# A6 leakage audit, compiled by hand on 17 Dec 2026 from the developers' own documents (not from the addendum run):
# - Chronos-3: Hugging Face cards of amazon/chronos-3-small and -base, README and TRAINING_DATA.md ("Benchmark
#   decontamination": every fev-bench evaluation series removed, train and test portions, matched by values).
# - Chronos-2: technical report (arXiv 2510.15821), Sec. 5.1 ("None of these datasets or tasks were seen by Chronos-2
#   during training"); card lists a subset of Chronos Datasets and of GIFT-Eval Pretrain plus synthetic data.
# - Timestral-209M: technical report (arXiv 2610.37585), Sec. 4.1 (pretrained exclusively on synthetic data;
#   post-trained on a mixture of real and synthetic data, real sources not named; no exclusion statement); GitHub README
#   ("evaluated zero-shot" on fev-bench); the Hugging Face card has no training-data section.
LEAKAGE = [  # model key, status, developer's statement, where
    ("chronos-3-small", "Excluded", "every fev-bench evaluation series removed, train and test portions, matched by values",
     "model card"),
    ("chronos-2", "Excluded", "none of the fev-bench datasets or tasks seen in training", "report, Sec.~5.1"),
    ("timestral-209m", "Not documented", "synthetic pretraining; post-training on real data whose sources are not named",
     "report, Sec.~4.1"),
    ("chronos-3-base", "Excluded", "as Chronos-3 Small", "model card"),
]
# Subsets of Salesforce/GiftEvalPretrain (listed from the Hugging Face API on 17 Dec 2026) named after the source
# datasets of study tasks. Chronos-3 lists this corpus among its sources; Chronos-2 used a subset of it.
GIFT_PRETRAIN_SOURCES = {"proenfo_gfc12": "gfc12_load", "proenfo_gfc14": "gfc14_load", "proenfo_gfc17": "gfc17_load",
                         "kdd_cup_2022_10T": "kdd2022", "kdd_cup_2022_30T": "kdd2022", "kdd_cup_2022_1D": "kdd2022"}


def leakage_table(macros: dict) -> None:
    """A6: what each developer states about training on the study's tasks, and fev-bench's self-reported flags."""
    def flags(m):
        d = pd.read_csv(PILOT / "configs" / "fev_results" / f"{m}.csv")
        d = d[d.task_name.isin(ALL_TASKS)]
        return set(d.task_name[d.trained_on_this_dataset.astype(str) == "True"]), d.task_name.nunique()

    rows, pool_flagged, pairs = [], 0, 0
    for m, status, statement, where in LEAKAGE:
        flagged, n = flags(m)
        pool_flagged += len(flagged)
        pairs += n
        rows.append([KEY[m], status, statement, where, f"{len(flagged)}/{n}"])
    table("tab_addendum_leakage.tex", ["Model", "Status", "Developer's statement", "Source", "Flagged"], rows,
          "ll>{\\raggedright\\arraybackslash}p{4.3cm}lr", "Leakage audit (A6): what each developer states about training on the study's 18 tasks, and "
          "fev-bench's flags, which submitters report for each model and task (Flagged: tasks marked as trained on). The status "
          "is the same for every task of a model. Statements are the developers' own and were not checked.",
          "tab:addendum-leakage", size=r"\footnotesize")
    macros["AddLeakPoolFlagged"], macros["AddLeakPairs"] = str(pool_flagged), str(pairs)
    macros["AddLeakCorpusTasks"] = str(len(GIFT_PRETRAIN_SOURCES))
    macros["AddLeakCorpusHeldOut"] = str(len([t for t in GIFT_PRETRAIN_SOURCES if t in HELD_OUT]))
    tfm, _ = flags("timesfm-2_5")
    macros["AddLeakTimesFMFlagged"] = str(len(tfm))
    macros["AddLeakTimesFMCorpus"] = str(len(tfm & set(GIFT_PRETRAIN_SOURCES)))
    macros["AddLeakTimesFMTasks"] = ", ".join(rf"\texttt{{{tex(t)}}}" for t in sorted(tfm))


POSTHOC = RES / "posthoc_phase"
REGIME_LABEL = {"approximation": "approx.", "estimation": "estim.", "combinable": "comb."}


def _regime(a: float, e: float) -> str:
    return "approximation" if a >= 0 else ("estimation" if a + e >= 0 else "combinable")


def _both(boa, qra, total: int) -> str:
    """'11 of 12 tasks for both combiners' or '11 (BOA) and 10 (QRA-c) of 12 tasks'."""
    return (f"{boa} of {total} tasks for both combiners" if boa == qra
            else f"{boa} (BOA) and {qra} (QRA-c) of {total} tasks")


def theory_tables(macros: dict) -> None:
    """Post-hoc phase-condition analysis (pilot/posthoc/PHASE_PLAN.md), computed by pilot/posthoc/phase.py from the
    cached forecasts and the frozen addendum output. Descriptive only; never part of the decision rule."""
    from scipy.stats import spearmanr

    path = POSTHOC / "tasks.csv"
    if not path.exists():
        macros["ThStatus"] = r"\tbd{post-hoc analysis not run}"
        return
    macros["ThStatus"] = "post hoc"
    d = pd.read_csv(path, index_col=0)
    mem = pd.read_csv(POSTHOC / "members.csv")
    for fam in ("lp", "q"):
        d[f"{fam}_A"] = d[f"{fam}_jstar"] / d[f"{fam}_c0"] - 1
        d[f"{fam}_E"] = d[f"{fam}_excess"] / d[f"{fam}_c0"]
        d[f"{fam}_Eo"] = d[f"{fam}_excess_oob"] / d[f"{fam}_c0"]
        d[f"{fam}_reg_in"] = [_regime(a, e) for a, e in zip(d[f"{fam}_A"], d[f"{fam}_E"])]
        d[f"{fam}_reg_oob"] = [_regime(a, e) for a, e in zip(d[f"{fam}_A"], d[f"{fam}_Eo"])]
    lose = {c: d[f"{c}_ratio"] > 1 for c in ("boa", "qra")}
    h = d.loc[HELD_OUT]
    n = len(h)
    pct = lambda x, k=1: f"{100 * x:.{k}f}".replace("-", "$-$")  # noqa: E731

    def acc(sub, col_pred) -> dict:
        return {c: int((col_pred.loc[sub.index] == lose[c].loc[sub.index]).sum()) for c in ("boa", "qra")}

    for fam, pre in (("lp", "Th"), ("q", "ThQ")):
        for kind in ("in", "oob"):
            reg = h[f"{fam}_reg_{kind}"].value_counts()
            tag = "" if kind == "oob" else "In"
            macros[f"{pre}ApproxN"] = str(int(reg.get("approximation", 0)))
            macros[f"{pre}EstN{tag}"] = str(int(reg.get("estimation", 0)))
            macros[f"{pre}CombN{tag}"] = str(int(reg.get("combinable", 0)))
            pred = d[f"{fam}_reg_{kind}"] != "combinable"
            a = acc(h, pred)
            macros[f"{pre}Acc{tag or 'Oob'}Text"] = _both(a["boa"], a["qra"], n)
            a18 = acc(d, pred)
            macros[f"{pre}Acc{tag or 'Oob'}AllText"] = _both(a18["boa"], a18["qra"], len(d))
            ecol = f"{fam}_E" if kind == "in" else f"{fam}_Eo"
            rho = {c: spearmanr(h[f"{fam}_A"] + h[ecol], h[f"{c}_ratio"]).statistic for c in ("boa", "qra")}
            macros[f"{pre}Rho{tag or 'Oob'}Text"] = f"{rho['boa']:.2f} (BOA) and {rho['qra']:.2f} (QRA-c)"
        hind = acc(h, d[f"{fam}_A"] >= 0)
        macros[f"{pre}HindAccText"] = _both(hind["boa"], hind["qra"], n)
        macros[f"{pre}EMed"] = pct(h[f"{fam}_E"].median())
        macros[f"{pre}EoobMed"] = pct(h[f"{fam}_Eo"].median())
        macros[f"{pre}NegApproxN"] = str(int((h[f"{fam}_A"] < 0).sum()))
        macros[f"{pre}GainMedNeg"] = pct(-h.loc[h[f"{fam}_A"] < 0, f"{fam}_A"].median())
        macros[f"{pre}EoobMedNeg"] = pct(h.loc[h[f"{fam}_A"] < 0, f"{fam}_Eo"].median())
    macros["ThApproxMin"] = pct(h["lp_A"].min())
    macros["ThApproxMax"] = pct(h["lp_A"].max())
    macros["ThLoseText"] = _both(int(lose["boa"][HELD_OUT].sum()), int(lose["qra"][HELD_OUT].sum()), n) \
        .replace("tasks for both combiners", "tasks, for both combiners")
    macros["ThLoseN"] = str(int(lose["boa"][HELD_OUT].sum()))
    macros["ThLoseAllN"] = str(int(lose["boa"].sum()))
    macros["ThKRange"] = f"{int(h['k'].min())}--{int(h['k'].max())}"
    # closure in the combiners' own units (P5)
    macros["ThQJstarRatio"] = num(gmean_ratio(h["q_jstar"].values, h["q_c0"].values))
    macros["ThQPredRatio"] = num(gmean_ratio((h["q_jstar"] + h["q_excess"]).values, h["q_c0"].values))
    macros["ThQPredOobRatio"] = num(gmean_ratio((h["q_jstar"] + h["q_excess_oob"]).values, h["q_c0"].values))
    macros["ThQQraRatio"] = num(gmean_ratio(h["q_qra_recomputed"].values, h["q_c0"].values))
    macros["ThBoaRatio"] = num(gmean_ratio(h["sql_boa_pool"].values, h["sql_chronos-3-base"].values))
    macros["ThQraSqlRatio"] = num(gmean_ratio(h["sql_qra_pool"].values, h["sql_chronos-3-base"].values))
    unit = (d["q_qra_recomputed"] / d["q_c0"]) / d["qra_ratio"]
    macros["ThUnitMaxPct"] = pct(float((unit - 1).abs().max()), 2)
    # P3 gap-distance certificate
    cert = [t for t in HELD_OUT if bool(d.loc[t, "certified"])]
    macros["ThCertN"] = str(len(cert))
    macros["ThCertTasks"] = " and ".join(short(t) for t in cert) if cert else "none"
    mh = mem[mem.task.isin(HELD_OUT)]
    macros["ThMemBelowN"] = str(int((mh.gap_rel < mh.dist_rel).sum()))
    macros["ThMemN"] = str(len(mh))
    # P6 split half
    sp_pred, sp_lose = h["p6_pred_rel"] >= 1, h["p6_qra_ratio_b"] > 1
    macros["ThSplitAcc"] = str(int((sp_pred == sp_lose).sum()))
    macros["ThSplitLose"] = str(int(sp_lose.sum()))
    macros["ThSplitRho"] = f"{spearmanr(h['p6_pred_rel'], h['p6_qra_ratio_b']).statistic:.2f}"
    macros["ThSplitNa"] = f"{int(h['p6_n_a'].min())}--{int(h['p6_n_a'].max())}"
    m, e = f"{float(((d['q_jstar'] - d['q_jstar_fine']) / d['q_c0']).max()):.0e}".split("e")
    macros["ThGridErr"] = rf"${int(m)}\times10^{{{int(e)}}}$"
    # per-task table
    rows = []
    for block, tasks in (("Held-out tasks", HELD_OUT), ("Pilot tasks", PILOT_TASKS)):
        rows.append([rf"\multicolumn{{10}}{{l}}{{\emph{{{block}}}}}"] + [])
        for t in tasks:
            r = d.loc[t]
            miss = (r["lp_reg_oob"] != "combinable") != bool(lose["boa"][t])
            rows.append([short(t) + (r"$^\dagger$" if miss else ""), str(int(r["k"])), pct(r["lp_A"]), pct(r["lp_E"]),
                         pct(r["lp_Eo"]), pct(r["q_A"]), pct(r["q_Eo"]), REGIME_LABEL[r["lp_reg_oob"]],
                         num(r["boa_ratio"]), num(r["qra_ratio"])])
    table("tab_theory.tex",
          ["Task", "$k$", "$A$", "$E$", r"$E^{\mathrm{oob}}$", "$A_{q}$", r"$E_{q}^{\mathrm{oob}}$", "Regime",
           "BOA", "QRA-c"],
          rows, "lrrrrrrlrr",
          "Post-hoc approximation--estimation account, by task. $A=J^*/c_0-1$ is the approximation term and $E$ "
          "the estimation term, both in \\% of Chronos-3 Base's loss $c_0$, for the linear pool in CRPS ($A$, $E$, "
          r"$E^{\mathrm{oob}}$) and for the per-level quantile average in pinball loss ($A_q$, $E_q^{\mathrm{oob}}$). "
          "$E$ is the in-sample bootstrap estimate and $E^{\\mathrm{oob}}$ the out-of-bag one, for weights learned "
          "from $k$ windows. Regime: approximation-limited ($A\\ge0$), estimation-limited ($A<0\\le A+E^{\\mathrm{oob}}$) "
          "or combinable, for the linear pool. BOA and QRA-c: realised SQL relative to Chronos-3 Base (frozen addendum "
          "run). $^\\dagger$ regime and BOA outcome disagree.",
          "tab:theory")


def addendum_or_tbd(macros: dict) -> None:
    """Fill the addendum macros and tables from the frozen run, or with \\tbd markers while it is pending."""
    global OUT
    if (ADD / "family_a.csv").exists():
        addendum_tables(macros)
        return
    import tempfile
    keys: dict[str, str] = {}
    real_out = OUT
    with tempfile.TemporaryDirectory() as tmp:  # names only: the pilot output gives the macro and table names
        OUT = Path(tmp)
        try:
            addendum_tables(keys, RES / "addendum_pilot", PILOT_TASKS)
            names = [p.name for p in OUT.glob("tab_addendum_*.tex")]
        finally:
            OUT = real_out
    macros.update({k: TBD for k in keys})
    macros["AddStatus"] = "pending"
    for name in names:
        label = "tab:" + name[4:-4].replace("_", "-")
        (OUT / name).write_text("\n".join([r"\begin{table}[t]", r"\centering", r"\small",
                                           rf"\caption{{\tbd{{Filled from the frozen addendum run.}}}}", rf"\label{{{label}}}",
                                           r"\end{table}", ""]))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    macros: dict[str, str] = {}
    tasks_table(macros)
    models_table(macros)
    pilot_sql_table(macros)
    tests_tables(macros)
    coverage_table()
    compute_table(macros)
    heldout_tables(macros)
    addendum_or_tbd(macros)
    leakage_table(macros)
    theory_tables(macros)
    lines = ["% Generated by make_tables.py; do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (OUT / "macros.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(list(OUT.glob('*.tex')))} files to {OUT}; confirmatory: {macros['ConfirmStatus']}; "
          f"addendum: {macros['AddStatus']}")


if __name__ == "__main__":
    main()
