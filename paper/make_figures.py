"""Draw the paper's figures from the pilot's result files.

    ../pilot/.venv/bin/python make_figures.py

Writes figures/coverage_horizon_pilot.pdf from ../pilot/results, and figures/coverage_horizon_heldout.pdf from
../pilot/results/full18 when that exists (held-out tasks only). From ../pilot/results/addendum, when the frozen
addendum run exists, figures/addendum_decomposition.pdf (A2) and figures/addendum_blocks.pdf (A5). From
../pilot/results/posthoc_phase (pilot/posthoc/phase.py), the post-hoc figures/theory_phase.pdf.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "pilot" / "results"
OUT = HERE / "figures"
PILOT_TASKS = ["entsoe_1H", "epf_de", "epf_np", "proenfo_gfc14", "solar_with_weather_1H", "kdd_cup_2022_1D"]

# Categorical slots 1 and 2 of the reference palette (validated on light surfaces). Colour follows the model;
# line style follows the method, so identity never rests on colour alone.
MODELS = [("chronos-3-base", "Chronos-3 Base", "#257de0"), ("ens_median", "Median ensemble", "#f47230")]
METHODS = [("raw", "raw", (0, (4, 2))), ("aci", "ACI", "solid")]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
BINS = 6  # relative-horizon bins; the last two make up the long-horizon third


def coverage_error_by_bin(cov_h: pd.DataFrame, tasks: list[str], level: float) -> pd.DataFrame:
    """Mean over tasks of |coverage - level| in equal bins of relative horizon position, per forecast and method."""
    d = cov_h[cov_h.task.isin(tasks) & np.isclose(cov_h.coverage, level)].copy()
    horizon = d.groupby("task").h.transform("max")
    d["bin"] = np.minimum(((d.h - 0.5) / horizon * BINS).astype(int), BINS - 1)
    per_task = d.groupby(["forecast", "method", "task", "bin"])["cov"].mean().reset_index()
    per_task["err"] = (per_task["cov"] - level).abs()
    return per_task.groupby(["forecast", "method", "bin"]).err.mean().reset_index()


def draw(cov_h: pd.DataFrame, tasks: list[str], path: Path, title: str) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT})
    levels = (0.8, 0.9)
    fig, axes = plt.subplots(1, len(levels), figsize=(6.6, 2.7), sharey=True)
    x = (np.arange(BINS) + 0.5) / BINS
    for ax, level in zip(axes, levels):
        err = coverage_error_by_bin(cov_h, tasks, level)
        ax.axvspan(2 / 3, 1, color="#f2f2f2", zorder=0, lw=0)
        ax.text(5 / 6, 0.03, "long horizon", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.5, color=MUTED)
        for key, label, color in MODELS:
            for method, mlabel, style in METHODS:
                y = err[(err.forecast == key) & (err.method == method)].sort_values("bin").err.to_numpy() * 100
                ax.plot(x, y, color=color, ls=style, lw=1.6, marker="o", ms=3.2,
                        markeredgecolor="white", markeredgewidth=0.6, label=f"{label}, {mlabel}", zorder=3)
        ax.set_title(f"{int(level * 100)}% interval", fontsize=9, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
        ax.set_xlabel("Position in the forecast horizon")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Coverage error (pp)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, handlelength=2.6,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")  # for checking only
    plt.close(fig)
    print(f"wrote {path} ({title})")


ADD = RES / "addendum"
SHORT = {"solar_with_weather": "solar", "kdd_cup_2022": "kdd", "uci_air_quality": "uci_air", "proenfo_": ""}
ADD_METHODS = [("raw", "raw", (0, (4, 2)), "o"), ("aci", "frozen ACI", "solid", "s"), ("lacp", "LA-CP", (0, (1, 1.2)), "^")]


def short(task: str) -> str:
    for a, b in SHORT.items():
        task = task.replace(a, b)
    return task


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# label offsets (points) for the detail panel, where the nine small-gap tasks sit close together
DECOMP_OFFSETS = {"epf_pjm": (-4, 4, "right"), "epf_be": (4, -9, "left"), "epf_fr": (-4, 3, "right"),
                  "kdd_cup_2022_30T": (4, -8, "left"), "uci_air_quality_1D": (4, -6, "left")}

DECOMP_OFFSETS_FULL = {"entsoe_15T": (-4, 16, "left")}  # keeps the label clear of the zoom box in panel (a)


def draw_decomposition(src: Path, tasks: list[str], path: Path) -> None:
    """A2: disagreement D against accuracy gap G, both as % of Chronos-3 Base's SQL; above the line D = G the quantile
    average beats Chronos-3 Base. Panel (a) shows every task, panel (b) the tasks with a small gap."""
    d = pd.read_csv(src / "decomp.csv").set_index("task").loc[tasks]
    g, dis = d.G / d.SQL_C3B * 100, d.D / d.SQL_C3B * 100
    small = [t for t in tasks if abs(g[t]) < 10 and dis[t] < 8]
    box = (min(g[small].min() - 1.5, -1.0), max(g[small].max() + 2.5, 1.0), 0.0, dis[small].max() + 1.6)
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    for k, ax in enumerate(axes):
        style(ax)
        if k == 0:
            x0, x1 = min(0.0, g.min() * 1.15), g.max() * 1.12
            y1 = dis.max() * 1.3
            shown = tasks
        else:
            x0, x1, _, y1 = box
            shown = small
        xs = np.linspace(x0, x1, 200)
        ax.fill_between(xs, np.clip(xs, 0, y1), y1, color="#257de0", alpha=0.06, linewidth=0)
        ax.plot(xs, xs, color=MUTED, linewidth=1, linestyle=(0, (4, 2)))
        ax.scatter(g[shown], dis[shown], s=34, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
        for t in shown:
            if k == 0 and t in small:
                continue  # labelled in the detail panel
            dx, dy, ha = (DECOMP_OFFSETS if k == 1 else DECOMP_OFFSETS_FULL).get(t, (4, 3, "left"))
            ax.annotate(short(t), (g[t], dis[t]), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                        color=TEXT, ha=ha)
        ax.text(0.03, 0.97, "average beats C3B", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
        ax.text(0.97, 0.03, "C3B better", transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="right")
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, y1)
        ax.set_xlabel("accuracy gap $G$ (% of C3B's SQL)", fontsize=8.5, color=TEXT)
        ax.set_title("(a) held-out tasks" if k == 0 else "(b) detail of the small-gap tasks", fontsize=8.5,
                     color=TEXT, loc="left")
    axes[0].set_ylabel("disagreement $D$ (% of C3B's SQL)", fontsize=8.5, color=TEXT)
    axes[0].add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False,
                                    edgecolor=MUTED, linewidth=0.8, linestyle=(0, (2, 2))))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")  # for checking only
    plt.close(fig)
    print(f"wrote {path}")


def draw_blocks(src: Path, tasks: list[str], path: Path, level: float = 0.8) -> None:
    """A5: coverage by four-hour block of the day, mean over the sub-daily tasks, raw, frozen ACI and LA-CP."""
    c = pd.read_csv(src / "conformal.csv")
    c = c[c.task.isin(tasks) & c.sub_daily & np.isclose(c.level, level)]
    blocks = [f"cov_block{i}" for i in range(6)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for ax, (key, name, colour) in zip(axes, MODELS):
        style(ax)
        ax.axhline(level, color=MUTED, linewidth=1)
        for method, label, ls, marker in ADD_METHODS:
            m = c[(c.forecast == key) & (c.method == method)][blocks].mean()
            ax.plot(range(6), m.values, color=colour, linestyle=ls, linewidth=2, marker=marker, markersize=5,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set_xticks(range(6), [f"{4 * i:02d}–{4 * i + 4:02d}" for i in range(6)], fontsize=7.5)
        ax.set_title(name, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("hour of day (data time)", fontsize=8.5, color=TEXT)
    axes[0].set_ylabel(f"coverage of the {level:.0%} interval", fontsize=8.5, color=TEXT)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MUTED, linestyle=ls, linewidth=2, marker=marker, markersize=5) for _, _, ls, marker in ADD_METHODS]
    fig.legend(handles, [label for _, label, _, _ in ADD_METHODS], frameon=False, fontsize=7.5, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")  # for checking only
    plt.close(fig)


POSTHOC = RES / "posthoc_phase"
BLUE, ORANGE = "#257de0", "#f47230"
PHASE_OFFSETS = {"epf_be": (4, 3, "left"), "kdd_cup_2022_10T": (4, 2, "left"), "kdd_cup_2022_30T": (5, -8, "left"),
                 "epf_fr": (-5, -9, "right"),
                 "solar_with_weather_15T": (4, 2, "left"), "uci_air_quality_1H": (4, -7, "left"),
                 "uci_air_quality_1D": (4, 2, "left"), "epf_pjm": (4, 2, "left")}


def draw_theory(path: Path, tasks: list[str]) -> None:
    """Post-hoc account (pilot/posthoc/PHASE_PLAN.md). (a) Regimes of the linear pool: approximation term A against
    the out-of-bag estimation term, % of Chronos-3 Base's CRPS; filled markers where BOA beat Chronos-3 Base.
    (b) Predicted (J* + E_oob)/c0 for the per-level quantile average against the realised ratio of BOA and QRA-c."""
    d = pd.read_csv(POSTHOC / "tasks.csv", index_col=0).loc[tasks]
    a = (d.lp_jstar / d.lp_c0 - 1) * 100
    e = d.lp_excess_oob / d.lp_c0 * 100
    won = d.boa_ratio < 1
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    style(ax)
    x0, x1, y1 = -8.0, 13.5, max(6.5, e.max() * 1.15)
    xs = np.linspace(x0, 0, 100)
    ax.fill_between([0, x1], 0, y1, color="#9a9a9a", alpha=0.10, linewidth=0)
    ax.fill_between(xs, np.minimum(-xs, y1), y1, color=ORANGE, alpha=0.10, linewidth=0)
    ax.fill_between(xs, 0, np.minimum(-xs, y1), color=BLUE, alpha=0.10, linewidth=0)
    ax.plot(xs, -xs, color=MUTED, linewidth=1, linestyle=(0, (4, 2)))
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.text(x1 - 0.3, y1 * 0.96, "approximation-\nlimited", ha="right", va="top", fontsize=7, color=MUTED)
    ax.text(x0 + 0.3, y1 * 0.96, "estimation-\nlimited", ha="left", va="top", fontsize=7, color=MUTED)
    ax.text(x0 + 0.3, 0.25, "combinable", ha="left", va="bottom", fontsize=7, color=MUTED)
    for t in tasks:
        xt, clipped = (a[t], False) if a[t] >= x0 else (x0 + 0.35, True)
        ax.scatter(xt, e[t], s=34, marker="<" if clipped else "o", color=BLUE if won[t] else "white",
                   edgecolor=BLUE, linewidth=1.4, zorder=3)
        dx, dy, ha = PHASE_OFFSETS.get(t, (4, 2, "left"))
        label = f"{short(t)} ($A$={a[t]:.1f})".replace("-", "−") if clipped else short(t)
        ax.annotate(label, (xt, e[t]), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=TEXT, ha=ha)
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, y1)
    ax.set_xlabel("approximation term $A$ (% of C3B's CRPS)", fontsize=8.5, color=TEXT)
    ax.set_ylabel(r"estimation term $E^{\mathrm{oob}}$ (%)", fontsize=8.5, color=TEXT)
    ax.set_title("(a) regimes of the linear pool", fontsize=8.5, color=TEXT, loc="left")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=5),
               Line2D([], [], marker="o", color="white", markeredgecolor=BLUE, linestyle="", markersize=5)],
              ["BOA beat C3B", "BOA lost"], frameon=False, fontsize=6.8, loc="center right",
              bbox_to_anchor=(1.0, 0.62), handletextpad=0.2)
    ax = axes[1]
    style(ax)
    pred = (d.q_jstar + d.q_excess_oob) / d.q_c0
    real = {"QRA-c": (d.q_qra_recomputed / d.q_c0, BLUE, "o"), "BOA": (d.boa_ratio, ORANGE, "^")}
    lo = min(pred.min(), *(v[0].min() for v in real.values())) - 0.01
    hi = max(pred.max(), *(v[0].max() for v in real.values())) + 0.01
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle=(0, (4, 2)))
    ax.axhline(1, color=GRID, linewidth=1.2, zorder=1)
    ax.axvline(1, color=GRID, linewidth=1.2, zorder=1)
    for name, (y, colour, marker) in real.items():
        ax.scatter(pred, y, s=30, marker=marker, color=colour, edgecolor="white", linewidth=1.0, zorder=3,
                   label=name)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"predicted $(J^*+E^{\mathrm{oob}})/c_0$", fontsize=8.5, color=TEXT)
    ax.set_ylabel("realised loss / C3B", fontsize=8.5, color=TEXT)
    ax.set_title("(b) predicted and realised, quantile average", fontsize=8.5, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")  # for checking only
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    draw(pd.read_csv(RES / "coverage_h.csv"), PILOT_TASKS, OUT / "coverage_horizon_pilot.pdf", "pilot")
    full = RES / "full18" / "coverage_h.csv"
    if full.exists():
        cov = pd.read_csv(full)
        held = sorted(set(cov.task) - set(PILOT_TASKS))
        draw(cov, held, OUT / "coverage_horizon_heldout.pdf", f"{len(held)} held-out tasks")
    if (ADD / "decomp.csv").exists():  # the frozen addendum run; the pilot's development output is never drawn
        held = [t for t in pd.read_csv(ADD / "decomp.csv").task if t not in PILOT_TASKS]
        draw_decomposition(ADD, held, OUT / "addendum_decomposition.pdf")
        draw_blocks(ADD, held, OUT / "addendum_blocks.pdf")
    if (POSTHOC / "tasks.csv").exists():  # post-hoc analysis, labelled as such in the paper
        held = [t for t in pd.read_csv(POSTHOC / "tasks.csv").task if t not in PILOT_TASKS]
        draw_theory(OUT / "theory_phase.pdf", held)


if __name__ == "__main__":
    main()
