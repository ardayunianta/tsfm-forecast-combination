"""Post-hoc phase-condition analysis for the paper (PHASE_PLAN.md, P1-P5).

    cd pilot && .venv/bin/python posthoc/phase.py

Reads the cached forecasts and the saved addendum results; imports the frozen `tsfm_pilot` code and the verified
CRPS/QP helpers of `cgdp/core.py` read-only. Writes results/posthoc_phase/{tasks.csv, members.csv, summary.md}.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT / "cgdp"))
from core import GRID, MEMBERS, MODELS, REF, TASK_IDX, TASK_LEVELS, build_stats, gmean, qp_simplex  # noqa: E402
from tsfm_pilot.cache import load_forecasts, load_truth  # noqa: E402
from tsfm_pilot.confirm import HELD_OUT  # noqa: E402
from tsfm_pilot.conformal import default_burn_in, robust_scale  # noqa: E402
from tsfm_pilot.tasks import ENERGY_COVARIATE_TASKS as TASKS  # noqa: E402

OUT = PILOT / "results" / "posthoc_phase"
ADD = PILOT / "results" / "addendum"
REPS, STEP, FINE, CHUNK = 500, 0.02, 0.002, 4096
SQL = pd.read_csv(ADD / "sql.csv").pivot(index="task", columns="forecast", values="SQL")
QRA_W = pd.read_csv(ADD / "qra_weights.csv")


def simplex_grid(step: float, k: int = 3) -> np.ndarray:
    n = int(round(1 / step))
    pts = [(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)]
    return np.array(pts, dtype=float) / n


def mean_pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Mean over rows of the pinball loss; y [n], q [n, G] -> [G]."""
    tot = np.zeros(q.shape[1])
    for s in range(0, len(y), CHUNK):
        u = y[s:s + CHUNK, None] - q[s:s + CHUNK]
        tot += np.maximum(tau * u, (tau - 1.0) * u).sum(0)
    return tot / len(y)


def ev_windows(n_w: int) -> list[int]:
    return list(range(default_burn_in(n_w), n_w))


# ------------------------------------------------------------------ P1, P3, P4 (exact CRPS, linear pool)
def p1_p3_p4(task: str, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    st = build_stats(task)
    ev = np.array(ev_windows(st["crps"].shape[0]))
    crps, dist = st["crps"], st["dist"]
    cw = np.nanmean(crps[ev][:, :, :3], axis=1)
    dw = np.nanmean(dist[ev][:, :, :3, :3], axis=1)
    c0 = float(np.nanmean(crps[ev][:, :, REF]))
    cbar, dbar = cw.mean(0), dw.mean(0)
    wst = qp_simplex(cbar, dbar)
    jstar = float(wst @ cbar - 0.5 * wst @ dbar @ wst)
    k = int(round(np.mean(ev)))
    exc, exc_oob = [], []
    pos = np.arange(len(ev))
    for _ in range(REPS):
        idx = rng.integers(0, len(ev), size=k)
        wh = qp_simplex(cw[idx].mean(0), dw[idx].mean(0))
        exc.append(wh @ cbar - 0.5 * wh @ dbar @ wh - jstar)
        oob = np.setdiff1d(pos, idx)  # P7
        if oob.size:
            co, do = cw[oob].mean(0), dw[oob].mean(0)
            exc_oob.append((wh @ co - 0.5 * wh @ do @ wh) - (wst @ co - 0.5 * wst @ do @ wst))
    e = float(np.mean(exc))
    # P3: gap and Cramer distance of each member to Chronos-3 Base
    delta = np.array([float(np.nanmean(dist[ev][:, :, i, REF])) for i in range(3)])
    gap = cbar - c0
    members = [{"task": task, "member": MEMBERS[i], "gap_rel": gap[i] / c0, "dist_rel": delta[i] / c0,
                "weight_hindsight": wst[i]} for i in range(3)]
    # P4: two-member closed form against the QP restricted to the pair
    p4_err = 0.0
    for a, b in combinations(range(3), 2):
        d = dbar[a, b]
        wa = float(np.clip(0.5 - (cbar[a] - cbar[b]) / (2 * d), 0, 1))
        wc = np.array([wa, 1 - wa])
        jc = wc @ cbar[[a, b]] - 0.5 * wc @ dbar[np.ix_([a, b], [a, b])] @ wc
        wq = qp_simplex(cbar[[a, b]], dbar[np.ix_([a, b], [a, b])])
        jq = wq @ cbar[[a, b]] - 0.5 * wq @ dbar[np.ix_([a, b], [a, b])] @ wq
        p4_err = max(p4_err, abs(jc - jq))
    row = {"task": task, "k": k, "lp_c0": c0, "lp_jstar": jstar, "lp_excess": e,
           "lp_excess_oob": float(np.mean(exc_oob)),
           "lp_w_small": wst[0], "lp_w_c2": wst[1], "lp_w_timestral": wst[2],
           "certified": bool(np.all(gap >= delta)), "p4_max_err": p4_err}
    return row, members


# ------------------------------------------------------------------ P2, P5 (pinball, per-level quantile average)
def p2_p5(task: str, rng: np.random.Generator, rng6: np.random.Generator) -> dict:
    truth = load_truth(task)
    fc = {m: load_forecasts(task, m) for m in MODELS}
    n_w = truth.num_windows
    ev = ev_windows(n_w)
    grid = simplex_grid(STEP)
    nl = len(TASK_IDX)
    loss = np.full((n_w, nl, len(grid)), np.nan)
    base = np.full((n_w, nl), np.nan)
    qra = np.full((n_w, nl), np.nan)
    rows = {}
    qw = QRA_W[(QRA_W["task"] == task) & (QRA_W["set"] == "pool")]
    for w in ev:
        s = robust_scale(truth, w)[:, None, :]
        y = (truth.y_true[w] / s).reshape(-1)
        stacked = np.stack([fc[m][w] / s[..., None] for m in MEMBERS])  # [3, N, H, D, 21]
        b = fc["chronos-3-base"][w] / s[..., None]
        ww = qw[qw["window"] == w]
        if len(ww):
            wmat = ww.pivot(index="level", columns="member", values="weight")[MEMBERS].to_numpy()  # [21, 3]
            comb = np.sort(np.einsum("qk,k...q->...q", wmat, stacked), axis=-1)
        else:
            comb = None
        for jj, j in enumerate(TASK_IDX):
            x = stacked[..., j].reshape(3, -1).T
            bj = b[..., j].reshape(-1)
            ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1) & np.isfinite(bj)
            tau = float(TASK_LEVELS[jj])
            rows[(w, jj)] = (y[ok], x[ok], tau)
            loss[w, jj] = mean_pinball(y[ok], x[ok] @ grid.T, tau)
            base[w, jj] = mean_pinball(y[ok], bj[ok, None], tau)[0]
            if comb is not None:
                qra[w, jj] = mean_pinball(y[ok], comb[..., j].reshape(-1)[ok, None], tau)[0]
    lbar = np.nanmean(loss[ev], axis=0)  # [9, G]
    best = lbar.argmin(axis=1)
    jstar = float(lbar[np.arange(nl), best].mean())
    # refine each level's optimum on a local grid of step FINE
    fine = []
    offs = np.arange(-STEP, STEP + FINE / 2, FINE)
    for jj in range(nl):
        w0 = grid[best[jj]]
        cand = np.array([[w0[0] + a, w0[1] + c, 1 - w0[0] - a - w0[1] - c] for a in offs for c in offs])
        cand = cand[np.all(cand >= -1e-12, axis=1)].clip(0, 1)
        vals = np.mean([mean_pinball(rows[(w, jj)][0], rows[(w, jj)][1] @ cand.T, rows[(w, jj)][2]) for w in ev],
                       axis=0)
        fine.append(float(vals.min()))
    jstar_fine = float(np.mean(fine))
    k = int(round(np.mean(ev)))
    lev = loss[ev]
    exc, exc_oob = [], []
    lv = np.arange(nl)
    for _ in range(REPS):
        idx = rng.integers(0, len(ev), size=k)
        gh = lev[idx].mean(0).argmin(axis=1)
        exc.append(float(lbar[lv, gh].mean()) - jstar)
        oob = np.setdiff1d(np.arange(len(ev)), idx)  # P7
        if oob.size:
            lo = lev[oob].mean(0)
            exc_oob.append(float(lo[lv, gh].mean() - lo[lv, best].mean()))
    # P6: first half of the evaluated windows predicts QRA-c against Chronos-3 Base on the second half
    half = len(ev) // 2
    a_w, b_w = ev[:half], ev[half:]
    la = np.nanmean(loss[a_w], axis=0)
    ja = float(la.min(axis=1).mean())
    kb = int(round(np.mean(b_w)))
    ea = []
    for _ in range(REPS):
        idx = rng6.integers(0, len(a_w), size=kb)
        gh = loss[a_w][idx].mean(0).argmin(axis=1)
        ea.append(float(la[lv, gh].mean()) - ja)
    c0a = float(np.nanmean(base[a_w]))
    c0 = float(np.nanmean(base[ev]))
    members = [float(np.nanmean(loss[ev][:, :, int(np.argmax(np.all(grid == np.eye(3)[i], axis=1)))]))
               for i in range(3)]
    return {"task": task, "q_c0": c0, "q_jstar": jstar, "q_jstar_fine": jstar_fine, "q_excess": float(np.mean(exc)),
            "q_excess_oob": float(np.mean(exc_oob)),
            "p6_pred_rel": (ja + float(np.mean(ea))) / c0a, "p6_jstar_rel": ja / c0a,
            "p6_qra_ratio_b": float(np.nanmean(qra[b_w]) / np.nanmean(base[b_w])), "p6_n_a": half,
            "p6_n_b": len(b_w),
            "q_qra_recomputed": float(np.nanmean(qra[ev])) if np.isfinite(qra[ev]).all() else np.nan,
            "q_small": members[0], "q_c2": members[1], "q_timestral": members[2],
            "q_w_mid_small": grid[best[nl // 2]][0], "q_w_mid_c2": grid[best[nl // 2]][1],
            "q_w_mid_timestral": grid[best[nl // 2]][2]}


def regime(j: float, e: float, c0: float) -> str:
    if j >= c0:
        return "approximation"
    return "estimation" if j + e >= c0 else "combinable"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng1, rng2, rng6 = np.random.default_rng(0), np.random.default_rng(0), np.random.default_rng(0)
    rows, mem = [], []
    for t in TASKS:
        r, m = p1_p3_p4(t, rng1)
        r.update(p2_p5(t, rng2, rng6))
        r["held_out"] = t in HELD_OUT
        for c in ["boa_pool", "qra_pool", "chronos-3-base", "ens_mean", "ens_median"]:
            r[f"sql_{c}"] = float(SQL.loc[t, c])
        rows.append(r)
        mem += m
        print(t, "done", flush=True)
    df = pd.DataFrame(rows).set_index("task")
    df["boa_ratio"] = df["sql_boa_pool"] / df["sql_chronos-3-base"]
    df["qra_ratio"] = df["sql_qra_pool"] / df["sql_chronos-3-base"]
    for fam, (j, e, c) in {"lp": ("lp_jstar", "lp_excess", "lp_c0"), "q": ("q_jstar", "q_excess", "q_c0")}.items():
        df[f"{fam}_regime"] = [regime(a, b, d) for a, b, d in zip(df[j], df[e], df[c])]
        df[f"{fam}_approx_rel"] = df[j] / df[c] - 1
        df[f"{fam}_excess_rel"] = df[e] / df[c]
        df[f"{fam}_pred_rel"] = (df[j] + df[e]) / df[c]
        df[f"{fam}_pred_lose"] = df[j] + df[e] >= df[c]
        df[f"{fam}_pred_lose_hindsight"] = df[j] >= df[c]
    for fam, (j, c) in {"lp": ("lp_jstar", "lp_c0"), "q": ("q_jstar", "q_c0")}.items():
        df[f"{fam}_oob_rel"] = df[f"{fam}_excess_oob"] / df[c]
        df[f"{fam}_pred_lose_oob"] = df[j] + df[f"{fam}_excess_oob"] >= df[c]
    df["q_qra_rel"] = df["q_qra_recomputed"] / df["q_c0"]
    df["p6_pred_lose"] = df["p6_pred_rel"] >= 1
    df["p6_qra_loses_b"] = df["p6_qra_ratio_b"] > 1
    df["boa_loses"] = df["boa_ratio"] > 1
    df["qra_loses"] = df["qra_ratio"] > 1
    df.to_csv(OUT / "tasks.csv")
    pd.DataFrame(mem).to_csv(OUT / "members.csv", index=False)

    lines = ["# Post-hoc phase-condition analysis (PHASE_PLAN.md)", ""]
    for name, sub in [("held-out (12)", df[df["held_out"]]), ("all (18)", df)]:
        lines.append(f"## {name}")
        for fam, label in [("lp", "P1 linear pool, exact CRPS"), ("q", "P2 per-level quantile average, pinball")]:
            for comb in ["boa", "qra"]:
                acc = (sub[f"{fam}_pred_lose"] == sub[f"{comb}_loses"]).mean()
                acc_h = (sub[f"{fam}_pred_lose_hindsight"] == sub[f"{comb}_loses"]).mean()
                maj = max(sub[f"{comb}_loses"].mean(), 1 - sub[f"{comb}_loses"].mean())
                rho = spearmanr(sub[f"{fam}_pred_rel"], sub[f"{comb}_ratio"]).statistic
                lines.append(f"- {label}, {comb.upper()}: accuracy {acc:.3f} ({int(round(acc * len(sub)))}/{len(sub)}),"
                             f" hindsight only {acc_h:.3f}, majority class {maj:.3f}, Spearman {rho:.3f}")
            reg = sub[f"{fam}_regime"].value_counts().to_dict()
            lines.append(f"- {label}: regimes {reg}; median E/c0 {sub[f'{fam}_excess_rel'].median():.4f}; "
                         f"gmean J*/c0 {gmean(sub[f'{fam}_jstar'] / sub[f'{fam}_c0']):.4f}, "
                         f"(J*+E)/c0 {gmean(sub[f'{fam}_pred_rel']):.4f}")
        lines.append(f"- realised gmean ratio BOA {gmean(sub['boa_ratio']):.4f}, QRA-c {gmean(sub['qra_ratio']):.4f}")
        for fam, label in [("lp", "P7 linear pool"), ("q", "P7 quantile average")]:
            accs = [(sub[f"{fam}_pred_lose_oob"] == sub[f"{c}_loses"]).mean() for c in ["boa", "qra"]]
            lines.append(f"- {label}: median E_oob/c0 {sub[f'{fam}_oob_rel'].median():.4f} (in-sample E "
                         f"{sub[f'{fam}_excess_rel'].median():.4f}); accuracy with E_oob BOA {accs[0]:.3f}, "
                         f"QRA {accs[1]:.3f}")
        lines.append(f"- P5 (P2 units, gmean over tasks): J*/c0 {gmean(sub['q_jstar'] / sub['q_c0']):.4f}, "
                     f"(J*+E)/c0 {gmean(sub['q_pred_rel']):.4f}, (J*+E_oob)/c0 "
                     f"{gmean((sub['q_jstar'] + sub['q_excess_oob']) / sub['q_c0']):.4f}, QRA-c {gmean(sub['q_qra_rel']):.4f}"
                     f" (SQL {gmean(sub['qra_ratio']):.4f}), BOA (SQL) {gmean(sub['boa_ratio']):.4f}")
        acc6 = (sub["p6_pred_lose"] == sub["p6_qra_loses_b"]).mean()
        maj6 = max(sub["p6_qra_loses_b"].mean(), 1 - sub["p6_qra_loses_b"].mean())
        rho6 = spearmanr(sub["p6_pred_rel"], sub["p6_qra_ratio_b"]).statistic
        lines.append(f"- P6 split half (QRA-c on the second half): accuracy {acc6:.3f} "
                     f"({int(round(acc6 * len(sub)))}/{len(sub)}), majority class {maj6:.3f}, Spearman {rho6:.3f}; "
                     f"QRA-c lost on {int(sub['p6_qra_loses_b'].sum())}")
        lines.append(f"- P3 certified approximation-limited: {int(sub['certified'].sum())} tasks; "
                     f"all with J* >= c0: {bool((sub.loc[sub['certified'], 'lp_jstar'] >= sub.loc[sub['certified'], 'lp_c0']).all())}")
        lines.append("")
    lines.append(f"P4 max |closed form - QP| over tasks and pairs: {df['p4_max_err'].max():.2e}")
    lines.append(f"P2 grid error (J* step {STEP} minus step {FINE} refinement): max "
                 f"{((df['q_jstar'] - df['q_jstar_fine']) / df['q_c0']).max():.2e} of c0")
    lines.append(f"P1 agrees with G3: {np.allclose(df['lp_jstar'], pd.read_csv(PILOT / 'results/cgdp_checks/g3_tasks.csv', index_col=0).loc[df.index, 'Jstar'])}")
    unit = (df["q_qra_recomputed"] / df["q_c0"]) / df["qra_ratio"]
    lines.append(f"P5 unit check, QRA-c ratio in P2 units over SQL ratio: median {unit.median():.4f}, "
                 f"range {unit.min():.4f}-{unit.max():.4f}")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
