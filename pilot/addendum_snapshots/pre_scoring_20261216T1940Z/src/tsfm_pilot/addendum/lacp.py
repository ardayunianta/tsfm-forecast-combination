"""A4 of ADDENDUM_PLAN.md: the level-aware conformal layer (LA-CP), its ablations and the AgACI variant.

Same conventions as the frozen conformal.py: scores are computed from the model's own interval bounds, divided by
the item's robust seasonal scale, and only windows before the one being recalibrated are used. ACI keeps one running
miscoverage target per calibration group (horizon step, or hour block under Mondrian), updated after each window
with that group's miss rate in the window.

Components (each can be switched off for A4-abl):
    step       ACI step proportional to the target miss rate: gamma = 0.05 * alpha / 0.2, where alpha is the
               miss rate the scores target (1 - c for symmetric scores, (1 - c) / 2 per tail for two-sided ones);
               "fixed" uses the frozen 0.05; "agaci" aggregates the grid AGACI_GAMMAS with BOA on pinball loss
    two_sided  separate lower and upper CQR scores, each calibrated at its own tail level
    pool98     at 98%, scores are pooled over all horizon steps instead of growing a 50-score neighbourhood
    gpd        with pool98, a generalised Pareto tail is used when fewer than 20 / (1 - c) scores are pooled
    mondrian   on sub-daily tasks, scores are calibrated within four-hour blocks, borrowing adjacent blocks
               until 50 scores are pooled
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import genpareto

from ..conformal import _as_rows, horizon_quantiles
from ..metrics import interval_bounds
from . import AGACI_GAMMAS, FROZEN_GAMMA, GPD_MIN_EXCEEDANCES, GPD_THRESHOLD_Q, HOUR_BLOCK, MIN_SCORES

N_BLOCKS = 24 // HOUR_BLOCK


@dataclass(frozen=True)
class LAConfig:
    step: str = "scaled"  # "scaled", "fixed" or "agaci"
    two_sided: bool = True
    pool98: bool = True
    gpd: bool = True
    mondrian: bool = True


VARIANTS: dict[str, LAConfig] = {
    "lacp": LAConfig(),
    "lacp-no_step": LAConfig(step="fixed"),
    "lacp-no_two_sided": LAConfig(two_sided=False),
    "lacp-no_pool98": LAConfig(pool98=False),  # the GPD tail applies only to pooled scores, so it goes too
    "lacp-no_gpd": LAConfig(gpd=False),
    "lacp-no_mondrian": LAConfig(mondrian=False),
    "agaci": LAConfig(step="agaci"),
}


class ScoreQuantiles:
    """Conformal quantiles of one set of calibration scores, with an optional generalised Pareto upper tail."""

    def __init__(self, scores: np.ndarray, gpd_below: float | None):
        s = np.sort(scores[np.isfinite(scores)])
        self.s, self.n, self.tail = s, s.size, None
        if gpd_below is not None and 0 < self.n < gpd_below:
            u = float(np.quantile(s, GPD_THRESHOLD_Q))
            exc = s[s > u] - u
            if exc.size >= GPD_MIN_EXCEEDANCES:
                try:
                    xi, _, sigma = genpareto.fit(exc, floc=0)
                    if np.isfinite(xi) and np.isfinite(sigma) and sigma > 0:
                        self.tail = (u, xi, sigma, float(np.mean(s <= u)))
                except (ValueError, RuntimeError, FloatingPointError):
                    self.tail = None

    def __call__(self, level: float) -> float:
        if self.n == 0:
            return np.nan
        if level >= 1.0:
            return float(self.s[-1])  # the frozen code's cap
        if self.tail is not None and level > GPD_THRESHOLD_Q:
            u, xi, sigma, fu = self.tail
            p = (level - fu) / (1.0 - fu)
            if 0.0 < p < 1.0:
                return float(u + genpareto.ppf(p, xi, loc=0, scale=sigma))
        rank = int(np.ceil((self.n + 1) * max(level, 0.0)))
        return float(self.s[min(max(rank, 1), self.n) - 1])


class BOA:
    """Bernstein online aggregation with expert-wise adaptive learning rates (Wintenberger 2017), no tuning."""

    def __init__(self, k: int):
        self.k = k
        self.w0 = np.full(k, 1.0 / k)
        self.weights = self.w0.copy()
        self.R = np.zeros(k)
        self.V = np.zeros(k)
        self.E = np.zeros(k)

    def update(self, r: np.ndarray) -> None:
        """r[k]: linearised instantaneous regret of expert k (positive when the expert beat the aggregate)."""
        r = np.nan_to_num(np.asarray(r, dtype=float))
        if not np.any(r):
            return
        self.E = np.maximum(self.E, np.abs(r))
        self.V += r ** 2
        eta = np.ones(self.k)
        act = self.E > 0
        eta[act] = np.minimum(1.0 / (2.0 * self.E[act]), np.sqrt(np.log(self.k) / self.V[act]))
        self.R += r - eta * r ** 2
        logw = np.log(self.w0) + np.log(eta) + eta * self.R
        w = np.exp(logw - logw.max())
        self.weights = w / w.sum()


def _block_groups(scores: np.ndarray, keys: np.ndarray) -> list[np.ndarray]:
    """For each hour block, the scores of that block plus adjacent blocks until at least MIN_SCORES are pooled."""
    by_block = [scores[keys == b] for b in range(N_BLOCKS)]
    counts = np.array([np.isfinite(x).sum() for x in by_block])
    out = []
    for b in range(N_BLOCKS):
        d = 0
        members = [b]
        while counts[members].sum() < MIN_SCORES and len(members) < N_BLOCKS:
            d += 1
            members = sorted({(b + j) % N_BLOCKS for j in range(-d, d + 1)})
        out.append(np.concatenate([by_block[x] for x in members]))
    return out


def la_calibrate(td, name: str, c: float, cfg: LAConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Recalibrated (lo, hi) [N, H, D] for each evaluated window of forecast `name` at nominal coverage c."""
    qs = td.forecasts[name]
    n_windows, horizon = len(qs), qs[0].shape[1]
    mondrian = cfg.mondrian and td.blocks is not None
    pooled = cfg.pool98 and np.isclose(c, 0.98)
    gpd_below = 20.0 / (1.0 - c) if (pooled and cfg.gpd) else None
    tails = ("lo", "hi") if cfg.two_sided else ("both",)
    a_tail = (1.0 - c) / 2.0 if cfg.two_sided else (1.0 - c)
    if cfg.step == "scaled":
        gammas = [FROZEN_GAMMA * a_tail / 0.2]
    elif cfg.step == "fixed":
        gammas = [FROZEN_GAMMA]
    elif cfg.step == "agaci":
        gammas = list(AGACI_GAMMAS)
    else:
        raise ValueError(cfg.step)
    n_keys = N_BLOCKS if mondrian else horizon
    alpha = {t: np.full((len(gammas), n_keys), a_tail) for t in tails}
    boa = {t: BOA(len(gammas)) for t in tails} if len(gammas) > 1 else None
    hist = {t: {"flat": [], "keys": [], "rows": []} for t in tails}
    lo_out, hi_out = [], []

    for w in range(n_windows):
        y, q, s = td.truth.y_true[w], qs[w], td.scales[w][:, None, :]
        lo, hi = interval_bounds(q, c)
        keys = (td.blocks[w][:, :, None] * np.ones_like(y, dtype=int)) if mondrian else \
            np.broadcast_to(np.arange(horizon)[None, :, None], y.shape)
        raw_scores = {"both": np.maximum(lo - y, y - hi) / s, "lo": (lo - y) / s, "hi": (y - hi) / s}
        if w >= td.burn_in:
            bounds = {}
            for t in tails:
                cal_flat = np.concatenate(hist[t]["flat"])
                if mondrian:
                    engines = [ScoreQuantiles(g, gpd_below)
                               for g in _block_groups(cal_flat, np.concatenate(hist[t]["keys"]))]
                elif pooled:
                    engine = ScoreQuantiles(cal_flat, gpd_below)
                else:
                    cal_rows = np.concatenate(hist[t]["rows"])
                expert_bounds = []
                for k in range(len(gammas)):
                    levels = 1.0 - alpha[t][k]
                    if mondrian:
                        qhat = np.array([engines[b](levels[b]) for b in range(N_BLOCKS)])[keys]
                    elif pooled:
                        qhat = np.array([engine(lv) for lv in levels])[None, :, None]
                    else:
                        qhat = horizon_quantiles(cal_rows, levels, MIN_SCORES)[None, :, None]
                    if t == "both":
                        expert_bounds.append((lo - qhat * s, hi + qhat * s))
                    elif t == "lo":
                        expert_bounds.append(lo - qhat * s)
                    else:
                        expert_bounds.append(hi + qhat * s)
                bounds[t] = expert_bounds
            # aggregate experts (AgACI) or take the single expert
            if cfg.two_sided:
                new_lo = _aggregate(bounds["lo"], boa and boa["lo"])
                new_hi = _aggregate(bounds["hi"], boa and boa["hi"])
            else:
                new_lo = _aggregate([b[0] for b in bounds["both"]], boa and boa["both"])
                new_hi = _aggregate([b[1] for b in bounds["both"]], boa and boa["both"])
            new_lo, new_hi = np.minimum(new_lo, new_hi), np.maximum(new_lo, new_hi)
            lo_out.append(new_lo)
            hi_out.append(new_hi)
            # ACI updates, one per expert, with each expert's own misses
            finite = np.isfinite(y)
            for t in tails:
                for k in range(len(gammas)):
                    if t == "both":
                        b_lo, b_hi = bounds[t][k]
                        miss = (y < b_lo) | (y > b_hi)
                    elif t == "lo":
                        miss = y < bounds[t][k]
                    else:
                        miss = y > bounds[t][k]
                    alpha[t][k] += gammas[k] * (a_tail - _group_rate(miss, finite, keys, n_keys, a_tail))
                if boa is not None:
                    if t == "both":
                        g_lo = (np.where(y < new_lo, 1.0, 0.0) - a_tail / 2) / s
                        g_hi = (np.where(y < new_hi, 1.0, 0.0) - (1 - a_tail / 2)) / s
                        r = [np.nanmean(np.where(finite, g_lo * (new_lo - b[0]) + g_hi * (new_hi - b[1]), np.nan))
                             for b in bounds[t]]
                    else:
                        tau = a_tail if t == "lo" else 1.0 - a_tail
                        agg = new_lo if t == "lo" else new_hi
                        g = (np.where(y < agg, 1.0, 0.0) - tau) / s
                        r = [np.nanmean(np.where(finite, g * (agg - b), np.nan)) for b in bounds[t]]
                    boa[t].update(np.array(r))
        for t in tails:
            hist[t]["flat"].append(raw_scores[t].ravel())
            hist[t]["keys"].append(np.asarray(keys).ravel())
            hist[t]["rows"].append(_as_rows(raw_scores[t]))
    return lo_out, hi_out


def _aggregate(expert_bounds: list[np.ndarray], boa: BOA | None) -> np.ndarray:
    if boa is None or len(expert_bounds) == 1:
        return expert_bounds[0]
    return np.tensordot(boa.weights, np.stack(expert_bounds), axes=(0, 0))


def _group_rate(miss: np.ndarray, finite: np.ndarray, keys: np.ndarray, n_keys: int, default: float) -> np.ndarray:
    """Miss rate per calibration group in this window [n_keys]; groups absent from the window get `default`."""
    k = np.asarray(keys)[finite]
    m = miss[finite].astype(float)
    n = np.bincount(k, minlength=n_keys)
    hits = np.bincount(k, weights=m, minlength=n_keys)
    return np.where(n > 0, hits / np.maximum(n, 1), default)
