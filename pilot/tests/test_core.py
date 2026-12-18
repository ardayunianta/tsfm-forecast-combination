"""Unit tests for metrics, combiners, conformal wrappers and statistics on synthetic data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from tsfm_pilot import INTERVALS, QUANTILE_GRID, TASK_QUANTILES, level_index
from tsfm_pilot.cache import Truth
from tsfm_pilot.combiners import (
    greedy_selection,
    linear_pool,
    median_ensemble,
    scaled_quantile_loss,
    vincentization,
)
from tsfm_pilot.conformal import calibrate, conformal_quantile, horizon_quantiles
from tsfm_pilot.metrics import covered, interval_score, sql, window_metrics
from tsfm_pilot.stats import geometric_mean_ratio, paired_bootstrap, wilcoxon_across_tasks

GRID = np.asarray(QUANTILE_GRID)
Z = sps.norm.ppf(GRID)


def gaussian_quantiles(mu: np.ndarray, sigma: float | np.ndarray) -> np.ndarray:
    """[..., Q] quantiles of N(mu, sigma^2) on the grid."""
    return mu[..., None] + np.asarray(sigma)[..., None] * Z


def make_truth(rng, n_windows=12, n_items=4, horizon=8, past_len=200, seasonality=4, noise=1.0) -> Truth:
    y_true, y_past, lengths = [], [], []
    for _ in range(n_windows):
        y_true.append(rng.normal(0.0, noise, size=(n_items, horizon, 1)))
        y_past.append(rng.normal(0.0, noise, size=(n_items * past_len, 1)))
        lengths.append(np.full(n_items, past_len))
    return Truth("synthetic", horizon, seasonality, ["target"], y_true, y_past, lengths,
                 [[str(i) for i in range(n_items)]] * n_windows)


def test_grid_has_interval_levels_and_task_levels():
    assert len(QUANTILE_GRID) == 21
    for lo, hi in INTERVALS.values():
        level_index(QUANTILE_GRID, lo), level_index(QUANTILE_GRID, hi)
    for q in TASK_QUANTILES:
        level_index(QUANTILE_GRID, q)


def test_sql_matches_hand_computation():
    rng = np.random.default_rng(0)
    truth = make_truth(rng, n_windows=1, n_items=3)
    q = gaussian_quantiles(np.zeros((3, 8, 1)), 1.0)
    levels = TASK_QUANTILES
    y = truth.y_true[0]
    sub = q[..., [level_index(QUANTILE_GRID, lv) for lv in levels]]
    diff = y[..., None] - sub
    ql = 2 * np.maximum(np.asarray(levels) * diff, (np.asarray(levels) - 1) * diff)  # fev's quantile loss is 2x pinball
    past = truth.y_past[0][:, 0].reshape(3, -1)
    scale = np.abs(past[:, 4:] - past[:, :-4]).mean(axis=1)
    expected = (ql / scale[:, None, None, None]).mean()
    assert sql(truth, 0, q) == pytest.approx(expected, rel=1e-9)


def test_coverage_and_interval_score():
    y = np.array([0.0, 1.0, 2.0, np.nan])
    lo, hi = np.full(4, 0.5), np.full(4, 1.5)
    np.testing.assert_array_equal(covered(y, lo, hi), [0.0, 1.0, 0.0, np.nan])
    # width 1 plus 2/alpha times the miss distance 0.5, alpha = 0.2
    np.testing.assert_allclose(interval_score(y, lo, hi, 0.8)[:3], [1 + 10 * 0.5, 1.0, 1 + 10 * 0.5])


def test_well_calibrated_gaussian_covers_nominal():
    rng = np.random.default_rng(1)
    truth = make_truth(rng, n_windows=1, n_items=400, horizon=50)
    q = gaussian_quantiles(np.zeros((400, 50, 1)), 1.0)
    m = window_metrics(truth, 0, q)
    assert m["cov80"] == pytest.approx(0.8, abs=0.01)
    assert m["cov90"] == pytest.approx(0.9, abs=0.01)
    assert m["cov98"] == pytest.approx(0.98, abs=0.005)


def test_median_and_mean_of_identical_members_is_identity():
    rng = np.random.default_rng(2)
    q = np.sort(rng.normal(size=(3, 5, 1, 21)), axis=-1)
    np.testing.assert_allclose(median_ensemble([q, q, q]), q)
    np.testing.assert_allclose(vincentization([q, q]), q)


def test_vincentization_of_gaussians_averages_location_and_scale():
    a = gaussian_quantiles(np.zeros((1, 1, 1)), 1.0)
    b = gaussian_quantiles(np.full((1, 1, 1), 4.0), 3.0)
    np.testing.assert_allclose(vincentization([a, b]), gaussian_quantiles(np.full((1, 1, 1), 2.0), 2.0))
    np.testing.assert_allclose(vincentization([a, b], np.array([3.0, 1.0])),
                               gaussian_quantiles(np.full((1, 1, 1), 1.0), 1.5))


def test_linear_pool_of_identical_members_returns_their_quantiles():
    rng = np.random.default_rng(3)
    q = np.sort(rng.normal(size=(4, 6, 2, 21)), axis=-1)
    np.testing.assert_allclose(linear_pool([q, q, q]), q, atol=1e-9)


def test_linear_pool_of_separated_members_is_a_mixture():
    a = gaussian_quantiles(np.zeros((1, 1, 1)), 1.0)
    b = gaussian_quantiles(np.full((1, 1, 1), 100.0), 1.0)
    pooled = linear_pool([a, b])[0, 0, 0]
    # with equal weights, mixture level 0.25 is member a's median and level 0.75 is member b's median
    assert pooled[level_index(QUANTILE_GRID, 0.25)] == pytest.approx(0.0, abs=1e-9)
    assert pooled[level_index(QUANTILE_GRID, 0.75)] == pytest.approx(100.0, abs=1e-9)
    # level 0.05 is a's level 0.1
    assert pooled[level_index(QUANTILE_GRID, 0.05)] == pytest.approx(a[0, 0, 0, level_index(QUANTILE_GRID, 0.1)])
    assert np.all(np.diff(pooled) >= 0)


def test_linear_pool_is_wider_than_quantile_averaging_when_members_disagree():
    a = gaussian_quantiles(np.zeros((1, 1, 1)), 1.0)
    b = gaussian_quantiles(np.full((1, 1, 1), 3.0), 1.0)
    i, j = level_index(QUANTILE_GRID, 0.05), level_index(QUANTILE_GRID, 0.95)
    pool, vinc = linear_pool([a, b])[0, 0, 0], vincentization([a, b])[0, 0, 0]
    assert pool[j] - pool[i] > vinc[j] - vinc[i]


def test_linear_pool_handles_ties_and_point_masses():
    zeros = np.zeros((1, 1, 1, 21))  # e.g. solar power at night
    q = gaussian_quantiles(np.full((1, 1, 1), 5.0), 1.0)
    pooled = linear_pool([zeros, q])[0, 0, 0]
    assert np.all(np.isfinite(pooled)) and np.all(np.diff(pooled) >= -1e-12)
    assert pooled[level_index(QUANTILE_GRID, 0.25)] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(linear_pool([zeros, zeros]), zeros)


def test_greedy_selection_prefers_the_accurate_member():
    rng = np.random.default_rng(4)
    truth = make_truth(rng, n_windows=6, n_items=20, horizon=10)
    scales = [np.ones((20, 1)) for _ in range(6)]
    good = [gaussian_quantiles(np.zeros((20, 10, 1)), 1.0) for _ in range(6)]
    bad = [gaussian_quantiles(np.full((20, 10, 1), 3.0), 1.0) for _ in range(6)]
    w = greedy_selection({"good": good, "bad": bad}, truth.y_true, scales, steps=20)
    assert w["good"] > 0.8 and sum(w.values()) == pytest.approx(1.0)


def test_greedy_mixes_members_with_opposite_bias():
    rng = np.random.default_rng(5)
    truth = make_truth(rng, n_windows=6, n_items=50, horizon=10)
    scales = [np.ones((50, 1)) for _ in range(6)]
    up = [gaussian_quantiles(np.full((50, 10, 1), 1.0), 1.0) for _ in range(6)]
    down = [gaussian_quantiles(np.full((50, 10, 1), -1.0), 1.0) for _ in range(6)]
    w = greedy_selection({"up": up, "down": down}, truth.y_true, scales, steps=20)
    assert 0.3 <= w["up"] <= 0.7
    mixed = vincentization([up[0], down[0]], np.array([w["up"], w["down"]]))
    assert scaled_quantile_loss(mixed, truth.y_true[0], scales[0]) < scaled_quantile_loss(
        up[0], truth.y_true[0], scales[0])


def test_conformal_quantile_rank():
    scores = np.arange(1.0, 100.0)  # n = 99
    assert conformal_quantile(scores, 0.9) == 90.0  # ceil(100 * 0.9) = 90th smallest
    assert conformal_quantile(np.arange(1.0, 10.0), 0.98) == 9.0  # rank 10 > n: capped at the largest


def test_horizon_quantiles_pool_neighbours_until_enough_scores():
    scores = np.tile(np.arange(10.0), (3, 1))  # 3 rows, H = 10, value = step index
    q = horizon_quantiles(scores, np.full(10, 0.5), min_scores=9)  # needs 3 steps -> h-1..h+1
    assert q[5] == 5.0 and q[0] == 1.0  # at the edge the window is steps 0..2 after growing to k = 2


@pytest.mark.parametrize("method", ["split", "cqr", "aci"])
def test_conformal_fixes_overconfident_intervals(method):
    rng = np.random.default_rng(6)
    truth = make_truth(rng, n_windows=30, n_items=30, horizon=6, noise=2.0)
    qs = [gaussian_quantiles(np.zeros((30, 6, 1)), 1.0) for _ in range(30)]  # sigma 1 vs true 2
    raw = calibrate(truth, qs, "raw", burn_in=10)
    fixed = calibrate(truth, qs, method, burn_in=10)
    for c in INTERVALS:
        cov_raw = np.mean([covered(truth.y_true[w], lo, hi).mean()
                           for w, lo, hi in zip(raw.windows, raw.lo[c], raw.hi[c])])
        cov_fixed = np.mean([covered(truth.y_true[w], lo, hi).mean()
                             for w, lo, hi in zip(fixed.windows, fixed.lo[c], fixed.hi[c])])
        assert cov_raw < c - 0.1
        assert abs(cov_fixed - c) < 0.04, (method, c, cov_fixed)


def test_conformal_uses_only_earlier_windows():
    rng = np.random.default_rng(7)
    truth = make_truth(rng, n_windows=8, n_items=10, horizon=4)
    qs = [gaussian_quantiles(np.zeros((10, 4, 1)), 1.0) for _ in range(8)]
    before = calibrate(truth, qs, "cqr", burn_in=4)
    truth.y_true[7] = truth.y_true[7] * 100  # the last window must not influence any interval
    after = calibrate(truth, qs, "cqr", burn_in=4)
    for c in INTERVALS:
        for a, b in zip(before.lo[c], after.lo[c]):
            np.testing.assert_array_equal(a, b)


def test_statistics():
    a, b = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    res = paired_bootstrap(a, b, reps=1000)
    assert res["mean_diff"] == pytest.approx(-1.0) and res["ci_high"] <= -1.0 + 1e-12
    w = wilcoxon_across_tasks(a, b)
    assert w["wins"] == 6 and w["p_value"] == pytest.approx(2 / 64)
    assert geometric_mean_ratio(np.array([1.0, 4.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)


def test_holm_matches_hand_computation():
    from tsfm_pilot.stats import holm

    # sorted p: 0.01, 0.02, 0.03, 0.04 with m = 4 -> 0.04, 0.06, 0.06 (monotone), 0.06; NaN stays NaN
    got = holm([0.03, 0.01, np.nan, 0.04, 0.02])
    assert np.isnan(got[2])
    assert got[[1, 4, 0, 3]] == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def _family_tables(n_tasks=12, ens_better=True):
    """Synthetic evaluation tables in the shapes evaluate_pilot.py writes."""
    rng = np.random.default_rng(0)
    tasks = [f"t{i}" for i in range(n_tasks)]
    win, corr, cov, conf = [], [], [], []
    for k, t in enumerate(tasks):
        base = 1.0 + 0.1 * k
        for w in range(5):
            win += [{"task": t, "forecast": "chronos-3-base", "window": w, "SQL": base},
                    {"task": t, "forecast": "ens_median", "window": w, "SQL": base * (0.9 if ens_better else 1.1)},
                    {"task": t, "forecast": "ens_median+lightgbm-q", "window": w, "SQL": base * 1.05}]
            for f, m in (("chronos-3-base", 2.0 + k), ("ens_median", (1.5 + k) if ens_better else (2.5 + k))):
                for c in (0.8, 0.9, 0.98):
                    conf.append({"task": t, "forecast": f, "method": "aci", "coverage": c, "window": w,
                                 "cov": c, "msis": m, "width": m})
        corr += [{"task": t, "model_a": "chronos-3-small", "model_b": "chronos-2", "pearson": 0.9 + 0.001 * k},
                 {"task": t, "model_a": "timestral-209m", "model_b": "chronos-3-small", "pearson": 0.7}]
        for f in ("chronos-3-base", "ens_median"):
            for c in (0.8, 0.9, 0.98):
                cov += [{"task": t, "forecast": f, "method": "raw", "coverage": c, "cov": c - 0.1 - 0.01 * k},
                        {"task": t, "forecast": f, "method": "aci", "coverage": c, "cov": c - 0.01}]
    return tasks, pd.DataFrame(win), pd.DataFrame(corr), pd.DataFrame(cov), pd.DataFrame(conf)


def test_confirmatory_family_directions_and_decision():
    from tsfm_pilot import confirm

    tasks, win, corr, cov, conf = _family_tables(ens_better=True)
    res = confirm.run_family(win, corr, cov, conf, tasks).set_index("id")
    assert len(res) == len(confirm.FAMILY) == 12
    # every task agrees with H1, H2, H3a and H3b; H4 goes the other way on every task
    for i in ["H1", "H2", "H3a-C3B-80", "H3a-ens-90", "H3b-98"]:
        assert res.loc[i, "agree"] == 12 and res.loc[i, "direction"] == "as predicted"
        assert res.loc[i, "p"] == pytest.approx(2 / 2**12) and bool(res.loc[i, "holds"])
    assert list(res.index[res.family == "primary"]) == ["H1", "H3a-C3B-80", "H3b-80"]
    assert res.loc["H1", "p_holm"] == pytest.approx(3 * 2 / 2**12)
    assert res.loc["H2", "p_holm"] == pytest.approx(9 * 2 / 2**12)
    assert res.loc["H1", "effect"] == pytest.approx(0.9)
    assert res.loc["H4", "agree"] == 0 and res.loc["H4", "direction"] == "against"
    assert bool(res.loc["H4", "significant_against"]) and not bool(res.loc["H4", "holds"])
    assert confirm.decision(res.reset_index())[0].startswith("H1 holds")

    tasks, win, corr, cov, conf = _family_tables(ens_better=False)
    res = confirm.run_family(win, corr, cov, conf, tasks)
    lines = confirm.decision(res)
    assert lines[0].startswith("H1 fails, H3a holds") and "does not hold" in lines[1]
    assert any("opposite direction" in s for s in lines)


def test_confirmatory_family_drops_tasks_with_missing_forecasts():
    from tsfm_pilot import confirm

    tasks, win, corr, cov, conf = _family_tables()
    win = win[~((win.task == "t3") & (win.forecast == "chronos-3-base"))]
    res = confirm.run_family(win, corr, cov, conf, tasks + ["t_absent"]).set_index("id")
    assert res.loc["H1", "n_tasks"] == 11 and res.loc["H1", "missing"] == "t3,t_absent"
    assert res.loc["H2", "n_tasks"] == 12


def test_primary_family_can_pass_with_eight_tasks_but_secondary_cannot():
    from tsfm_pilot import confirm

    tasks, win, corr, cov, conf = _family_tables(n_tasks=8)
    res = confirm.run_family(win, corr, cov, conf, tasks).set_index("id")
    assert res.loc["H1", "p_holm"] == pytest.approx(3 * 2 / 2**8) and bool(res.loc["H1", "holds"])
    assert res.loc["H2", "p_holm"] == pytest.approx(9 * 2 / 2**8) and not bool(res.loc["H2", "holds"])
