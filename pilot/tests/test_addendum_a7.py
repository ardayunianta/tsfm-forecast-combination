"""Unit tests for the A7 baseline helpers that run in the main environment (no statsforecast or epftoolbox needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tsfm_pilot import QUANTILE_GRID, level_index
from tsfm_pilot.addendum.a7 import split_conformal
from tsfm_pilot.addendum.baselines import (
    INTERVAL_LEVELS, _grid_from_intervals, _impute, runs_autoets, seasonal_periods)
from tsfm_pilot.cache import Truth

GRID = np.asarray(QUANTILE_GRID)
MEDIAN = level_index(QUANTILE_GRID, 0.5)


def test_interval_levels_cover_the_grid():
    assert INTERVAL_LEVELS == [10, 20, 30, 40, 50, 60, 70, 80, 90, 98]


def test_seasonal_periods_by_step_and_context():
    assert seasonal_periods(3600, 50_000) == [24, 168]
    assert seasonal_periods(900, 200_000) == [96, 672]
    assert seasonal_periods(600, 32_000) == [144, 1008]
    assert seasonal_periods(86400, 103) == [7]
    assert seasonal_periods(3600, 300) == [24]  # two weeks of hours do not fit: 2 * 168 >= 300
    assert seasonal_periods(86400, 14) == []
    assert runs_autoets([24, 168]) and runs_autoets([7]) and not runs_autoets([48, 336]) and not runs_autoets([])


def test_impute_forward_then_backward():
    y, n = _impute(np.array([np.nan, np.nan, 1.0, np.nan, 3.0, np.nan]))
    assert n == 4
    np.testing.assert_array_equal(y, [1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
    y, n = _impute(np.array([np.nan, np.nan]))
    assert n == 2 and np.all(y == 0)


def test_grid_from_symmetric_intervals():
    h = 3
    res = {"mean": np.zeros(h)}
    for lv in INTERVAL_LEVELS:
        res[f"lo-{lv}"] = np.full(h, -lv / 100.0)
        res[f"hi-{lv}"] = np.full(h, lv / 100.0)
    q = _grid_from_intervals(res)
    assert q.shape == (h, len(QUANTILE_GRID))
    np.testing.assert_allclose(q[0], np.abs(1 - 2 * GRID) * np.sign(GRID - 0.5), atol=1e-12)


def test_split_conformal_quantiles_cover_at_nominal_rate():
    rng = np.random.default_rng(0)
    n_windows, n_items, horizon = 40, 5, 6
    y_true = [rng.normal(0.0, 2.0, size=(n_items, horizon, 1)) for _ in range(n_windows)]
    truth = Truth("synthetic", horizon, 1, ["target"], y_true, [np.zeros((n_items * 10, 1))] * n_windows,
                  [np.full(n_items, 10)] * n_windows, [[str(i) for i in range(n_items)]] * n_windows)
    point = [np.zeros((n_items, horizon, 1, len(QUANTILE_GRID))) for _ in range(n_windows)]
    td = SimpleNamespace(truth=truth, num_windows=n_windows, burn_in=10,
                         scales=[np.ones((n_items, 1)) for _ in range(n_windows)])
    qs = split_conformal(td, point)
    assert len(qs) == n_windows - td.burn_in
    assert all(np.all(np.diff(q, axis=-1) >= 0) for q in qs)  # no crossing
    y = np.stack([truth.y_true[w] for w in range(td.burn_in, n_windows)])
    q = np.stack(qs)
    below = (y[..., None] <= q).mean(axis=(0, 1, 2, 3))
    np.testing.assert_allclose(below[[1, MEDIAN, -2]], [0.05, 0.5, 0.95], atol=0.04)
