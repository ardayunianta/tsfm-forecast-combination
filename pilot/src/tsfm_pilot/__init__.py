"""Pilot study: ensembles and conformal wrapping of covariate-aware time-series foundation models on fev-bench."""

# Quantile grid shared by every model in the pool. Chronos-2 and Timestral output exactly these 21 levels;
# Chronos-3 outputs 103 levels that include them. The official fev-bench levels (0.1, ..., 0.9) are a subset.
QUANTILE_GRID: list[float] = [0.01] + [round(0.05 * k, 2) for k in range(1, 20)] + [0.99]
TASK_QUANTILES: list[float] = [round(0.1 * k, 1) for k in range(1, 10)]

# Central prediction intervals that the grid supports exactly: nominal coverage -> (lower level, upper level).
INTERVALS: dict[float, tuple[float, float]] = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95), 0.98: (0.01, 0.99)}


def level_index(levels: list[float], level: float) -> int:
    """Position of `level` in `levels`, matched with a tolerance so 0.1 and 0.1000000001 agree."""
    for i, q in enumerate(levels):
        if abs(q - level) < 1e-9:
            return i
    raise ValueError(f"quantile level {level} not in {levels}")
