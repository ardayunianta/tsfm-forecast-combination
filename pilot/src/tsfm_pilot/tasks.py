"""The fev-bench energy and weather tasks with covariates, loaded with their official settings."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import fev

from . import QUANTILE_GRID

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
TASKS_YAML = CONFIG_DIR / "fev_bench_tasks.yaml"

# The 18 fev-bench tasks from the energy and weather domains that carry dynamic covariates.
ENERGY_COVARIATE_TASKS: list[str] = [
    "entsoe_15T", "entsoe_30T", "entsoe_1H",
    "epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm",
    "proenfo_gfc12", "proenfo_gfc14", "proenfo_gfc17",
    "solar_with_weather_15T", "solar_with_weather_1H",
    "kdd_cup_2022_10T", "kdd_cup_2022_30T", "kdd_cup_2022_1D",
    "uci_air_quality_1H", "uci_air_quality_1D",
]

# Pilot subset: one entsoe, two EPF markets, one GEFCom load task, one solar-with-weather, one KDD Cup wind task.
# kdd_cup_2022_1D replaces kdd_cup_2022_30T: on 16 GB the 30-min wind task pushed Chronos-3 Small to 15 GB and
# heavy swapping. The daily task has the same 134 turbines; the 30-min one moves to the CUDA-GPU stage.
PILOT_TASKS: list[str] = ["entsoe_1H", "epf_de", "epf_np", "proenfo_gfc14", "solar_with_weather_1H", "kdd_cup_2022_1D"]


def resolve_task_names(spec: list[str]) -> list[str]:
    """Task names from a command line: 'pilot' and 'all' expand to the pilot subset and the 18 tasks."""
    if spec == ["pilot"]:
        return PILOT_TASKS
    if spec == ["all"]:
        return ENERGY_COVARIATE_TASKS
    return spec


def load_tasks(names: list[str] | None = None) -> dict[str, fev.Task]:
    """Official fev-bench tasks by name, in the order given (default: all 18 energy covariate tasks)."""
    names = names or ENERGY_COVARIATE_TASKS
    by_name = {t.task_name: t for t in fev.Benchmark.from_yaml(TASKS_YAML).tasks}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"tasks not in fev-bench: {missing}")
    return {n: by_name[n] for n in names}


def with_grid_quantiles(task: fev.Task) -> fev.Task:
    """Copy of `task` that asks models for the full 21-level grid instead of the 9 official levels.

    Only the requested quantiles change; data, windows, horizon and seasonality stay identical, so metrics on the
    official levels (a subset of the grid) are the same as for the original task.
    """
    return dataclasses.replace(task, quantile_levels=list(QUANTILE_GRID))
