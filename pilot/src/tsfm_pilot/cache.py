"""On-disk cache of ground truth and quantile forecasts, one folder per task.

Layout:
    cache/<task>/truth.npz         y_true_<w> [N, H, D], y_past_<w> [sum T, D], y_past_lengths_<w> [N]
    cache/<task>/truth.json        horizon, seasonality, num_windows, target columns, item ids per window
    cache/<task>/<model>.npz       q_<w> [N, H, D, Q] on QUANTILE_GRID
    cache/<task>/<model>.json      timing, device, versions
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import datasets
import fev
import numpy as np

from . import QUANTILE_GRID
from .tasks import with_grid_quantiles

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"


@dataclass
class Truth:
    task_name: str
    horizon: int
    seasonality: int
    target_columns: list[str]
    y_true: list[np.ndarray]  # per window [N, H, D]
    y_past: list[np.ndarray]  # per window [sum of item lengths, D]
    y_past_lengths: list[np.ndarray]  # per window [N]
    item_ids: list[list[str]]

    @property
    def num_windows(self) -> int:
        return len(self.y_true)


def task_dir(task_name: str, root: Path = CACHE_DIR) -> Path:
    return root / task_name


def window_arrays(
    task: fev.Task, predictions_per_window: list[datasets.DatasetDict]
) -> tuple[list[dict[str, np.ndarray]], list[list[str]]]:
    """fev's own array conversion (y_true, q_pred on the grid, y_past, ...) for each window."""
    grid_task = with_grid_quantiles(task)
    arrays, ids = [], []
    for window, preds in zip(grid_task.iter_windows(), predictions_per_window, strict=True):
        cleaned = grid_task.clean_and_validate_predictions(preds)
        a, item_ids = window._prepare_arrays(cleaned, list(QUANTILE_GRID))
        arrays.append(a)
        ids.append(item_ids)
    return arrays, ids


def save_forecasts(
    task: fev.Task,
    model_name: str,
    predictions_per_window: list[datasets.DatasetDict],
    meta: dict,
    root: Path = CACHE_DIR,
) -> None:
    arrays, ids = window_arrays(task, predictions_per_window)
    out = task_dir(task.task_name, root)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{model_name}.npz", **{f"q_{w}": a["q_pred"] for w, a in enumerate(arrays)})
    (out / f"{model_name}.json").write_text(json.dumps(meta, indent=2))
    if not (out / "truth.npz").exists():
        truth = {}
        for w, a in enumerate(arrays):
            truth[f"y_true_{w}"] = a["y_true"]
            truth[f"y_past_{w}"] = a["y_past"]
            truth[f"y_past_lengths_{w}"] = a["y_past_lengths"]
        np.savez_compressed(out / "truth.npz", **truth)
        info = {
            "task_name": task.task_name,
            "horizon": task.horizon,
            "seasonality": task.seasonality,
            "num_windows": task.num_windows,
            "target_columns": list(task.target_columns),
            "item_ids": ids,
        }
        (out / "truth.json").write_text(json.dumps(info))


def has_forecasts(task_name: str, model_name: str, root: Path = CACHE_DIR) -> bool:
    return (task_dir(task_name, root) / f"{model_name}.npz").exists()


def load_truth(task_name: str, root: Path = CACHE_DIR) -> Truth:
    d = task_dir(task_name, root)
    info = json.loads((d / "truth.json").read_text())
    z = np.load(d / "truth.npz")
    n = info["num_windows"]
    return Truth(
        task_name=task_name,
        horizon=info["horizon"],
        seasonality=info["seasonality"],
        target_columns=info["target_columns"],
        y_true=[z[f"y_true_{w}"] for w in range(n)],
        y_past=[z[f"y_past_{w}"] for w in range(n)],
        y_past_lengths=[z[f"y_past_lengths_{w}"] for w in range(n)],
        item_ids=info["item_ids"],
    )


def load_forecasts(task_name: str, model_name: str, root: Path = CACHE_DIR) -> list[np.ndarray]:
    z = np.load(task_dir(task_name, root) / f"{model_name}.npz")
    keys = sorted((k for k in z.files if k.startswith("q_")), key=lambda k: int(k[2:]))
    return [z[k] for k in keys]


def load_meta(task_name: str, model_name: str, root: Path = CACHE_DIR) -> dict:
    return json.loads((task_dir(task_name, root) / f"{model_name}.json").read_text())
