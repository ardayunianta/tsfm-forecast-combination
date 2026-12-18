"""Produce the A7 baseline forecasts of ADDENDUM_PLAN.md: AutoETS, MSTL and LEAR, through the fev windows.

Runs in the separate environment .venv-stats (statsforecast needs pandas < 3; the frozen code's .venv is left alone):

    .venv-stats/bin/python scripts/addendum_baselines.py --tasks pilot     # development (the only use before the
                                                                           # code freeze)
    .venv-stats/bin/python scripts/addendum_baselines.py --tasks all       # once, after the code freeze

then run scripts/addendum.py from .venv, which scores them. Any task outside the pilot is refused unless every
addendum file is hashed in ADDENDUM_CODE.sha256 and the hashes check out. Forecasts already in cache_addendum are
kept unless --force is given; nothing in cache/ is touched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from tsfm_pilot.addendum.baselines import limit_threads  # noqa: E402

limit_threads()

import numpy as np  # noqa: E402

from tsfm_pilot import cache, metrics  # noqa: E402
from tsfm_pilot.addendum import verify_code_freeze  # noqa: E402
from tsfm_pilot.addendum.baselines import (  # noqa: E402
    BASELINE_CACHE, LEAR_MODELS, LEAR_TASKS, STAT_MODELS, environment, predict_lear, predict_stat, runs_autoets,
    seasonal_periods)
from tsfm_pilot.tasks import PILOT_TASKS, load_tasks, resolve_task_names  # noqa: E402


def score(task_name: str, model: str) -> str:
    truth = cache.load_truth(task_name, root=BASELINE_CACHE)
    qs = cache.load_forecasts(task_name, model, root=BASELINE_CACHE)
    s = np.mean([metrics.sql(truth, w, q) for w, q in enumerate(qs)])
    m = np.mean([metrics.mase(truth, w, q) for w, q in enumerate(qs)])
    return f"SQL {s:.4f}, MASE {m:.4f}"


def first_periods(task) -> list[int]:
    """Seasonal periods of window 0's first series (AutoETS is run on a task only if the first is <= 24)."""
    from tsfm_pilot.addendum.baselines import _window_series

    ys, step = _window_series(task.get_window(0), task)
    return seasonal_periods(step, int(np.isfinite(ys[0]).sum()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["pilot"])
    p.add_argument("--models", nargs="+", default=["autoets", "mstl", "lear"], choices=["autoets", "mstl", "lear"])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--force", action="store_true", help="recompute forecasts already in cache_addendum")
    a = p.parse_args()
    names = resolve_task_names(a.tasks)
    outside = [t for t in names if t not in PILOT_TASKS]
    if outside:
        ok, msg = verify_code_freeze()
        if not ok:
            sys.exit(f"refusing to run on non-pilot tasks {outside}: {msg}")
        print(msg, flush=True)
    env = environment()
    print("environment:", json.dumps(env), flush=True)
    BASELINE_CACHE.mkdir(exist_ok=True)
    (BASELINE_CACHE / "environment.json").write_text(json.dumps(env, indent=2))
    failures = []
    for name, task in load_tasks(names).items():
        utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if any(m in STAT_MODELS for m in a.models):
            periods = first_periods(task)
            for model in [m for m in STAT_MODELS if m in a.models]:
                if model == "autoets" and not runs_autoets(periods):
                    print(f"[{model}] {name}: skipped, season {periods[:1]} > 24 (A7)", flush=True)
                    continue
                if cache.has_forecasts(name, model, root=BASELINE_CACHE) and not a.force:
                    print(f"[{model}] {name}: cached, skipping", flush=True)
                    continue
                t0 = time.monotonic()
                try:
                    preds, meta = predict_stat(task, model, a.workers)
                except Exception as exc:  # noqa: BLE001 - one task's failure must not stop the run
                    failures.append(f"{model} {name}: {type(exc).__name__}: {exc}")
                    print(f"[{model}] {name}: FAILED {failures[-1]}", flush=True)
                    continue
                meta.update(utc=utc, task=name, environment=env)
                cache.save_forecasts(task, model, preds, meta, root=BASELINE_CACHE)
                print(f"[{model}] {name}: periods {meta['periods']}, {meta['series_windows']} series-windows, "
                      f"{meta['fallbacks']} fallbacks, {meta['imputed_values']} imputed, "
                      f"{time.monotonic() - t0:.0f}s, {score(name, model)}", flush=True)
        if "lear" in a.models and name in LEAR_TASKS:
            if all(cache.has_forecasts(name, m, root=BASELINE_CACHE) for m in LEAR_MODELS) and not a.force:
                print(f"[lear] {name}: cached, skipping", flush=True)
                continue
            t0 = time.monotonic()
            try:
                preds, meta = predict_lear(task, a.workers)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"lear {name}: {type(exc).__name__}: {exc}")
                print(f"[lear] {name}: FAILED {failures[-1]}", flush=True)
                continue
            meta.update(utc=utc, task=name, environment=env)
            for model, pr in preds.items():
                cache.save_forecasts(task, model, pr, {**meta, "model": model}, root=BASELINE_CACHE)
            print(f"[lear] {name}: {len(meta['days'])} days, {time.monotonic() - t0:.0f}s; "
                  + "; ".join(f"{m} {score(name, m).split(', ')[1]}" for m in LEAR_MODELS), flush=True)
    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
