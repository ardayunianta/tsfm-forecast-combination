"""Run one model on fev-bench tasks and cache its quantile forecasts for every evaluation window.

Examples
--------
    python scripts/run_forecasts.py --model chronos-3-small --tasks epf_de --device mps
    python scripts/run_forecasts.py --model timestral-209m --tasks pilot
    python scripts/run_forecasts.py --model chronos-2 --tasks all --device cpu

Each (task, model) pair is skipped if already cached, unless --force is given. Timings are appended to
results/timings.csv. Run one model per process so the peak-memory figure belongs to that model alone.
"""

from __future__ import annotations

import argparse
import csv
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from tsfm_pilot import cache, metrics
from tsfm_pilot.models import MODELS, Forecaster
from tsfm_pilot.tasks import load_tasks, resolve_task_names

RESULTS = Path(__file__).resolve().parents[1] / "results"
REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "fev_results"


def reference_sql(model: str, task: str) -> float | None:
    """Published fev-bench SQL for this model and task, if the leaderboard has it."""
    path = REFERENCE / f"{model}.csv"
    if not path.exists():
        return None
    import pandas as pd

    df = pd.read_csv(path)
    row = df[df.task_name == task]
    return float(row.SQL.iloc[0]) if len(row) else None


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if platform.system() == "Darwin" else rss / 1e6  # bytes on macOS, KiB on Linux


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--tasks", nargs="+", default=["pilot"], help="task names, or 'pilot' / 'all'")
    p.add_argument("--device", default="auto", help="auto, mps, cpu or cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--compile", action="store_true", help="torch.compile the Chronos pipeline (CUDA only)")
    p.add_argument("--force", action="store_true", help="recompute even if cached")
    p.add_argument("--tag", default="", help="suffix for the cache name, e.g. '@cpu' to keep a CPU timing run apart")
    args = p.parse_args()

    names = resolve_task_names(args.tasks)
    tasks = load_tasks(names)
    forecaster = Forecaster(args.model, device=args.device, batch_size=args.batch_size, compile=args.compile)
    cache_name = args.model + args.tag

    t0 = time.monotonic()
    forecaster.load()
    load_s = time.monotonic() - t0
    print(f"[{args.model}] loaded on {forecaster.device} in {load_s:.1f}s", flush=True)

    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / "timings.csv"
    new_log = not log_path.exists()
    with log_path.open("a", newline="") as fh:
        log = csv.writer(fh)
        if new_log:
            log.writerow(["utc", "model", "cache_name", "task", "device", "num_windows", "horizon",
                          "inference_s", "wall_s", "load_s", "peak_rss_gb", "sql", "sql_published"])
        for name, task in tasks.items():
            if cache.has_forecasts(name, cache_name) and not args.force:
                print(f"[{args.model}] {name}: cached, skipping", flush=True)
                continue
            start = time.monotonic()
            predictions, inference_s = forecaster.predict(task)
            wall_s = time.monotonic() - start
            meta = {
                "model": args.model,
                "path": forecaster.spec.path,
                "device": forecaster.device,
                "batch_size": args.batch_size,
                "inference_s": inference_s,
                "wall_s": wall_s,
                "torch": torch.__version__,
                "python": sys.version.split()[0],
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            cache.save_forecasts(task, cache_name, predictions, meta)

            truth = cache.load_truth(name)
            qs = cache.load_forecasts(name, cache_name)
            task_sql = float(np.mean([metrics.sql(truth, w, q) for w, q in enumerate(qs)]))
            published = reference_sql(args.model, name)
            pub = f"{published:.4f}" if published is not None else "n/a"
            print(f"[{args.model}] {name}: {task.num_windows} windows, inference {inference_s:.1f}s, "
                  f"wall {wall_s:.1f}s, SQL {task_sql:.4f} (published {pub})", flush=True)
            log.writerow([meta["utc"], args.model, cache_name, name, forecaster.device, task.num_windows,
                          task.horizon, f"{inference_s:.2f}", f"{wall_s:.2f}", f"{load_s:.2f}",
                          f"{peak_rss_gb():.2f}", f"{task_sql:.5f}", pub])
            fh.flush()


if __name__ == "__main__":
    main()
