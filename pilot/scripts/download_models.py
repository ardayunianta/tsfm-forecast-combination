"""Download model weights from Hugging Face ahead of a run, resuming partial files and retrying stalls.

    python scripts/download_models.py                       # the pool and Chronos-3 Base
    python scripts/download_models.py chronos-3-tiny timestral-28m
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # seconds without data before a read fails and is retried
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import snapshot_download  # noqa: E402

from tsfm_pilot.models import MODELS, POOL  # noqa: E402


def main() -> None:
    names = sys.argv[1:] or POOL + ["chronos-3-base"]
    for name in names:
        spec = MODELS[name]
        if spec.family == "lightgbm":
            continue
        for attempt in range(1, 11):
            try:
                t0 = time.monotonic()
                path = snapshot_download(spec.path)
                print(f"{name}: ready in {time.monotonic() - t0:.0f}s at {path}", flush=True)
                break
            except Exception as exc:  # network stalls surface as various exception types
                print(f"{name}: attempt {attempt} failed ({type(exc).__name__}: {exc}); retrying", flush=True)
                time.sleep(min(60, 5 * attempt))
        else:
            raise SystemExit(f"{name}: download failed after 10 attempts")


if __name__ == "__main__":
    main()
