"""Fallback weight download with curl (resumable, checksum-verified) for when the Hugging Face Xet client stalls.

    python scripts/fetch_weights.py timestral-209m chronos-3-base

For each model: small files come through huggingface_hub; model.safetensors comes through plain HTTPS with curl,
resuming any partial file, and is installed into the normal Hugging Face cache only if its SHA-256 matches the
checksum the Hub publishes. Afterwards `from_pretrained` finds it as if huggingface_hub had downloaded it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import constants, snapshot_download  # noqa: E402

from tsfm_pilot.models import MODELS  # noqa: E402

WEIGHTS = "model.safetensors"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> None:
    repo = MODELS[name].path
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60) as r:
        info = json.load(r)
    rev = info["sha"]
    weights = next(s for s in info["siblings"] if s["rfilename"] == WEIGHTS)
    expected, size = weights["lfs"]["sha256"], weights["size"]

    # everything except the weights (config, licence, README) through huggingface_hub
    snapshot_download(repo, revision=rev, ignore_patterns=[WEIGHTS])

    cache = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    blob = cache / "blobs" / expected
    link = cache / "snapshots" / rev / WEIGHTS
    if not blob.exists():
        part = blob.with_name(expected + ".curlpart")
        if not part.exists():  # reuse the largest partial file an earlier download left, if any
            partials = sorted(cache.glob(f"blobs/{expected}.*.incomplete"), key=lambda p: p.stat().st_size)
            if partials and partials[-1].stat().st_size > 0:
                shutil.copyfile(partials[-1], part)
                print(f"{name}: resuming from {part.stat().st_size / 1e6:.0f} MB", flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{WEIGHTS}"
        for attempt in range(1, 21):
            done = subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "--speed-limit", "1000", "--speed-time", "60",
                                   "-o", str(part), url]).returncode == 0
            have = part.stat().st_size if part.exists() else 0
            print(f"{name}: attempt {attempt}, {have / 1e6:.0f} of {size / 1e6:.0f} MB", flush=True)
            if done and have == size:
                break
        else:
            raise SystemExit(f"{name}: download incomplete")
        digest = sha256(part)
        if digest != expected:
            part.unlink()
            raise SystemExit(f"{name}: checksum mismatch ({digest}); partial file removed, run again")
        part.rename(blob)
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(Path("../../blobs") / expected)
    (cache / "refs").mkdir(exist_ok=True)
    (cache / "refs" / "main").write_text(rev)
    print(f"{name}: verified and installed ({size / 1e6:.0f} MB, sha256 {expected[:12]}...)", flush=True)


if __name__ == "__main__":
    for model in sys.argv[1:]:
        fetch(model)
