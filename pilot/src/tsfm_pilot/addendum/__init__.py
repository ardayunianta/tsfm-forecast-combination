"""Pre-specified exploratory analyses of ADDENDUM_PLAN.md (frozen 2026-12-16 17:59 UTC).

Nothing here changes the frozen confirmatory code; it only imports it. The constants below are the ones the plan
fixes. Code in this package is debugged on the six pilot tasks only; `scripts/addendum.py` refuses any other task
until every file in ADDENDUM_FILES is hashed in ADDENDUM_CODE.sha256 and the hashes check out.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

POOL: list[str] = ["chronos-3-small", "chronos-2", "timestral-209m"]
COMPARATOR = "chronos-3-base"
LEVELS: tuple[float, ...] = (0.8, 0.9, 0.98)

DELTA = 0.02  # equivalence margin on the SQL ratio
EPSILON: dict[float, float] = {0.8: 0.02, 0.9: 0.02, 0.98: 0.01}  # coverage tolerance
GATE_TAU = 0.0  # combine when D_hat - G_hat > GATE_TAU
HOUR_BLOCK = 4  # hours per Mondrian block: 00-04, ..., 20-24
SEED = 0
BOOT_REPS = 2000
ALPHA = 0.05

# LA-CP constants fixed in the plan
FROZEN_GAMMA = 0.05  # the frozen ACI step at 80%
MIN_SCORES = 50  # frozen neighbourhood size; also the Mondrian borrowing threshold
GPD_THRESHOLD_Q = 0.9  # the generalised Pareto tail is fitted above this score quantile
AGACI_GAMMAS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05)
# Implementation detail not fixed in the plan (stated in the code freeze log): the GPD tail needs at least this
# many exceedances; with fewer, the empirical conformal quantile is used.
GPD_MIN_EXCEEDANCES = 10

ADDENDUM_FILES: list[str] = [
    "src/tsfm_pilot/addendum/__init__.py",
    "src/tsfm_pilot/addendum/data.py",
    "src/tsfm_pilot/addendum/scores.py",
    "src/tsfm_pilot/addendum/decomposition.py",
    "src/tsfm_pilot/addendum/lacp.py",
    "src/tsfm_pilot/addendum/diagnostics.py",
    "src/tsfm_pilot/addendum/online.py",
    "src/tsfm_pilot/addendum/family.py",
    "src/tsfm_pilot/addendum/baselines.py",
    "src/tsfm_pilot/addendum/a7.py",
    "scripts/addendum.py",
    "scripts/addendum_baselines.py",
]
CODE_HASHES = ROOT / "ADDENDUM_CODE.sha256"


def verify_code_freeze() -> tuple[bool, str]:
    """True when ADDENDUM_CODE.sha256 lists every addendum file with a matching SHA-256."""
    if not CODE_HASHES.exists():
        return False, f"{CODE_HASHES.name} does not exist: the addendum code is not frozen"
    listed = {}
    for line in CODE_HASHES.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            listed[name.strip().lstrip("*")] = digest
    missing = [f for f in ADDENDUM_FILES if f not in listed]
    if missing:
        return False, f"{CODE_HASHES.name} does not list {missing}"
    for f in ADDENDUM_FILES:
        if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != listed[f]:
            return False, f"{f} changed after the code freeze"
    return True, "addendum code matches ADDENDUM_CODE.sha256"
