# Approximation and estimation in forecast combination

Code, frozen analysis plans and result files for the paper

> **Approximation and Estimation in Forecast Combination: When Can Smaller Time-Series Foundation Models Beat a
> Larger One?** Arda Yunianta, King Abdulaziz University (manuscript, 2026)

The study asks whether a pool of three smaller zero-shot forecasting models beats one larger model of the same total
size. The pool is Chronos-3 Small (155.6M parameters), Chronos-2 (119.5M) and Timestral-209M (209.3M), 484.4M
together; the single model is Chronos-3 Base (473.4M). All runs use the 18 fev-bench energy and weather tasks that
have covariates, with the benchmark's official windows and metric (scaled quantile loss, SQL).

- **Confirmatory test.** Six tasks were used as a pilot. The hypotheses, tests and decision rule for the other 12
  tasks were then frozen (`pilot/ANALYSIS_PLAN.md`, hashes in `pilot/ANALYSIS_PLAN.sha256`) before those tasks were
  forecast.
- **Pre-specified exploratory analyses.** Planned and frozen before scoring (`pilot/ADDENDUM_PLAN.md`); the code
  was frozen too (`pilot/ADDENDUM_CODE.sha256`). Deviations are listed in `pilot/ADDENDUM_DEVIATIONS.md`.
- **Post-hoc analysis.** The approximation–estimation account of the paper was planned after the confirmatory
  result was known (`pilot/posthoc/PHASE_PLAN.md`, hashed in stages with time stamps) and is labelled post hoc in
  the paper.

## Contents

| Path | What it is |
|---|---|
| `pilot/src/tsfm_pilot/` | Task loading, model wrappers, combiners (median, quantile averaging, linear pool, best-past, greedy), conformal methods (split, CQR, ACI), metrics, statistics, the confirmatory tests (`confirm.py`) and the exploratory analyses (`addendum/`) |
| `pilot/scripts/` | Forecasting, evaluation and addendum entry points |
| `pilot/posthoc/phase.py` | The post-hoc approximation–estimation analysis (uses the helper module `pilot/cgdp/core.py`) |
| `pilot/tests/` | Unit tests (`pytest`) |
| `pilot/configs/` | fev-bench task settings and the published fev-bench results the runs were checked against |
| `pilot/kaggle/` | Bundle builder, GPU job script and logs of the Kaggle runs (2 × NVIDIA T4) |
| `pilot/results/` | Every result file the paper's tables and figures are built from: six-task pilot (`results/`), 18-task run (`results/full18/`), exploratory analyses (`results/addendum/`, pilot in `results/addendum_pilot/`) and post-hoc analysis (`results/posthoc_phase/`), plus the run logs |
| `pilot/addendum_snapshots/` | Copy of the addendum code taken before scoring |
| `pilot/addendum_env/` | `pip freeze` of both environments and the hash of the epftoolbox file that ran |
| `paper/make_tables.py`, `paper/make_figures.py` | Build the paper's LaTeX tables and figures from `pilot/results/` |
| `pilot/README.md` | The working notes kept during the study (timings, memory limits, design choices), left as they were |

Not included: the forecast caches (about 1 GB of `.npz` files, rebuilt by the scripts), the model weights
(downloaded from Hugging Face), Kaggle credentials and output archives, and epftoolbox's published forecasts (GNU AGPL
v3; fetched by `pilot/scripts/fetch_epftoolbox_forecasts.sh`).

## Check the frozen plans

Each frozen file can be checked against the hashes recorded before the data it governs were seen:

```bash
cd pilot
shasum -a 256 -c ANALYSIS_PLAN.sha256
shasum -a 256 -c ADDENDUM_PLAN.sha256
grep -v epftoolbox_forecasts ADDENDUM_CODE.sha256 | shasum -a 256 -c -
cd posthoc && grep -E '^[0-9a-f]{64} ' PHASE_PLAN.sha256 | tail -1 | shasum -a 256 -c - && cd ..
```

`ADDENDUM_CODE.sha256` also lists the epftoolbox forecast files; `scripts/fetch_epftoolbox_forecasts.sh` checks
those after downloading them. `posthoc/PHASE_PLAN.sha256` records each stage of the post-hoc plan with its time;
the last line is the plan as it stands.

## Rebuild the tables and figures without running any model

The result files are in the repository, so the paper's tables and figures can be rebuilt directly:

```bash
cd pilot
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q
cd ../paper
../pilot/.venv/bin/python make_tables.py
../pilot/.venv/bin/python make_figures.py
```

## Reproduce the forecasts and analyses

The study used Python 3.13.5 and PyTorch 2.14.1 (`pilot/requirements.txt` has the exact versions). The fev-bench
data and the model weights are downloaded from Hugging Face on first use. Chronos-3 Base on all 18 tasks needs a CUDA
GPU; the six pilot tasks run on an Apple M2 Pro with 16 GB (see `pilot/README.md` for timings).

```bash
cd pilot
zsh scripts/run_pilot.sh                                                     # six pilot tasks, resumable
.venv/bin/python scripts/run_forecasts.py --model chronos-3-base --tasks all --device cuda   # one model, all 18 tasks
.venv/bin/python scripts/run_forecasts.py --model lightgbm-q --tasks all
.venv/bin/python scripts/evaluate_pilot.py --tasks all --extra lightgbm-q --out results/full18
```

Repeat `run_forecasts.py` for `chronos-3-small`, `chronos-2` and `timestral-209m`. `pilot/kaggle/README.md` shows how
the 18-task forecasts were run on Kaggle.

The exploratory baselines (AutoETS, MSTL, LEAR) need pandas < 3, so they run in a second environment:

```bash
cd pilot
python3.13 -m venv .venv-stats
.venv-stats/bin/pip install -r requirements-stats.txt
git clone https://github.com/jeslago/epftoolbox /tmp/epftoolbox
git -C /tmp/epftoolbox checkout 47d6e0629f65ebd19d3c12cb5689dbad0c2ea078
.venv-stats/bin/pip install --no-deps --ignore-requires-python /tmp/epftoolbox
.venv-stats/bin/pip install -e . --no-deps
sh scripts/fetch_epftoolbox_forecasts.sh
.venv-stats/bin/python scripts/addendum_baselines.py --tasks all
.venv/bin/python scripts/addendum.py --tasks all
.venv/bin/python posthoc/phase.py
```

## Licences

- **This code:** Apache License 2.0 (`LICENSE`). `pilot/src/tsfm_pilot/vendor/fev_timestral.py` is adapted from
  fev (Apache-2.0); its header lists the changes.
- **Models:** Chronos-2 and Chronos-3 are Apache-2.0. Timestral-209M is under a modified MIT licence with a revenue
  cap: read it before you run or publish results with Timestral.
- **Third-party software:** statsforecast is Apache-2.0. epftoolbox is GNU AGPL v3; it is installed, not copied
  here, and its published forecasts are fetched, not redistributed.
- **Data:** fev-bench tasks are used under the licences of their original datasets, listed on the fev-bench dataset
  cards.

## Author

Arda Yunianta, Faculty of Computing and Information Technology, King Abdulaziz University, Rabigh 21911, Saudi
Arabia. E-mail: ardayunianta2@gmail.com. ORCID: [0000-0002-4732-1026](https://orcid.org/0000-0002-4732-1026).

## Citation

The paper is not yet published. Until it is, please cite it as a manuscript; the published reference will replace
this entry.

```bibtex
@unpublished{yunianta2026approximation,
  author = {Yunianta, Arda},
  title  = {Approximation and Estimation in Forecast Combination: When Can Smaller Time-Series Foundation
            Models Beat a Larger One?},
  note   = {Manuscript. Code and results: https://github.com/ardayunianta/tsfm-forecast-combination},
  year   = {2026}
}
```
