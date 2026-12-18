# Pilot: do parameter-matched TSFM ensembles still pay after Chronos-3?

This folder sets up the first experiment from `reports/Transformer and ensemble topics verified.md`. It tests
whether a pool of three zero-shot forecasting models beats one larger model of the same total size. The pool is
Chronos-3 Small (155.6M), Chronos-2 (119.5M) and Timestral-209M (209.3M), 484.4M in total; the single model is
Chronos-3 Base (473.4M). It also tests whether conformal recalibration fixes interval coverage. Everything runs on
fev-bench energy and weather tasks that have covariates, with the benchmark's official windows and metric (SQL).

## Status (16 Dec 2026)

| Piece | State |
|---|---|
| Environment (`.venv`, Python 3.13, torch 2.14.1 with MPS) | installed |
| 18 fev-bench energy/weather covariate tasks | load with official settings (`configs/fev_bench_tasks.yaml`) |
| Chronos-3 Small, Chronos-2 on the Apple GPU | run; SQL matches the published fev-bench numbers to 4 decimals on `epf_de` and `entsoe_1H` |
| Timestral-209M, Chronos-3 Base on the Apple GPU | run; SQL matches the published numbers on `epf_de` and `entsoe_1H` |
| Quantile LightGBM baseline (H4) | runs; SQL 0.596 on `epf_de` |
| Combiners, conformal wrappers, metrics, statistics | written; 23 unit tests pass |
| End-to-end evaluation | smoke-tested on `epf_de` with the real pool, Chronos-3 Base and LightGBM |
| Pilot run (six tasks) | done 13:24 UTC; every model reproduces the published SQL; H1 and H4 failed, H2 reversed, H3 half holds (`results/summary.md`, `results/h3_tests.md`) |
| Analysis plan for the 18-task run | frozen 13:36 UTC (`ANALYSIS_PLAN.md`, tests in `src/tsfm_pilot/confirm.py`, checksums in `ANALYSIS_PLAN.sha256`) |
| 18-task forecasts | foundation models on Kaggle T4 x2 (`kaggle/README.md`); LightGBM on the Mac |

## Run it

```bash
cd pilot
zsh scripts/run_pilot.sh          # six pilot tasks: downloads, forecasts, evaluation; resumable
```

The script runs each model in its own process and caches every forecast under `cache/<task>/<model>.npz`. A rerun
skips what is cached. Results land in `results/` and the hypothesis tables in `results/summary.md`.

Single steps:

```bash
.venv/bin/python scripts/download_models.py                                   # weights, with retries
.venv/bin/python scripts/fetch_weights.py timestral-209m chronos-3-base       # curl fallback if the download hangs
.venv/bin/python scripts/run_forecasts.py --model chronos-3-small --tasks epf_de --device mps
.venv/bin/python scripts/run_forecasts.py --model lightgbm-q --tasks pilot
.venv/bin/python scripts/evaluate_pilot.py --tasks pilot --extra lightgbm-q
.venv/bin/python -m pytest -q
```

`--tasks` takes task names, `pilot` (the six below) or `all` (the 18 tasks).

### Addendum (pre-specified exploratory analyses, `ADDENDUM_PLAN.md`)

The A7 baselines need statsforecast, which requires pandas < 3, so they run in a second environment, `.venv-stats`
(statsforecast 2.1.1, scikit-learn 1.10.0, pandas 2.3.3, fev 0.11.0, and epftoolbox at commit `47d6e06` installed
without TensorFlow). The frozen code's `.venv` is unchanged. Baseline forecasts go to `cache_addendum/`, never to
`cache/`.

```bash
.venv-stats/bin/python scripts/addendum_baselines.py --tasks pilot   # AutoETS, MSTL, LEAR forecasts (~20 min)
.venv/bin/python scripts/addendum.py --tasks pilot                    # every addendum analysis, including A7
```

Both scripts refuse any non-pilot task until `ADDENDUM_CODE.sha256` exists and matches the code. Deviations,
interpretations and the freeze record are in `ADDENDUM_DEVIATIONS.md` (the plan itself is read-only).

Pilot tasks: `entsoe_1H`, `epf_de`, `epf_np`, `proenfo_gfc14`, `solar_with_weather_1H`, `kdd_cup_2022_1D`
(one ENTSO-E load task, two electricity-price markets, one GEFCom load task, one solar task with weather, one wind
farm task). The wind task was `kdd_cup_2022_30T` until it ran out of memory on the Mac (see the memory note below).
Six tasks are the minimum at which the exact two-sided Wilcoxon test can reach p < 0.05 (its smallest p is 0.031).

## Measured timings (Apple M2 Pro, 16 GB)

Inference time over all evaluation windows of a task, fp32, Chronos batch size 128, no `torch.compile`. Peak memory
is the process's peak footprint from `/usr/bin/time -l`. Every run reproduces the published fev-bench SQL to 4
decimals, except Chronos-2 on `kdd_cup_2022_30T` (0.4380 against 0.4389).

| Model | Device | `epf_de` (1 series) | `entsoe_1H` (6 series) | SQL `epf_de` / `entsoe_1H` | Peak memory |
|---|---|---|---|---|---|
| Chronos-3 Small | MPS | 48 s | 280 s | 0.4170 / 0.2614 | not measured |
| Chronos-3 Small | CPU | 72 s | not run | 0.4170 | not measured |
| Chronos-2 | MPS | 4.9 s | 23 s | 0.4911 / 0.4293 | not measured |
| Timestral-209M | MPS | 49 s | 396 s | 0.4805 / 0.2983 | 4.8 GB (`entsoe_1H`) |
| Chronos-3 Base | MPS | 146 s | 846 s | 0.4206 / 0.2433 | 3.8 GB / 8.8 GB |
| Timestral-28M (code-path check, not in the pool) | MPS / CPU | 11 s / 28 s | not run | 0.4779 | not measured |
| LightGBM quantile (21 models per window) | CPU | 332 s | 559 s | 0.5962 / 0.5226 (no published equivalent) | not measured |

The Apple GPU is about 1.5x (Chronos-3 Small) to 2.5x (Timestral-28M) faster than the CPU. Compared with the
published L40S times, the M2 Pro GPU is slower by about 4x (Chronos-2), 14x (Timestral-209M), 32x (Chronos-3 Small)
and 39x (Chronos-3 Base). Chronos-3 reads up to 32,768 past steps, four times as many as Chronos-2, and without a
CUDA flash-attention kernel that costs far more.

**Estimated runtime of the pilot** (six tasks, with `kdd_cup_2022_1D`), from those ratios: about 1 h left after
the first run on 16 Dec 2026, which cached `epf_de` and `entsoe_1H` for every model and four more tasks for
Chronos-2 and Chronos-3 Small. For all 18 tasks the
foundation models alone would need about 19 h here (Chronos-3 Base about 11 h), so the scaled study is better run
on a rented CUDA GPU.

**Memory: `kdd_cup_2022_30T` does not fit in 16 GB.** (134 wind turbines, 10 variates each.) Chronos-2 finished it
in 668 s, but Chronos-3 Small grew to 15 GB and swapped at about 95 MB/s, so the run was stopped after 24 min.
Chronos forecasts each batch of 128 series jointly (`cross_learning`, as in the published runs), so lowering the
batch size would change the results, not just the memory. The task (and `kdd_cup_2022_10T`, which is larger) belongs
on a CUDA GPU with 24 GB or more; the pilot uses the daily `kdd_cup_2022_1D` instead.

## What the evaluation computes

`scripts/evaluate_pilot.py` reads the cache and writes:

- `windows.csv`: per forecast and evaluated window: SQL on the official nine quantiles (the fev-bench metric),
  SQL on the 21-level grid, MASE, and coverage, scaled interval score (MSIS-style) and scaled width at 80%, 90% and
  98%.
- Combiners over the pool: `ens_median` (per-quantile median), `ens_mean` (quantile averaging), `ens_pool`
  (linear pool: quantiles of the mixture distribution), `best_past` (the member with the lowest loss on earlier
  windows), `ens_greedy` (Caruana forward selection with replacement, 100 steps, fit on earlier windows only).
- `conformal.csv`, `coverage_h.csv`: `raw`, `split` (around the median), `cqr` and `aci` intervals, calibrated
  on earlier windows only; coverage per horizon step.
- `correlations.csv`: correlation of scaled median errors between models (H2); `weights.csv`: greedy weights.
- `summary.md`: H1 (ensemble vs Chronos-3 Base: per-task paired bootstrap over windows, Wilcoxon across tasks,
  geometric-mean SQL ratio), H2, H3 (coverage over the last third of the horizon), H4 (pool with and without
  LightGBM on the electricity-price tasks), and a check of each model's SQL against the published leaderboard.

The hypotheses and the decision rule are those of the report: scale up if H1 or H3 holds at p < 0.05; write a
coverage paper if only H3 holds; write a compute-audited negative result if both fail.

## Design choices and deviations from the report

- **Quantile grid.** All models output 21 levels: 0.01, 0.05, 0.10, ..., 0.95, 0.99, the grid Chronos-2 and
  Timestral produce natively (Chronos-3's 103 levels include it). The grid has no 0.025 or 0.975 level, so the
  report's 95% interval is replaced by 80%, 90% and 98% intervals.
- **Evaluated windows.** The first quarter of each task's windows (5 of 20, 2 of 10 or 11) is kept as past data
  for the learned combiners and as calibration data for conformal methods. Every method, single models included,
  is compared on the same remaining windows. fev's windows are consecutive and do not overlap (step = horizon) on
  all 18 tasks, so calibrating on earlier windows leaks nothing. A separate table gives SQL over all windows for
  the leaderboard check.
- **Conformal details.** Scores are divided by each series' seasonal scale so items can be pooled. A single-series
  task gives few scores per horizon step, so scores from neighbouring steps are pooled until at least 50 are
  available (enough for a 98% quantile). ACI uses step size 0.05, much larger than the 0.005 of Gibbs and Candès,
  because a task has only 15 or fewer evaluated windows. When ACI asks for a level above 1, the largest
  calibration score is used instead of an infinite interval.
- **LightGBM.** The fev-bench LightGBM entry is a point forecast (all quantiles equal), so `baselines.py`
  implements a covariate-aware quantile LightGBM (direct, global, one model per quantile, retrained at every
  cutoff). Its settings are fixed, not tuned.
- **PatchTST, TFT, DeepAR, CatBoost.** Not rerun. Their published fev-bench results are in
  `configs/fev_results/` for reference.
- **Apple GPU fixes** in `models.py`. MPS has no float64, and transformers 5.x aborts when it loads weights
  straight onto MPS. So the Chronos weights load on the CPU and then move to MPS. Three small float64 steps run on
  the CPU and their results move back: Chronos-3's context-scale features, and Timestral's causal running
  statistics and refine frames. None of them uses model weights, so the values are the same as on CUDA. The
  vendored fev wrapper moves Timestral's output to the CPU before its float64 cast. Checks: Chronos-3 Small gives
  identical forecasts on MPS and CPU (error correlation 1.000), and every MPS run so far reproduces the published
  SQL to 4 decimals.
- **Timestral batch size on MPS.** fev's wrapper packs all windows of a task into one forward pass (a budget of
  2^23 rows x time steps), which took Timestral-209M to 17 GB on this 16 GB Mac and stalled it in swap. On MPS
  the budget is 2^19 (`TIMESTRAL_MPS_BATCH_BUDGET` in `models.py`). Items are forecast independently, so only
  memory and speed change: SQL on `epf_de` still equals the published 0.4805.
- **LightGBM on macOS** needs libomp; `scripts/fix_lightgbm_macos.sh` points the venv's LightGBM at the copy that
  PyTorch ships, without Homebrew. Rerun it after reinstalling lightgbm.
- **No text steering.** None of the 18 tasks has text columns, so Chronos-3 runs without text, as in the published
  results.

## Licences

- Chronos-2 and Chronos-3 weights and code: Apache-2.0. fev and its Timestral wrapper
  (`src/tsfm_pilot/vendor/fev_timestral.py`, adapted): Apache-2.0.
- statsforecast (A7): Apache-2.0. **epftoolbox (A7, LEAR): GNU AGPL v3.** It is installed as a dependency and
  not copied into this code; at run time `addendum/baselines.py` subclasses its LEAR class and replaces the
  scikit-learn class its module uses. The published
  forecast files in `configs/epftoolbox_forecasts/` come from its repository: check the AGPL terms before
  redistributing them with the code.
- **Timestral-209M: Modified MIT with a revenue cap.** The licence grants no rights if the monthly revenue of your
  company, or of your employer, exceeded $20 million in the preceding month. That also covers derivatives and
  combined works, which would include an ensemble that contains Timestral. Check this for your employer before
  you run or publish results with Timestral. If it applies, ask Mistral for a licence or replace Timestral in the
  pool (for example with TiRex-2 or TimesFM-2.5, which are on the extended list).

## Still to do before the full run (step 0 of the report)

- Read the full texts of Foundation-MoE and TFB-2. Look again for the fuel-demand routing paper, which was not found.
- Search arXiv for Chronos-3 ensemble papers posted since 6 Dec 2026, in case of a scoop.

## Layout

```
configs/      fev-bench task file, published per-task results of 17 models
src/tsfm_pilot/
  tasks.py       the 18 tasks and the pilot subset
  models.py      model registry and loaders (Chronos-2/3, Timestral, LightGBM)
  baselines.py   quantile LightGBM
  cache.py       forecast and ground-truth cache
  metrics.py     SQL and MASE via fev, coverage, interval score
  combiners.py   median, quantile averaging, linear pool, best-on-past, greedy selection
  conformal.py   split, CQR, ACI
  evaluate.py    per-task evaluation
  stats.py       paired bootstrap, Wilcoxon, geometric-mean ratio
  vendor/        fev's Timestral wrapper (Apache-2.0)
scripts/      run_pilot.sh, run_forecasts.py, evaluate_pilot.py, download and fix-up helpers
tests/        unit tests on synthetic data with known answers
cache/        cached forecasts (created by runs)
results/      timings, logs, CSVs and summary.md
```
