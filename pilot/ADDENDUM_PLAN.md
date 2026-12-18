# Addendum analysis plan: pre-specified exploratory analyses

**Status: frozen 2026-12-16 at 17:59 UTC.** Drafted at 17:55 UTC. At both times the frozen plan
(`ANALYSIS_PLAN.md`) had not yet been run on the twelve held-out tasks: `results/full18/` did not exist. The
SHA-256 of this file is in `ADDENDUM_PLAN.sha256`. Any later change goes under [Deviations](#deviations).

## Relation to the frozen plan

- **Nothing changes in the frozen plan.** This addendum changes none of its tasks, forecasts, tests, families,
  decision rule or pinned code. Its results never feed that decision rule.
- **Every analysis here is exploratory.** The tests below form their own family, A. The paper reports them as
  "pre-specified exploratory analyses", separate from the confirmatory results.
- **Purpose.** These analyses answer the questions a referee is likely to ask after the confirmatory run:
  - Why does, or does not, the ensemble beat Chronos-3 Base? (A1–A3)
  - Is "no significant gain" the same as "no gain worth having"? (A1, A2)
  - Do modern conformal methods fix what fixed-step ACI does not, at 98% and by time of day? (A4, A5)
  - How do the models compare with standard statistical and price-forecasting baselines? (A7)
  - Does the comparison change across decision costs? (A8)

## State at drafting

- **Seen:**
  - **The pilot's results on six tasks.** These shaped this addendum, as they shaped the frozen plan. Two pilot
    values are used directly: the 2.3% gap in SQL between Chronos-3 Small and Chronos-3 Base, and the ACI failure at
    98%.
  - **Per-model SQL on held-out tasks.** The Kaggle logs (`kaggle/runs/full18/gpu0.log`, `gpu1.log`) printed the
    SQL of every foundation-model forecast on each held-out task. These values equal the public fev-bench scores in
    `configs/fev_results` to within 0.0010.
  - **LightGBM SQL on held-out tasks, not public.** The Mac run log (`results/log_lgbm_full18.txt`) printed
    LightGBM's SQL per held-out task, and some or all of these lines were read while the run was being monitored.
    They include `uci_air_quality_1D` 1.3612, `kdd_cup_2022_30T` 0.6690 and `kdd_cup_2022_10T` 0.7066.
    - This also matters for the frozen plan, whose "state at freeze" says the entsoe LightGBM scores were not looked
      at. The paper should disclose it.
- **Not computed for any held-out task:** any combiner, error correlation, disagreement term, coverage, conformal
  interval or interval score.
- **Still running:** Chronos-3 Base on `kdd_cup_2022_10T` was being re-run under the frozen plan's re-run rule. Its
  first attempt ran out of GPU memory.

## Ground rules

1. **Development on pilot tasks only.**
   - Addendum code is written and debugged with `--tasks pilot`.
   - The pilot is used to find bugs, not to choose between variants. Every constant is fixed in this text.
   - A change prompted by the pilot is entered under [Deviations](#deviations) before the code is frozen.
2. **One run on the held-out tasks.**
   - Before the code touches a held-out task, its files are hashed into `ADDENDUM_CODE.sha256` and the time is
     recorded under [Freeze record](#freeze-record).
   - The code then runs once, on all 18 tasks.
3. **Same inputs as the frozen plan.**
   - **Data:** the same cached forecasts, quantile grid (21 levels, 0.01 to 0.99), windows and burn-in
     (`max(2, W // 4)`).
   - **Scaling:** the same seasonal scale (`robust_scale`), conformal score definitions and SQL (9 levels,
     0.1 to 0.9).
   - **No new inference:** no new foundation-model forecasts, except the optional A10.
4. **Task sets.**
   - **Tests in family A:** use the 12 held-out tasks, under the same missing-data and re-run rules as the frozen
     plan.
   - **Description:** every analysis is also reported on all 18 tasks.
   - **Hour-of-day analyses:** skip the daily tasks.
5. **Learned components see only the past.**
   - Anything learned from data (online weights, the gate, conformal state) uses only windows before the one it
     forecasts.
   - Its state is updated after each window, as in the frozen plan's best-on-past and greedy combiners.
6. **Fixed randomness.** Bootstrap resampling uses seed 0 and 2,000 replicates, resampling whole windows.

## Constants fixed from the pilot

| Constant | Value | Reason |
|---|---|---|
| Equivalence margin δ on the SQL ratio | 2% | The pilot's gap between Chronos-3 Small and Chronos-3 Base was 2.3%, so tripling one model's size bought about 2%. A smaller gain would not justify running three models. Rounded down, which makes the claim harder to establish. |
| Coverage tolerance ε | 2 pp at 80% and 90%; 1 pp at 98% | 2 pp was the pilot's descriptive tolerance. At 98% the nominal miss rate is 2%, so 2 pp would accept either no misses or twice as many. |
| Gate threshold τ | 0 | Combine when estimated disagreement exceeds the estimated accuracy gap (A3). |
| Hour blocks | Six blocks of four hours: 00–04, 04–08, …, 20–24 | Fine enough to show time-of-day failures, coarse enough to hold enough conformal scores. Timestamps are used as stored in each dataset. |
| Horizon blocks | Thirds of the horizon | The frozen plan's "long horizon" is the last third. |

## A1–A3: why the ensemble does or does not pay

### A1. Equivalence: median ensemble against Chronos-3 Base

- **Statistic:** per task, the log ratio of SQLs over evaluated windows,
  r = log(SQL of the median ensemble / SQL of Chronos-3 Base).
- **Non-superiority test:** exact one-sided Wilcoxon signed-rank test of the shifted values r − log(1 − δ).
  - The null hypothesis is that the ensemble is at least δ better.
  - Rejecting it supports "the ensemble's gain is smaller than 2%".
- **Equivalence (descriptive):** a two one-sided tests (TOST) version with the margin [1 − δ, 1 + δ].
- **Interval:** the geometric-mean ratio with a 95% bootstrap interval over tasks.
- **Per-task comparisons (descriptive):** a Diebold–Mariano test on the window-level SQL differences, with the
  Harvey–Leybourne–Newbold small-sample correction. These per-task tests are not corrected for multiplicity.

### A2. Exact loss decomposition and an ex-ante bound

**Decomposition for the quantile-averaged ensemble (descriptive).**
- Take one quantile level τ, an outcome y and member quantiles q_i with equal weights w_i = 1/M. Their mean is
  q̄ = Σ w_i q_i.
- Write the pinball loss as ρ_τ(u) = ½|u| + (τ − ½)u. Its linear part averages exactly, so
  ρ_τ(y − q̄) = Σ w_i ρ_τ(y − q_i) − A, where A = ½(Σ w_i |y − q_i| − |y − q̄|).
  - A is never negative.
  - A is positive only when y lies inside the range of the member quantiles.
- Dividing by the seasonal scale and averaging over levels, steps, series and windows keeps the identity. Hence
  SQL(mean ensemble) − SQL(Chronos-3 Base) = G − D, where:
  - G = Σ w_i SQL(member i) − SQL(Chronos-3 Base) is the accuracy gap;
  - D is the scaled average of A, the disagreement term.
- **Reported per task:** G, D and D / SQL(Chronos-3 Base), with a scatter plot of D against G and the 45° line.
- This is an exact accounting identity, not a prediction. It shows how large disagreement is next to the accuracy
  gap.

**Linear pool (descriptive).**
- The identity is CRPS(pool) = Σ w_i CRPS(F_i) − Σ_{i<j} w_i w_j ∫(F_i − F_j)².
- The disagreement term does not depend on the outcome.
- CRPS and the integrals are computed on the piecewise-linear CDFs that `combiners.py` already builds from the
  21-level grid, with extended tails.

**Median ensemble (descriptive).** The median ensemble used in H1 has no identity with a guaranteed sign. Its
combination term C = Σ w_i SQL(member i) − SQL(median ensemble) is reported next to D, and C may be negative.

**Ex-ante bound (descriptive).**
- At each evaluated window, take the windows before it.
- Estimate the covariance Σ̂ of the scaled median errors of the three pool members and the error SD of Chronos-3
  Base, using the same errors as H2.
- If errors are zero-mean Gaussian, the expected pinball loss at every level is proportional to the SD. The
  predicted ratio of the equal-weight average to Chronos-3 Base is therefore sqrt(w′Σ̂w) / σ̂(Chronos-3 Base).
- **Reported:**
  - the Spearman correlation between predicted and realised ratios (mean ensemble over Chronos-3 Base) across
    tasks;
  - the number of tasks where both fall on the same side of 1;
  - the equicorrelated closed form 1 − sqrt((1 + (M − 1)ρ) / M), for reference.

### A3. Combine-or-not gate

- **Rule:** at each evaluated window, estimate D̂ and Ĝ for the mean ensemble from the earlier windows.
  - If D̂ − Ĝ > τ (τ = 0), forecast with the mean ensemble.
  - Otherwise, forecast with Chronos-3 Base.
- **Reported:**
  - the gate's SQL against Chronos-3 Base, the mean ensemble and the median ensemble;
  - how often it chose to combine;
  - its regret against the per-task oracle that knows which of the two options has the lower SQL over the
    evaluated windows.
- No test is planned for the gate. The theory predicts it will mostly choose Chronos-3 Base, so a test of
  "gate < Chronos-3 Base" would not inform anything.

## A4–A5: conformal methods tuned to the interval level and conditional coverage

### A4. Level-aware conformal layer (LA-CP)

LA-CP is one composite method. Each component is fixed here and ablated in A4-abl.

| Component | Rule |
|---|---|
| Step size | ACI with a step proportional to the miss rate: γ_c = 0.05 × (1 − c) / 0.2. This gives 0.05 at 80% (the frozen value), 0.025 at 90% and 0.005 at 98%. |
| Two-sided scores | Separate lower and upper CQR scores, each calibrated at its own tail level. |
| Score pooling at 98% | At 98%, each conformal quantile uses the scores pooled across all horizon steps of the earlier windows, instead of growing a neighbourhood to 50 scores. |
| Tail model | When the pooled scores still number fewer than 20 / (1 − c) per tail, the score quantile comes from a generalised Pareto tail. It is fitted by maximum likelihood (`scipy.stats.genpareto`) to the scores above their 90th percentile. |
| Hour blocks (Mondrian) | On tasks with steps shorter than a day, scores are calibrated separately within each four-hour block. Blocks with fewer than 50 scores borrow scores from the adjacent blocks. |

- **Applied to:** Chronos-3 Base and the median ensemble, at 80%, 90% and 98%.
- **Bounds that cannot be computed:** handled as in the frozen code, by capping at the largest score.
- **Reported in every case:** mean width and MSIS, next to coverage, so that a coverage gain cannot hide unbounded
  widths.
- **A4-abl (descriptive):** each component removed in turn. Alongside, the AgACI variant: the same CQR scores and
  the step-size grid {0.001, 0.005, 0.01, 0.05}, aggregated online with Bernstein online aggregation (BOA) on the
  pinball loss of each bound.

### A5. Conditional coverage diagnostics (descriptive)

Reported for Chronos-3 Base and the median ensemble, each raw, with the frozen ACI and with LA-CP, at all three
levels:
- **Coverage by block:** coverage error by hour block, by horizon third and by tercile of one covariate. The
  covariate is the known-future covariate with the largest absolute Spearman correlation with the target over
  window 0's training data. Ties go to the first listed.
- **Each tail:** the miss rates above and below the interval, separately.
- **Quantile-bin histogram:** the share of outcomes in each of the 22 bins between grid levels, against the bins'
  nominal probabilities.
- **Clustered misses:** the Christoffersen independence test on the 80% miss sequence along the horizon. Transition
  counts are pooled over series and windows; p-values are reported, not tested.
- **Uncertainty:** block-bootstrap 95% intervals for every coverage figure.

**Pre-specified expectation (C8).** Recalibration fixes marginal coverage. Neither combining nor marginal
recalibration fixes coverage by hour block or in a single tail.
- **Reported:** marginal long-horizon coverage error, mean hour-block coverage error and the error in each tail, for
  every model-and-method cell.
- The claim is judged by whether the gap between marginal and hour-block error shrinks under combining, under ACI
  and under LA-CP.

## A6: leakage audit (descriptive)

- **What:** for each foundation model, check whether the source datasets of the 18 tasks are in its pretraining
  data.
- **Sources:** each model's card and paper.
- **Recorded per pair of model and task:** "excluded by the developer", "listed as included", or "not documented".
- **Chronos-3:** its model card says every fev-bench evaluation series was removed. This is recorded as the
  developer's claim and was not checked.

## A7: baselines (descriptive)

- **Published fev-bench models:** single-model SQL for every model in `configs/fev_results`, including seasonal
  naive, LightGBM, CatBoost, TabPFN-TS-3, TimesFM-2.5 and TiRex-2. Shown as context; no new runs.
- **Statistical models:**
  - **Methods:** AutoETS and MSTL from `statsforecast`, default settings, through the same fev windows.
  - **Seasonal periods:** from the task frequency, daily plus weekly where the context allows.
  - **MSTL:** fits AutoETS to the remainder after removing seasonality.
  - **AutoETS on its own:** only where the season length is 24 or less.
  - **Quantiles:** from the prediction intervals at the matching levels.
- **Price benchmark:**
  - **Method:** LEAR from `epftoolbox` on the five price tasks (`epf_be`, `epf_de`, `epf_fr`, `epf_np`,
    `epf_pjm`), which come from the epftoolbox datasets.
  - **Settings:** recalibrated for every window, averaged over the calibration windows of 56, 84, 1,092 and 1,456
    days, with the tasks' own load and generation covariates.
  - **Accuracy reported:** point accuracy (MASE).
  - **Quantiles:** split-conformal quantiles from LEAR's earlier-window residuals, so that its SQL can be reported.
- **Software:** both packages are new dependencies. Their versions are recorded at the code freeze.

## A8: online and regression combiners, and decision value

**Combiners.** Each is run on two member sets: the pool (3 members), and the pool plus Chronos-3 Base (4 members).
- **Constrained quantile regression averaging (QRA-c):** per quantile level, non-negative weights that sum to one,
  fitted on earlier windows by minimising pinball loss as a linear programme (`scipy.optimize.linprog`).
- **BOA:** Bernstein online aggregation on the pinball loss, run separately for each quantile level. It starts from
  equal weights, uses its adaptive learning rate and has no tuning constants.

**Decision value (descriptive).**
- **Per-level loss:** the relative pinball loss of each forecast against Chronos-3 Base at every one of the 21
  levels. Each level corresponds to a newsvendor cost ratio.
- **Murphy diagrams:** elementary quantile scores at τ = 0.1, 0.5 and 0.9, for Chronos-3 Base, the median ensemble
  and BOA (pool plus Chronos-3 Base).

## Family A: tests

| Item | Rule |
|---|---|
| Statistic | Exact Wilcoxon signed-rank test across the held-out tasks, on per-task means over evaluated windows |
| Non-superiority tests | One-sided p doubled, so that every p is compared with 0.05; equivalent to one-sided testing at 0.025 |
| Other tests | Two-sided p, holding only if the signed ranks favour x < y, as in the frozen plan |
| Multiplicity | Holm-Bonferroni across the eight tests below |
| Holds | Holm-adjusted p < 0.05 |

| id | x (predicted lower) | y | Measure | Tasks |
|---|---|---|---|---|
| A1 | median ensemble | Chronos-3 Base × (1 − δ) | SQL, non-superiority on the log ratio | 12 |
| A2-boa | BOA (pool) | Chronos-3 Base × (1 − δ) | SQL, non-superiority on the log ratio | 12 |
| A2-qra | QRA-c (pool) | Chronos-3 Base × (1 − δ) | SQL, non-superiority on the log ratio | 12 |
| A4-C3B-90 | Chronos-3 Base, LA-CP | Chronos-3 Base, frozen ACI | \|long-horizon coverage − 0.90\| | 12 |
| A4-C3B-98 | Chronos-3 Base, LA-CP | Chronos-3 Base, frozen ACI | \|long-horizon coverage − 0.98\| | 12 |
| A4-ens-90 | median ensemble, LA-CP | median ensemble, frozen ACI | \|long-horizon coverage − 0.90\| | 12 |
| A4-ens-98 | median ensemble, LA-CP | median ensemble, frozen ACI | \|long-horizon coverage − 0.98\| | 12 |
| A5-C3B-80 | Chronos-3 Base, LA-CP | Chronos-3 Base, frozen ACI | mean \|hour-block coverage − 0.80\| | 11, sub-daily |

- **How the non-superiority tests read:** they hold when the combiner's SQL exceeds 98% of Chronos-3 Base's SQL,
  that is, when its gain is below δ.
- **Within tolerance:** for every coverage test, the number of tasks within ε of nominal is reported alongside.
- **Not tests:** everything outside this table is descriptive.

## Excluded from this addendum

- **LoRA fine-tuning:** it breaks the zero-shot comparison.
- **Joint coverage over all horizon steps:** there are too few calibration windows.
- **Battery profit on the fev-bench windows:** too few market days, and profit is not a proper score.
- **Learned routers.**
- **Pools with Chronos-3 Large.**
- **EnbPI and EnCQR:** cited instead.
- **New price runs with daily forecast origins:** these would sit outside the fev-bench protocol and belong to a
  separate study.

## Optional: A10, an ensemble of one model on three context views

- **Run only if:** it runs, and its forecasts are cached, before the addendum code is frozen.
- **What:** Chronos-3 Small on three context views of each task: the full context, the last 4,096 steps and the
  last 1,024 steps. The views are combined by the quantile median.
- **Where:** Kaggle T4, with the frozen model settings.
- **Reported (descriptive):** SQL against Chronos-3 Base and against the three-model pool.
- **Question:** does diversity across models matter more than diversity across inputs?

## Outputs

- **Script:** `scripts/addendum.py --tasks all --out results/addendum`, to be written.
- **Files:** `results/addendum/addendum_summary.md`, `addendum_tests.csv`, and one CSV per analysis.
- **Figures:** the D-against-G scatter (A2) and the coverage-by-block panels (A5).

## Freeze record

| Step | Time (UTC) | Evidence |
|---|---|---|
| Plan text frozen, before any held-out result | 2026-12-16 17:59 | SHA-256 in `ADDENDUM_PLAN.sha256` |
| External timestamp of both plans (optional) | — | — |
| Addendum code frozen, after pilot-only debugging | — | `ADDENDUM_CODE.sha256` |
| Run on all 18 tasks | — | `results/addendum/` |

**Relative to the confirmatory run.** If the plan text is frozen after the confirmatory held-out results exist, the
paper says so. The addendum then counts as specified before its own analyses were run, but not before the
confirmatory results were seen.

## Deviations

None so far.
