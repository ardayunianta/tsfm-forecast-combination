# Addendum deviations, interpretations and implementation choices

`ADDENDUM_PLAN.md` is frozen and read-only (SHA-256 in `ADDENDUM_PLAN.sha256`), so the entries its ground rule 1
requires "under Deviations before the code is frozen" are kept here instead. The plan's own Deviations section
still reads "None so far."

**Status: frozen 2026-12-17 06:34 UTC**, together with the addendum code: this file is hashed in `ADDENDUM_CODE.sha256`.
Anything learned from the run on all 18 tasks goes in a separate file, never here.

Every entry below was prompted by debugging on the six pilot tasks or by a software incompatibility. None was
chosen by comparing results between variants on any task.

## Timing relative to the confirmatory run

- The plan text was frozen on 2026-12-16 at 17:59 UTC, before any held-out result existed.
- The frozen confirmatory evaluation ran on all 18 tasks on 2026-12-16 from 19:40:39 to 19:46:07 UTC
  (`results/log_evaluate_full18.txt`).
- Before that run, a read-only copy of the addendum code as it then stood was saved, with hashes, in
  `addendum_snapshots/pre_scoring_20261216T1940Z/`.
- The addendum code is therefore frozen **after** the confirmatory held-out results were seen. Following the plan's
  freeze-record note, the paper reports that the addendum was specified before its own analyses were run, but its
  code was finished after the confirmatory results existed. Any change since the snapshot can be shown as a diff
  against it.

## Interpretations of the plan text

1. **LA-CP step with two-sided scores (A4).** The plan sets the step to γ_c = 0.05 × (1 − c) / 0.2. With two-sided
   scores, each tail targets a miss rate of (1 − c) / 2, so the code uses the same rule on the tail's own miss rate:
   γ = 0.05 × α_tail / 0.2, which is half of γ_c per tail (`addendum/lacp.py`).
2. **GPD tail (A4).** The plan fits the tail to the scores above their 90th percentile. The code also requires at
   least 10 such exceedances (`GPD_MIN_EXCEEDANCES`); with fewer, the empirical conformal quantile is used, as in
   the frozen code.
3. **Family A table header.** The plan's family table labels its second column "x (predicted lower)", but its
   non-superiority bullet says those tests hold when the combiner's SQL exceeds 98% of Chronos-3 Base's SQL. The
   code follows the bullet (`addendum/family.py`).
4. **"Where the context allows" (A7).** A seasonal period p is used only if the series' context holds more than two
   full cycles (2p < n). On all 18 tasks this keeps both the daily and the weekly period, or the weekly period for
   daily data.
5. **LEAR's split-conformal quantiles (A7).** "Earlier-window residuals" is read as the residuals of the fev
   evaluation windows before the one being forecast, as for every other conformal method in the plan:
   - residuals are divided by the item's robust seasonal scale, as in the frozen conformal code;
   - per horizon step, neighbouring steps are pooled until 50 residuals are pooled (the frozen neighbourhood rule);
   - the q-quantile for q ≥ 0.5 adds the conformal q-quantile of the residuals; lower levels use the mirrored
     rank, so both tails keep the finite-sample guarantee. The 0.5 level is shifted by the residual median too;
   - LEAR therefore has quantiles, and an SQL, only on the evaluated windows (burn-in onwards), and is compared with
     the other forecasts on those windows. Its MASE uses the raw point forecast over all windows.

## Implementation changes that do not change a result

6. **QRA-c solved through its dual (A8).** The constrained quantile regression is solved as the dual linear programme
   with HiGHS; the weights are read from the dual's constraint multipliers. On the pilot the SQL of every QRA
   forecast differs from the primal solution's by at most 1.1 × 10⁻¹⁶, and the run time fell from 34 minutes to
   66 seconds.

## A7 software

7. **Separate environment.** statsforecast 2.1.1 requires pandas < 3, and installing it would have downgraded pandas
   in the frozen code's environment (`.venv`, pandas 3.1.2). The A7 forecasts are therefore produced in a separate
   environment, `.venv-stats`, and written to `cache_addendum/`; the analysis reads them from `.venv`. The forecast
   script checks that the baseline cache's ground truth equals the frozen cache's. Versions are recorded in
   `cache_addendum/environment.json` and in each forecast's metadata.
8. **epftoolbox install.** epftoolbox is not on PyPI, and its `setup.py` declares `python_requires <= 3.13`, which
   excludes Python 3.13.5. It was installed from a clone of github.com/jeslago/epftoolbox at commit
   `47d6e0629f65ebd19d3c12cb5689dbad0c2ea078` with `pip install --no-deps --ignore-requires-python`, without
   TensorFlow, Keras or hyperopt, which LEAR does not use. The SHA-256 of the `_lear.py` that ran is stored in the
   LEAR forecasts' metadata.
9. **LEAR compatibility fixes.** LEAR runs from epftoolbox's own `_lear.py` with three fixes that keep its method:
   - the file is loaded on its own, because `epftoolbox.models` also imports the TensorFlow DNN;
   - `LassoLarsIC` is replaced by a subclass that reproduces the scikit-learn < 1.2 behaviour epftoolbox was written
     for: the LARS path on centred columns scaled to unit norm (`normalize=True`), and AIC with the noise variance
     set to var(y). Current scikit-learn estimates the noise variance by least squares instead, which raises an
     error whenever a window has fewer days than LEAR's 247 inputs, that is, for the 56- and 84-day windows;
   - `predict` takes the single element of each scikit-learn prediction (`[0]`); the NumPy versions tried here
     (2.4.6 and 2.5.5) no longer convert a one-element array to a scalar implicitly.
10. **Agreement check against published LEAR forecasts (added).** epftoolbox publishes its LEAR forecasts and the
    real prices for each market's test period, which covers the fev windows of all five price tasks. The analysis
    compares the two on the same days (`a7_lear.csv`). Before the freeze only the pilot markets (DE, NP) are read.
    Results on the pilot are recorded below.
11. **AutoETS and MSTL robustness.** Missing target values are filled forward, then backward, before fitting
    (statsforecast does not accept missing values). A series whose fit raises an error or returns non-finite values
    falls back to statsforecast's `SeasonalNaive` with its own intervals. Both counts are stored with each forecast
    and reported.

12. **AutoETS kept at statsforecast's defaults, although its seasonal fits fail on long hourly series (observed, no
    change).** On the pilot, AutoETS selected a model without a seasonal component for every series of `epf_de`,
    `epf_np` and `solar_with_weather_1H`, and for 21 of `entsoe_1H`'s 120 series-windows. A direct check shows this is an optimisation
    failure, not a model choice: on window 0 of `epf_de` and of `solar_with_weather_1H`, the fitted ETS(A,N,A) has a
    lower log-likelihood than the ETS(A,N,N) nested in it (for example −378,502 against −373,187 on `epf_de`), on
    the full context and on its last 8,000 hours alike. The plan fixes "default settings", and the pilot may only be
    used to find bugs, so AutoETS is not changed. Instead the code records the model AutoETS selected for every
    series (`fit` then `predict`, which gives the same numbers as `forecast` to the last digit), and the analysis
    reports the share of series without a seasonal component. The paper should present AutoETS with this caveat and
    treat MSTL, whose seasonality comes from STL, as the statistical baseline that works as intended.

## Pilot results of the A7 checks

From `results/addendum_pilot/` (2026-12-17); these are checks, and no setting was chosen from them.

- **Same data.** On both pilot price tasks, fev's ground truth equals epftoolbox's real prices on every hour
  (480 hours each, maximum difference 0.0000).
- **LEAR agreement with the published forecasts** (mean absolute difference over 480 hours, €/MWh):

  | Calibration window | `epf_de` | `epf_np` |
  |---|---|---|
  | 1,092 days | 0.033 | 0.030 |
  | 1,456 days | 0.027 | 0.037 |
  | 56 days | 3.51 | 0.83 |
  | 84 days | 3.17 | 1.00 |
  | Four-window ensemble | 1.54 | 0.42 |

  The long windows reproduce the published forecasts. The 56- and 84-day windows, which have fewer days than
  inputs, do not: there the LARS path is sensitive to the scikit-learn version, and solver settings do not explain
  it (on the first `epf_de` window, a fully converged Lasso gives the same forecasts as epftoolbox's 2,500
  iterations). Our short-window forecasts
  are slightly more accurate than the published ones on these days, so the replication does not weaken the
  baseline: ensemble MASE 0.662 against 0.697 on `epf_de` and 0.879 against 0.886 on `epf_np`.
- **No fallbacks** in any AutoETS or MSTL fit on the six pilot tasks. Imputation was needed only on
  `kdd_cup_2022_1D` (1,550 of its target values over 1,340 series-windows).
- **Timing on the Mac (8 workers):** about 20 minutes for AutoETS, MSTL and LEAR on the six pilot tasks, 9 of them
  for AutoETS on `entsoe_1H`.
- **Unchanged analyses.** Compared with the pre-scoring snapshot, the only code changes are the A7 additions
  (`addendum/baselines.py`, `addendum/a7.py`, `scripts/addendum_baselines.py`, the A7 lines in
  `scripts/addendum.py`, and three file names added to `ADDENDUM_FILES`). The other seven addendum files are
  byte-identical to the snapshot.

## Freeze record

| Step | Time (UTC) | Evidence |
|---|---|---|
| Plan text frozen, before any held-out result | 2026-12-16 17:59 | `ADDENDUM_PLAN.sha256` |
| Confirmatory run on all 18 tasks (frozen plan) | 2026-12-16 19:40–19:46 | `results/full18/`, `results/log_evaluate_full18.txt` |
| Addendum code frozen, after pilot-only debugging | 2026-12-17 06:34 | `ADDENDUM_CODE.sha256` |
| Addendum run on all 18 tasks | started after the freeze | `results/addendum/`, `results/log_addendum_baselines_all.txt`, `results/log_addendum_all.txt` |

- **What is hashed in `ADDENDUM_CODE.sha256`:** the twelve files in `ADDENDUM_FILES` (checked by both runners before
  they touch a held-out task), this file, the pip freeze of both environments and the SHA-256 of epftoolbox's
  installed `_lear.py` (`addendum_env/`), and the five published epftoolbox forecast files.
- **Development forecasts set aside:** the baseline forecasts made on the pilot tasks during debugging were moved to
  `cache_addendum_dev_pilot/`, so every forecast in `cache_addendum/` comes from the frozen code.
- **The run, once, in this order:**

  ```bash
  .venv-stats/bin/python scripts/addendum_baselines.py --tasks all
  .venv/bin/python scripts/addendum.py --tasks all --out results/addendum
  ```

  The second command runs only if the first finishes without a failed task.
