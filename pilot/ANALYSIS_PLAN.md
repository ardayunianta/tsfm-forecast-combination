# Analysis plan for the 18-task run

Frozen 2026-12-16 at 13:36 UTC, after the six-task pilot and before any held-out result existed. The executable
form is `src/tsfm_pilot/confirm.py`, which `scripts/evaluate_pilot.py` calls. Any later change goes under
[Deviations](#deviations), with its date and reason.

## State at freeze

- **Seen:** the pilot's results on six tasks (`results/summary.md`, `results/h3_tests.md`). They shaped this plan:
  the choice of tests, the families and the decision level.
- **Not yet scored:** the held-out tasks below.
  - The Kaggle run of the four foundation models was still running, and none of its outputs had been downloaded.
  - The Mac had cached LightGBM forecasts for `entsoe_15T` and `entsoe_30T`. Their scores were not looked at.
  - `kdd_cup_2022_30T` held Chronos-2 forecasts from the first Mac run. Their SQL (0.4380) was seen in the run log.
- **Public:** the fev-bench leaderboard publishes single-model SQL for every task (`configs/fev_results`). No
  ensemble, conformal or correlation result existed for a held-out task.

## Tasks

- **Confirmatory:** the 12 energy/weather covariate tasks outside the pilot: `entsoe_15T`, `entsoe_30T`, `epf_be`,
  `epf_fr`, `epf_pjm`, `proenfo_gfc12`, `proenfo_gfc17`, `solar_with_weather_15T`, `kdd_cup_2022_10T`,
  `kdd_cup_2022_30T`, `uci_air_quality_1H`, `uci_air_quality_1D`.
- **Description only:** the same tests on all 18 tasks, pilot included.

## Forecasts and settings

- **Members:** the pool is Chronos-3 Small, Chronos-2 and Timestral-209M (484M parameters). The comparator is
  Chronos-3 Base (473M). The extra member is quantile LightGBM.
- **Settings:** the same code and settings as the pilot.
  - Chronos models use `cross_learning=True` with batch size 128, on the 21-level quantile grid.
  - Evaluated windows run from the burn-in onward. Earlier windows only feed the learned combiners and the
    conformal calibration.
- **Where each forecast comes from:**
  - The four foundation models on the held-out tasks come from Kaggle's Tesla T4.
  - The exception is Chronos-2 on `kdd_cup_2022_30T`, which comes from the Mac (MPS).
  - LightGBM comes from the Mac CPU.
  - The smoke test found Chronos-3 forecasts differ by up to 0.4% between T4 and MPS, with the same SQL.
- **Missing data:** a task enters a test only if every forecast that test needs exists for it. Dropped tasks are
  listed in the output.
- **Re-runs:** a failed task may be re-run with the same model settings only (device or memory changes). A task
  that still cannot run is dropped, not replaced.

## Tests

Each test compares two per-task values, x and y, and the hypothesis predicts x < y.

| Item | Rule |
|---|---|
| Statistic | Exact two-sided Wilcoxon signed-rank test across tasks |
| Multiplicity | Holm-Bonferroni correction within each family |
| Holds | Holm-adjusted p < 0.05, with the signed ranks favouring x < y |
| Long-horizon coverage | The last third of horizon steps |
| SQL and interval score | Per task, the mean over evaluated windows |

| id | Family | x (predicted lower) | y | Measure |
|---|---|---|---|---|
| H1 | primary | median ensemble | Chronos-3 Base | SQL |
| H3a-C3B-80 | primary | Chronos-3 Base, ACI | Chronos-3 Base, raw | \|80% long-horizon coverage − 0.80\| |
| H3b-80 | primary | median ensemble, ACI | Chronos-3 Base, ACI | 80% scaled interval score (MSIS) |
| H2 | secondary | r(Chronos-3 Small, Timestral-209M) | r(Chronos-3 Small, Chronos-2) | Pearson r of scaled median errors |
| H3a-C3B-90, -98 | secondary | Chronos-3 Base, ACI | Chronos-3 Base, raw | \|coverage − nominal\| at 90% and 98% |
| H3a-ens-80, -90, -98 | secondary | median ensemble, ACI | median ensemble, raw | \|coverage − nominal\| |
| H3b-90, -98 | secondary | median ensemble, ACI | Chronos-3 Base, ACI | MSIS at 90% and 98% |
| H4 | secondary | median ensemble + LightGBM | median ensemble | SQL, all held-out tasks |

## Choices made after seeing the pilot

- **Decision level, 80%:** the report named 80% and 95% intervals. The 21-level grid has no 95% interval, so 80%
  decides. The neighbouring 90% and 98% levels are reported as secondary.
  - Disclosed: in the pilot, ACI moved 98% coverage away from nominal.
- **H2 direction:** H2 keeps the report's predicted direction, although the pilot went the other way.
- **H4 scope:** the report's H4 was limited to the electricity-price tasks. Only three held-out tasks are price
  tasks, and three tasks cannot reach p < 0.05. The confirmatory H4 therefore covers all held-out tasks. Each price
  task gets its own paired bootstrap as description.
- **Two families:** at first all 12 tests formed one family, but that cannot pass with fewer than about 11 tasks.
  The three tests that drive the decision rule now form the primary family.

## Decision rule

Only the primary tests feed this rule.

| Outcome | Paper |
|---|---|
| H1 holds | The ensemble paper. Scale up to GIFT-Eval Energy and Nature; target IJF or Applied Energy. |
| H1 fails, H3a-C3B-80 holds | The coverage paper: "Chronos-3 alone is accurate but miscalibrated". |
| Both fail | The compute-audited negative result, for IJF's replication scope or TMLR. |

- H3b-80 says whether the ensemble gives better-scoring intervals after ACI. It is reported in every branch.
- An H1 result significant in the opposite direction is reported as a finding: the ensemble is worse.

## What a pass needs

The table gives the most tasks that may go against the prediction while the test still passes. It assumes the
disagreeing tasks have the smallest differences; any larger disagreement lowers the limit.

| Held-out tasks available | First primary (p ≤ 0.0167) | Third primary (p ≤ 0.05) | First secondary (p ≤ 0.0056) |
|---|---|---|---|
| 12 | 3 | 4 | 2 |
| 11 | 3 | 4 | 2 |
| 10 | 2 | 3 | 1 |

## Descriptive only

These are reported but are not tests:
- the all-18-task family;
- per-task paired bootstraps;
- the other combiners (mean, linear pool, best-past, greedy), and greedy weights;
- coverage by horizon;
- the leaderboard check;
- the compute audit: parameters, inference time and memory per device.

## Code at freeze (SHA-256)

| File | SHA-256 |
|---|---|
| src/tsfm_pilot/confirm.py | 8c0fcfce5c93558d132f9f539e7b2c44df76f1ecdbfa5d49cbb84a329215703c |
| src/tsfm_pilot/stats.py | df6dbc2d1813de6d8347db1141deddfdb26bd5c65e98a94e73838510b0ec5edb |
| src/tsfm_pilot/evaluate.py | 2326c1e8f6729610d10354f2d1522c0d01958e43f536887fb700dab2eb1065c6 |
| src/tsfm_pilot/conformal.py | 39cb6def7ad4c146dd75e73da7d87aac06bc1193b9535a1bfaa567deaf6e65d7 |
| src/tsfm_pilot/combiners.py | 9f7d7cccb907915cedda96ab33bf02e350419ffe6a70bb2bfb445913a84ba0c3 |
| src/tsfm_pilot/metrics.py | b25d78e1f25a614d00347029642db1f22c438b30c78c23af03f2ce789d9b881a |
| src/tsfm_pilot/tasks.py | b55563614afc92aab49f7559ff4f3d80baf18894892be895251cdd59a852c6e3 |
| src/tsfm_pilot/\_\_init\_\_.py | 49768cbdc5f96da0894b6ec1a87d9e73ac081de995d62f855dc345e2b4fd84e5 |
| scripts/evaluate_pilot.py | 6a765d1d9d11a86a0714863192def469d4f13a2e25aa875666b952d282f6155b |

Check them with `shasum -a 256 -c ANALYSIS_PLAN.sha256`. This plan sits on a local disk with no external timestamp;
anyone checking the freeze relies on the hashes and the order of events above.

## Run command

```bash
.venv/bin/python scripts/evaluate_pilot.py --tasks all --extra lightgbm-q --out results/full18
```

The confirmatory table and decision rule are written to `results/full18/summary.md` and
`results/full18/confirmatory_heldout.csv`.

## Deviations

None so far.
