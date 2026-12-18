# Post-hoc analysis of the phase condition, for the paper

Written 18 December 2026, before any of P2–P5 was computed. Hash and time in `PHASE_PLAN.sha256`.

## Status

Post hoc. The confirmatory results (`results/full18`) and the addendum results (`results/addendum`), including the
SQL of BOA and QRA-c on every task, were known when the theory was formulated. P1 repeats check G3 of
`cgdp/CHECKS_PLAN.md` (hashed 17 December 2026, 19:25 UTC), whose result is also known (17 of 18 tasks). P2–P5 are
new. Every result below is reported whatever it is; nothing here is a test of a pre-registered hypothesis. All 18
tasks, evaluated windows only (w ≥ max(2, W // 4)); results are given for the 12 held-out tasks and for all 18.

Notation: c_i is the mean loss of member i (Chronos-3 Small, Chronos-2, Timestral-209M) and c_0 that of
Chronos-3 Base over the evaluated windows; J* is the lowest loss that any fixed combination of the members in a
family reaches over those windows (hindsight); E is the expected excess loss of the same family's weights when they
are estimated from k windows (k = the mean number of earlier windows that the online combiners had, rounded).
Prediction: an adaptive members-only combiner of that family loses to Chronos-3 Base when J* + E ≥ c_0.
Regimes: approximation-limited (J* ≥ c_0), estimation-limited (J* < c_0 ≤ J* + E), combinable (J* + E < c_0).
Realised outcome: the SQL of BOA and of QRA-c (pool members only) exceeds that of Chronos-3 Base in
`results/addendum/sql.csv`.

## Analyses

- **P1, linear pool (repeats G3).** Loss: exact CRPS of piecewise-linear CDFs, scaled as in SQL. J* by the simplex
  QP of w'c − ½w'Dw, E from 500 bootstrap resamples of k evaluated windows (seed 0), each refitted and evaluated at
  the full-sample means.
- **P2, the combiners' own family.** Weighted quantile average with one simplex weight vector per quantile level,
  as BOA and QRA-c use. Loss: scaled pinball loss at SQL's nine levels, rows weighted equally within a window and
  windows equally. Weights on a simplex grid of step 0.02 per level. J*: per level, the grid minimum of the mean
  loss over evaluated windows, averaged over levels. E: 500 bootstrap resamples of k evaluated windows (seed 0),
  per-level argmin on the resample, evaluated on all evaluated windows. c_0 in the same units. The grid error is
  reported by refining J* with a local grid of step 0.002 on every task.
- **P3, gap–distance certificate.** For each member, the gap g_i = c_i − c_0 and the mean Cramér distance δ_i to
  Chronos-3 Base (exact CRPS units). Count the tasks where g_i ≥ δ_i for every member; on those, no fixed linear
  pool of the members can beat Chronos-3 Base (Proposition 2), so J* ≥ c_0 must hold there (a check of the algebra).
- **P4, two-member closed form.** For every task and pair of members, the closed form
  w = clip(½ − (c_1 − c_2)/(2 D_12), 0, 1) must equal the QP restricted to the pair (a check, not a result).
- **P5, where the deficit comes from.** In P2's units: c_0, J*, J* + E and the realised loss of BOA and QRA-c
  (recomputed in P2's units from the addendum's saved weights where available, otherwise reported in SQL from
  `sql.csv` with the unit difference stated), as ratios to c_0, geometric mean over tasks.

Reported for P1 and P2: accuracy of the prediction for BOA and for QRA-c, the majority-class rate (the share of
tasks on which the combiner lost), and the Spearman correlation between (J* + E)/c_0 and the realised SQL ratio.

## Amendment 1 (18 December 2026, after P1–P5 were seen; logged before running P6–P7)

P1–P5 gave: on the 12 held-out tasks the prediction J* + E ≥ c_0 was right for BOA and QRA-c on 11 tasks under both
families; but the realised combiners lost about 2 points of c_0 more than J* + E. One reason is in the design of E:
each bootstrap fit is evaluated on all evaluated windows, including those it was fitted on, so E is an in-sample
excess. Two analyses are added, reported whatever they show:

- **P6, split-half prospective check (P2 family, QRA-c).** Per task, the evaluated windows are split in time into
  a first half A (the first ⌊n/2⌋) and a second half B. J*_A, E_A and c_0,A are computed on A only (E_A from 500
  bootstrap resamples of k_B windows of A, k_B = the mean number of earlier windows QRA-c had at the windows of B,
  rounded; seed 0). Prediction: QRA-c loses to Chronos-3 Base on B iff J*_A + E_A ≥ c_0,A. Realised: QRA-c's loss on B
  in P2 units, recomputed from the saved weights. Reported: accuracy, majority-class rate, Spearman.
- **P7, out-of-bag estimation term.** For P1 and P2, E_oob = the mean over the same 500 resamples of the fitted
  weights' excess over the full-sample optimum, both evaluated on the windows not drawn (out-of-bag) only. Reported:
  E_oob/c_0 and the accuracy of J* + E_oob ≥ c_0, next to the realised excess of the combiners over J*.
