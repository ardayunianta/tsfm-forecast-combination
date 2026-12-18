# Post-hoc phase-condition analysis (PHASE_PLAN.md)

## held-out (12)
- P1 linear pool, exact CRPS, BOA: accuracy 0.917 (11/12), hindsight only 0.917, majority class 0.667, Spearman 0.972
- P1 linear pool, exact CRPS, QRA: accuracy 0.917 (11/12), hindsight only 0.917, majority class 0.667, Spearman 0.965
- P1 linear pool, exact CRPS: regimes {'approximation': 7, 'combinable': 5}; median E/c0 0.0072; gmean J*/c0 0.9962, (J*+E)/c0 1.0034
- P2 per-level quantile average, pinball, BOA: accuracy 0.917 (11/12), hindsight only 0.833, majority class 0.667, Spearman 0.979
- P2 per-level quantile average, pinball, QRA: accuracy 0.917 (11/12), hindsight only 0.833, majority class 0.667, Spearman 0.951
- P2 per-level quantile average, pinball: regimes {'approximation': 6, 'combinable': 5, 'estimation': 1}; median E/c0 0.0097; gmean J*/c0 0.9919, (J*+E)/c0 1.0015
- realised gmean ratio BOA 1.0170, QRA-c 1.0212
- P7 linear pool: median E_oob/c0 0.0209 (in-sample E 0.0072); accuracy with E_oob BOA 0.917, QRA 0.917
- P7 quantile average: median E_oob/c0 0.0283 (in-sample E 0.0097); accuracy with E_oob BOA 0.917, QRA 0.917
- P5 (P2 units, gmean over tasks): J*/c0 0.9919, (J*+E)/c0 1.0015, (J*+E_oob)/c0 1.0216, QRA-c 1.0215 (SQL 1.0212), BOA (SQL) 1.0170
- P6 split half (QRA-c on the second half): accuracy 0.417 (5/12), majority class 0.833, Spearman 0.021; QRA-c lost on 10
- P3 certified approximation-limited: 2 tasks; all with J* >= c0: True

## all (18)
- P1 linear pool, exact CRPS, BOA: accuracy 0.944 (17/18), hindsight only 0.833, majority class 0.722, Spearman 0.934
- P1 linear pool, exact CRPS, QRA: accuracy 0.944 (17/18), hindsight only 0.833, majority class 0.722, Spearman 0.889
- P1 linear pool, exact CRPS: regimes {'approximation': 10, 'combinable': 6, 'estimation': 2}; median E/c0 0.0072; gmean J*/c0 1.0009, (J*+E)/c0 1.0089
- P2 per-level quantile average, pinball, BOA: accuracy 0.889 (16/18), hindsight only 0.778, majority class 0.722, Spearman 0.940
- P2 per-level quantile average, pinball, QRA: accuracy 0.889 (16/18), hindsight only 0.778, majority class 0.722, Spearman 0.907
- P2 per-level quantile average, pinball: regimes {'approximation': 9, 'combinable': 7, 'estimation': 2}; median E/c0 0.0100; gmean J*/c0 0.9965, (J*+E)/c0 1.0077
- realised gmean ratio BOA 1.0224, QRA-c 1.0280
- P7 linear pool: median E_oob/c0 0.0209 (in-sample E 0.0072); accuracy with E_oob BOA 0.944, QRA 0.944
- P7 quantile average: median E_oob/c0 0.0291 (in-sample E 0.0100); accuracy with E_oob BOA 0.944, QRA 0.944
- P5 (P2 units, gmean over tasks): J*/c0 0.9965, (J*+E)/c0 1.0077, (J*+E_oob)/c0 1.0303, QRA-c 1.0282 (SQL 1.0280), BOA (SQL) 1.0224
- P6 split half (QRA-c on the second half): accuracy 0.389 (7/18), majority class 0.778, Spearman -0.079; QRA-c lost on 14
- P3 certified approximation-limited: 2 tasks; all with J* >= c0: True

P4 max |closed form - QP| over tasks and pairs: 2.22e-16
P2 grid error (J* step 0.02 minus step 0.002 refinement): max 7.45e-05 of c0
P1 agrees with G3: True
P5 unit check, QRA-c ratio in P2 units over SQL ratio: median 1.0000, range 1.0000-1.0016
