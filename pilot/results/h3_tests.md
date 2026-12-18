# H3 tests on the pilot (computed 16 Dec 2026 after the run; not part of summary.md)

Six tasks; exact two-sided Wilcoxon across tasks; the smallest attainable p is 0.031.

## H3a: |coverage over the last third of the horizon - nominal|, ACI vs raw

| forecast | level | mean error raw | mean error ACI | ACI closer | p | tasks within 2 pp (raw / ACI) |
|---|---|---|---|---|---|---|
| chronos-3-base | 0.8 | 0.089 | 0.035 | 5/6 | 0.062 | 1 / 3 |
| chronos-3-base | 0.9 | 0.063 | 0.022 | 3/6 | 0.312 | 2 / 4 |
| chronos-3-base | 0.98 | 0.032 | 0.033 | 2/6 | 0.812 | 4 / 2 |
| chronos-3-small | 0.8 | 0.081 | 0.030 | 6/6 | 0.031 | 0 / 2 |
| chronos-3-small | 0.9 | 0.059 | 0.024 | 4/6 | 0.156 | 2 / 3 |
| chronos-3-small | 0.98 | 0.025 | 0.034 | 1/6 | 0.438 | 4 / 2 |
| ens_median | 0.8 | 0.085 | 0.017 | 6/6 | 0.031 | 0 / 5 |
| ens_median | 0.9 | 0.059 | 0.026 | 5/6 | 0.062 | 1 / 3 |
| ens_median | 0.98 | 0.016 | 0.037 | 0/6 | 0.125 | 4 / 1 |
| ens_greedy | 0.8 | 0.080 | 0.032 | 6/6 | 0.031 | 0 / 1 |
| ens_greedy | 0.9 | 0.053 | 0.023 | 4/6 | 0.156 | 1 / 3 |
| ens_greedy | 0.98 | 0.019 | 0.030 | 4/6 | 1.000 | 4 / 3 |

## H3b: ensemble vs chronos-3-base after ACI (per-task means over windows)

| ensemble | level | metric | geometric-mean ratio ens / C3B | ensemble lower | p |
|---|---|---|---|---|---|
| ens_median | 0.8 | width | 1.040 | 2/6 | 0.562 |
| ens_median | 0.8 | msis | 1.040 | 2/6 | 0.562 |
| ens_median | 0.9 | width | 1.039 | 2/6 | 0.438 |
| ens_median | 0.9 | msis | 1.039 | 2/6 | 0.438 |
| ens_median | 0.98 | width | 1.077 | 2/6 | 0.312 |
| ens_median | 0.98 | msis | 1.066 | 1/6 | 0.219 |
| ens_greedy | 0.8 | width | 1.034 | 2/6 | 0.562 |
| ens_greedy | 0.8 | msis | 1.023 | 1/6 | 0.094 |
| ens_greedy | 0.9 | width | 1.036 | 2/6 | 0.438 |
| ens_greedy | 0.9 | msis | 1.026 | 1/6 | 0.312 |
| ens_greedy | 0.98 | width | 1.057 | 1/6 | 0.312 |
| ens_greedy | 0.98 | msis | 1.043 | 2/6 | 0.438 |
