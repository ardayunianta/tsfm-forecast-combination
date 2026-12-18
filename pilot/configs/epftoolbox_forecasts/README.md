# Published epftoolbox forecasts (A7 agreement check)

The five files `Forecasts_{BE,DE,FR,NP,PJM}_DNN_LEAR_ensembles.csv` come unchanged from `forecasts/` of
github.com/jeslago/epftoolbox at commit 47d6e0629f65ebd19d3c12cb5689dbad0c2ea078. That repository is licensed under
the GNU AGPL v3, so they are not included in this release. Fetch them and check them against the hashes frozen in
`ADDENDUM_CODE.sha256` with

    cd pilot && sh scripts/fetch_epftoolbox_forecasts.sh

They hold the benchmark's published day-ahead forecasts (LEAR with calibration windows of 56, 84, 1,092 and 1,456
days and their ensemble, plus DNNs) and the real prices over each market's two-year test period.
`scripts/addendum.py` compares the LEAR forecasts produced by `src/tsfm_pilot/addendum/baselines.py` with these on the
fev windows of each price task (`results/addendum/a7_lear.csv`).
