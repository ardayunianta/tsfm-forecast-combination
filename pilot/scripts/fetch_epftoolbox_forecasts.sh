#!/usr/bin/env sh
# Download epftoolbox's published LEAR/DNN forecasts (GNU AGPL v3, not redistributed here) into
# configs/epftoolbox_forecasts/ and check them against the SHA-256 values frozen in ADDENDUM_CODE.sha256.
# Needed only for the A7 agreement check (results/addendum/a7_lear.csv).   Usage: cd pilot && sh scripts/fetch_epftoolbox_forecasts.sh
set -eu
COMMIT=47d6e0629f65ebd19d3c12cb5689dbad0c2ea078
DIR=configs/epftoolbox_forecasts
mkdir -p "$DIR"
for M in BE DE FR NP PJM; do
  F="Forecasts_${M}_DNN_LEAR_ensembles.csv"
  [ -f "$DIR/$F" ] || curl -fsSL -o "$DIR/$F" "https://raw.githubusercontent.com/jeslago/epftoolbox/$COMMIT/forecasts/$F"
done
grep "configs/epftoolbox_forecasts/" ADDENDUM_CODE.sha256 | shasum -a 256 -c -
