#!/bin/zsh
# Full pilot: forecasts for every model on the six pilot tasks (cached, so a rerun resumes where it stopped),
# then the evaluation. Each model runs in its own process. Logs go to results/log_run_pilot.txt.
#   zsh scripts/run_pilot.sh            # pilot tasks
#   zsh scripts/run_pilot.sh all        # all 18 energy/weather covariate tasks
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 HF_HUB_DOWNLOAD_TIMEOUT=60
TASKS=${1:-pilot}
LOG=results/log_run_pilot.txt
mkdir -p results
{
  echo "=== pilot run started $(date -u +%FT%TZ) tasks=$TASKS"
  .venv/bin/python scripts/download_models.py chronos-2 chronos-3-small timestral-209m chronos-3-base
  for m in chronos-2 chronos-3-small timestral-209m chronos-3-base; do
    .venv/bin/python scripts/run_forecasts.py --model $m --tasks $TASKS --device mps 2>&1 | grep -v "it/s\]\|warnings.warn"
  done
  .venv/bin/python scripts/run_forecasts.py --model lightgbm-q --tasks $TASKS 2>&1 | grep -v "it/s\]\|warnings.warn"
  .venv/bin/python scripts/evaluate_pilot.py --tasks $TASKS --extra lightgbm-q
  echo "=== pilot run finished $(date -u +%FT%TZ)"
} 2>&1 | tee -a $LOG
