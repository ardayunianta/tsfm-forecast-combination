#!/bin/zsh
# Times each pool member and Chronos-3 Base on the Apple GPU, one model per process, and caches their forecasts.
# Usage: zsh scripts/time_pool.sh [task ...]   (default: epf_de entsoe_1H)
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
tasks=(${@:-epf_de entsoe_1H})
for m in chronos-3-small chronos-2 timestral-209m chronos-3-base; do
  .venv/bin/python scripts/run_forecasts.py --model $m --tasks $tasks --device mps 2>&1 | grep "^\[\|Error\|error"
done
