#!/usr/bin/env bash
# Run any long job laptop-friendly: no sleep while running, lower priority, capped threads, MPS fallback.
# Usage: bash scripts/mac/run_cool.sh python -m nesyv.something --config ...
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
if [[ "$(uname)" == "Darwin" ]]; then
  exec caffeinate -i nice -n 10 "$@"      # -i: prevent idle sleep; nice: stay responsive for your own work
else
  exec nice -n 10 "$@"
fi
