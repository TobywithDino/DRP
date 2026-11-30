#!/bin/bash
# Score a finished run again (no inference), then remake its token report.
#   bash scripts/score_drp.sh <model name in config.py> [dataset]
# Unlike run_drp_local.sh, this does not touch logs/run_<model>_<data>.txt,
# which keeps the run's start and end time.
set -e
cd "$(dirname "$0")/.."
MODEL=$1
DATA=${2:-MathVision_MINI}
.venv/bin/python scripts/drp_score.py --model "$MODEL" --data "$DATA" 2>&1 | grep -v -E "load_env|latex2sympy"
.venv/bin/python scripts/drp_tokens.py --model "$MODEL" --data "$DATA" --by-level \
  --csv "logs/tokens_${MODEL}_${DATA}.csv" 2>&1 | grep -v -E "load_env|latex2sympy" \
  | tee "logs/tokens_${MODEL}_${DATA}.txt"
