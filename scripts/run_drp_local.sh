#!/bin/bash
# Full DRPLocal run + evaluation with run.py. Needs scripts/serve_drp.sh running.
#   bash scripts/run_drp_local.sh <model name in config.py> <dataset> [api_nproc]
# The answer extractor ("judge") is Qwen3-4B in non-thinking mode on the reasoner
# server, used in place of gpt-4o-mini. Token report: scripts/drp_tokens.py.
set -e
cd "$(dirname "$0")/.."
MODEL=${1:-DRPLocal-VL7B-Q3-4B-Greedy}
DATA=${2:-MathVerse_MINI_Vision_Only}
NPROC=${3:-16}
export LOCAL_LLM=Qwen3-4B
export OPENAI_API_KEY=sk-local
export OPENAI_API_BASE=http://127.0.0.1:8002/v1/chat/completions
mkdir -p logs
.venv/bin/python run.py --data "$DATA" --model "$MODEL" --api-nproc "$NPROC" --reuse \
  --judge gpt-4o-mini --judge-args '{"chat_template_kwargs": {"enable_thinking": false}}' \
  2>&1 | tee "logs/run_${MODEL}_${DATA}.txt"
.venv/bin/python scripts/drp_tokens.py --model "$MODEL" --data "$DATA" --by-level \
  --csv "logs/tokens_${MODEL}_${DATA}.csv" | tee "logs/tokens_${MODEL}_${DATA}.txt"
