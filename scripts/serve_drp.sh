#!/bin/bash
# Start the two DRP models as local vLLM servers on one GPU.
#   observer: Qwen2.5-VL-7B-Instruct on :8001
#   reasoner: Qwen3-4B (thinking, qwen3 reasoning parser) on :8002
# Run it inside tmux:   tmux new -s drp-serve 'bash scripts/serve_drp.sh'
# Ctrl+C stops both servers.
#
# Memory on a 32 GB card: the two bf16 models need about 25 GB of weights, so the
# KV caches are small. Tune with env vars, for example
#   VL_UTIL=0.58 LM_UTIL=0.36 LM_KV=fp8 bash scripts/serve_drp.sh
set -e
cd "$(dirname "$0")/.."
VLLM=${VLLM:-.venv/bin/vllm}
VL_PATH=${VL_PATH:-models/Qwen2.5-VL-7B-Instruct}
LM_PATH=${LM_PATH:-models/Qwen3-4B}
VL_UTIL=${VL_UTIL:-0.58}       # fraction of the whole GPU for the observer
LM_UTIL=${LM_UTIL:-0.36}       # fraction of the whole GPU for the reasoner (~24k KV tokens; 0.39 ran out of memory under load)
VL_LEN=${VL_LEN:-8192}         # observer: <=1280 image tokens + prompt + 2048 output
LM_LEN=${LM_LEN:-24576}        # reasoner: prompt + up to 16384 output tokens
LM_KV=${LM_KV:-auto}           # set to fp8 if the reasoner KV cache is too small
mkdir -p logs

cleanup() { kill $VL_PID $LM_PID 2>/dev/null; wait; }
trap cleanup EXIT INT TERM

wait_up() {  # wait_up <port> <pid>
  until curl -sf "http://127.0.0.1:$1/health" >/dev/null; do
    kill -0 "$2" 2>/dev/null || { echo "server on :$1 died, see logs/"; exit 1; }
    sleep 5
  done
  echo "server on :$1 is up"
}

$VLLM serve "$VL_PATH" --served-model-name Qwen2.5-VL-7B-Instruct --port 8001 \
  --dtype bfloat16 --gpu-memory-utilization "$VL_UTIL" --max-model-len "$VL_LEN" \
  --max-num-seqs 16 --limit-mm-per-prompt '{"image": 2}' \
  --mm-processor-kwargs '{"max_pixels": 1003520}' --seed 0 \
  > logs/vllm_observer.txt 2>&1 &
VL_PID=$!
wait_up 8001 $VL_PID   # start the reasoner only after the observer has taken its memory

$VLLM serve "$LM_PATH" --served-model-name Qwen3-4B --port 8002 \
  --dtype bfloat16 --gpu-memory-utilization "$LM_UTIL" --max-model-len "$LM_LEN" \
  --kv-cache-dtype "$LM_KV" --max-num-seqs 16 --reasoning-parser qwen3 --seed 0 \
  > logs/vllm_reasoner.txt 2>&1 &
LM_PID=$!
wait_up 8002 $LM_PID

nvidia-smi --query-gpu=memory.used,memory.total --format=csv
grep -h "KV cache\|Maximum concurrency" logs/vllm_observer.txt logs/vllm_reasoner.txt | tail -4
echo "both servers are up (Ctrl+C to stop)"
wait
