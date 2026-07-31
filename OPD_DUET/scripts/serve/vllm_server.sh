#!/bin/bash
# Launch a vLLM OpenAI-compatible server for OPD on-policy rollout.
#
# Recommended GPU split on 8x80G node:
#   - GPUs 0-5  → training (accelerate launch ... opd_train.py --use_vllm)
#   - GPUs 6-7  → this vLLM server (TP=2)
#
# Set CUDA_VISIBLE_DEVICES before invoking, e.g.:
#   CUDA_VISIBLE_DEVICES=6,7 bash scripts/serve/vllm_server.sh
#
# Then in the training launcher, restrict accelerate to GPUs 0-5:
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 accelerate launch ...
#     (and reduce num_processes from 8 to 6 in accelerate_ddp.yaml — or
#      override on the CLI with `accelerate launch --num_processes 6 ...`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SCRIPTS_ROOT/.." && pwd)"
cd "$REPO_DIR"

# Source env (for HF_ENDPOINT etc.) but never inherit TOKENIZERS_PARALLELISM
# since vLLM manages its own.
source "$SCRIPTS_ROOT/env/env.sh"

STUDENT_PATH="${STUDENT_PATH:-${STUDENT_MODEL}}"
SERVED_NAME="${SERVED_NAME:-student}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAX_LORAS="${MAX_LORAS:-4}"
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"
GPU_MEM_FRAC="${GPU_MEM_FRAC:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-10240}"   # prompt(8192) + gen(2048)

echo "[vllm] starting server on port=${PORT} TP=${TP} GPUs=${CUDA_VISIBLE_DEVICES:-all}"
echo "[vllm] model path  = ${STUDENT_PATH}"
echo "[vllm]   STUDENT_PATH=${STUDENT_PATH:-(unset)} STUDENT_MODEL=${STUDENT_MODEL:-(unset)}"

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True

# --enable-lora                : allow load_lora_adapter / unload_lora_adapter API
# --enable-lora-adapter-loading: enable the runtime endpoint (some vLLM versions)
# --max-loras                  : how many adapters can be cached concurrently
# --max-lora-rank              : must be ≥ trainer's lora_r
exec vllm serve "${STUDENT_PATH}" \
    --served-model-name "${SERVED_NAME}" \
    --host 0.0.0.0 --port "${PORT}" \
    --tensor-parallel-size "${TP}" \
    --gpu-memory-utilization "${GPU_MEM_FRAC}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --dtype bfloat16 \
    --enable-lora \
    --max-loras "${MAX_LORAS}" \
    --max-lora-rank "${MAX_LORA_RANK}" \
    --enable-prefix-caching \
    --disable-custom-all-reduce \
    --trust-remote-code
