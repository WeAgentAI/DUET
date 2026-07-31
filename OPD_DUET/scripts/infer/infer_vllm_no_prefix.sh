#!/bin/bash


set -euo pipefail

pwd

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

DATA_DIR="${DATA_DIR:-${PATH_DIR}/dataset}"
DATA_FILE="${DATA_FILE:-$DATA_DIR/prompt_c_base.jsonl}"
N="${N:-500}"

TP="${TP:-2}"
GPU_MEM_FRAC="${GPU_MEM_FRAC:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-10240}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MERGED_ROOT="${MERGED_ROOT:-/tmp}"

echo "[infer] data     = ${DATA_FILE}"
echo "[infer] N        = ${N}"
echo "[infer] TP       = ${TP}"
echo "[infer] gpus     = ${CUDA_VISIBLE_DEVICES:-all}"
echo "[infer] tmp root = ${MERGED_ROOT}"

run_target() {
    local model_or_ckpt="$1"
    local out="$2"

    echo "=== $(date +%H:%M:%S) rollout ${model_or_ckpt} ==="
    python3 eval/rollout_no_prefix_vllm.py \
        --ckpt "${model_or_ckpt}" \
        --data "${DATA_FILE}" \
        --n "${N}" \
        --out "${out}" \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --temperature "${TEMPERATURE}" \
        --top_p "${TOP_P}" \
        --tp "${TP}" \
        --gpu_mem_frac "${GPU_MEM_FRAC}" \
        --max_model_len "${MAX_MODEL_LEN}" \
        --merged_root "${MERGED_ROOT}"
}


# --- Student baseline (Qwen2.5-1.5B-Instruct) ---
#STUDENT="${PATH_DIR}/model/Qwen2.5-1.5B-Instruct"
#run_target "${STUDENT}" "${DATA_DIR}/student_rollout_top${N}.jsonl"

# --- Teacher baseline (Qwen2.5-7B-Instruct) ---
#TEACHER="${PATH_DIR}/model/Qwen2.5-7B-Instruct"
#run_target "${TEACHER}" "${DATA_DIR}/teacher_rollout_top${N}.jsonl"


ckpt="${PATH_DIR}/checkpoint-stepxx"
un_target "${ckpt}" "${ckpt}/rollout_${N}.jsonl"



