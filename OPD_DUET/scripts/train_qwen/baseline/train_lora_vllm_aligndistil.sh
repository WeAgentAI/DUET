#!/bin/bash
# AlignDistil baseline (ACL 2025, arXiv:2503.02832) with vLLM rollout offload

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_DIR="$(cd "$SCRIPTS_ROOT/.." && pwd)"
cd "$REPO_DIR"

source "$SCRIPTS_ROOT/env/env.sh"

NUM_TRAIN_GPUS="${NUM_TRAIN_GPUS:-6}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000}"

: "${STUDENT_MODEL:?STUDENT_MODEL not set — export it in scripts/train.sh}"
: "${TEACHER_MODEL:?TEACHER_MODEL not set — export it in scripts/train.sh}"

DATA_DIR="${PATH_DIR}/dataset"
DATETIME_STR="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${DATA_DIR}/checkpoint_aligndistil_normalT_${DATETIME_STR}"

mkdir -p "$OUT_DIR"
cp "$0" "$OUT_DIR/$(basename "$0")"
ls "$DATA_DIR"
ls "$OUT_DIR"

python3 -V


export WANDB_DIR="$OUT_DIR"

VLLM_LOG="${VLLM_LOG:-/tmp/opd-logs/vllm.log}"

echo "[wait] waiting for vLLM at ${VLLM_URL} ..."
for i in $(seq 1 120); do
    if curl -fsS "${VLLM_URL}/health" >/dev/null 2>&1; then
        echo "[wait] vLLM ready after $((i*2))s"
        break
    fi
    if [ $((i % 15)) -eq 0 ] && [ -f "${VLLM_LOG}" ]; then
        echo "[wait] --- vllm.log tail (waited $((i*2))s) ---"
        tail -n 30 "${VLLM_LOG}" || true
        echo "[wait] --- end tail ---"
    fi
    if [ "$i" = "120" ]; then
        echo "[wait] vLLM not ready in 240s, abort"
        echo "[wait] === FULL vllm.log dump (last 200 lines) ==="
        if [ -f "${VLLM_LOG}" ]; then
            tail -n 200 "${VLLM_LOG}" || true
        else
            echo "[wait] (vllm.log file not found at ${VLLM_LOG})"
        fi
        echo "[wait] === end vllm.log ==="
        exit 1
    fi
    sleep 2
done


accelerate launch \
    --config_file configs/accelerate_ddp.yaml \
    --num_processes "${NUM_TRAIN_GPUS}" \
    opd_train.py \
    --student "${STUDENT_MODEL}" \
    --teacher "${TEACHER_MODEL}" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUT_DIR" \
    --pos_filename prompt_c.jsonl \
    --pos_normal_filename prompt_c_base.jsonl \
    --neg_filename prompt.jsonl \
    --student_filename prompt_c_base.jsonl \
    --adapter_mode lora --lora_r 16 \
    --alpha 0.0 --beta_rkld 0.0 --beta_neg 0.0 \
    --lambda_normal_tk 0.5 --normal_tk_k 128 \
    --lambda_kd 0.0 --lambda_kd_reverse 0.0 \
    --lambda_aligndistil 1.0 \
    --aligndistil_beta 0.1 --aligndistil_beta2 15.0 \
    --aligndistil_temperature 1.0 \
    --aligndistil_use_beta_over_alpha 1 \
    --disagreement_metric sym_kl --disagreement_threshold 0.1 \
    --v_select_mode per_seq_topk \
    --v_dilation_kernel 5 \
    --bucket_w_induction 1.0 --bucket_w_boundary 1.0 --bucket_w_normal 1.0 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 --warmup_ratio 0.1 \
    --max_length 8192 --max_new_tokens 2048 \
    --topk 512 \
    --warmup_n1 0 --warmup_n2 15 --warmup_n3 35 \
    --gradient_checkpointing \
    --save_strategy steps \
    --save_steps 4 \
    --save_total_limit 0 \
    --logging_steps 1 \
    --report_to wandb \
    --run_name "opd-aligndistil-vllm-qwen3-normalT-${DATETIME_STR}" \
    --use_vllm \
    --vllm_url "${VLLM_URL}" \
    --vllm_model_name student \
    --vllm_lora_name opd-student-lora \
    --vllm_sync_steps 1 \
    --vllm_timeout 600 \
    2>&1 | tee "${OUT_DIR}/train.log"
