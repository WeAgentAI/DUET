#!/bin/bash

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
OUT_DIR="${DATA_DIR}/checkpoint_${DATETIME_STR}"
mkdir -p "$OUT_DIR"
cp "$0" "$OUT_DIR/$(basename "$0")"
ls "$DATA_DIR"
ls "$OUT_DIR"

export WANDB_DIR="$OUT_DIR"

VLLM_LOG="${VLLM_LOG:-/tmp/opd-logs/vllm.log}"

echo "[wait] waiting for vLLM at ${VLLM_URL} ..."
for i in $(seq 1 120); do
    if curl -fsS "${VLLM_URL}/health" >/dev/null 2>&1; then
        echo "[wait] vLLM ready after $((i*2))s"
        break
    fi
    # 每 ~30s 把 vllm log 末尾贴出来，方便从主日志远程观测加载进度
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

# 与 train_lora_vllm_2_qwen3.sh 完全一致，除多一行 --pos_normal_filename。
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
    --alpha 0.5 --beta_rkld 0.25 --beta_neg 0.5 \
    --lambda_normal_tk 0.5 --normal_tk_k 128 \
    --disagreement_metric sym_kl --disagreement_threshold 0.1 \
    --v_select_mode per_seq_topk \
    --v_dilation_kernel 5 \
    --bucket_w_induction 1.5 --bucket_w_boundary 1.0 --bucket_w_normal 0.3 \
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
    --dump_v_tokens \
    --dump_v_every_n_steps 4 \
    --report_to wandb \
    --run_name "opd-lora2-vllm-qwen3-normalT-${DATETIME_STR}" \
    --use_vllm \
    --vllm_url "${VLLM_URL}" \
    --vllm_model_name student \
    --vllm_lora_name opd-student-lora \
    --vllm_sync_steps 1 \
    --vllm_timeout 600 \
    2>&1 | tee "${OUT_DIR}/train.log"
