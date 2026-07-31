#!/bin/bash


export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# wandb (override or disable via --report_to none on CLI)
export WANDB_PROJECT="${WANDB_PROJECT:-opd-distill}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# Use HF mirror in restricted networks:
export HF_ENDPOINT=https://hf-mirror.com


: "${STUDENT_MODEL:?STUDENT_MODEL not set — export it in scripts/train.sh}"
: "${TEACHER_MODEL:?TEACHER_MODEL not set — export it in scripts/train.sh}"
echo "[env] STUDENT_MODEL=${STUDENT_MODEL}"
echo "[env] TEACHER_MODEL=${TEACHER_MODEL}"



# CUDA allocator: reduce fragmentation under variable-size tensors (rollout + dual logits)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
