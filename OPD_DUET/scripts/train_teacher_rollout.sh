mkdir -p /tmp/opd-logs

TRAIN_SCRIPT="ablation/ab_5_teacher_rollout.sh"

chmod +x "${TRAIN_SCRIPT}"

export PATH_DIR=/path

#export STUDENT_MODEL=${PATH_DIR}/model/Qwen3-1.7B
#export TEACHER_MODEL=${PATH_DIR}/model/Qwen3-8B

export STUDENT_MODEL=${PATH_DIR}/model/Qwen2.5-1.5B-Instruct
export TEACHER_MODEL=${PATH_DIR}/model/Qwen2.5-7B-Instruct


CUDA_VISIBLE_DEVICES=6,7 PORT=8000 TP=2 \
    STUDENT_PATH="$TEACHER_MODEL" \
    bash scripts/serve/vllm_server.sh 2>&1 \
    | tee /tmp/opd-logs/vllm.log \
    | sed -u 's/^/[vllm-bg] /' &
VLLM_PID=$!
echo "[entry] vllm pid=$VLLM_PID (loading TEACHER), log=/tmp/opd-logs/vllm.log"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash "${TRAIN_SCRIPT}"
kill $VLLM_PID 2>/dev/null || true