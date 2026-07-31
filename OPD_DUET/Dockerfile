# ──────────────────────────────────────────────────────────────────────────────
# OPD DUET training image 
#
# Base image: Python 3.11 + CUDA 12.4 + torch 2.6.0
#
# ──────────────────────────────────────────────────────────────────────────────


SHELL ["/bin/bash", "--login", "-c"]
USER root
WORKDIR /app



RUN pip install --no-cache-dir \
        transformers==4.57.3 \
        trl==0.21.0


RUN pip install --no-cache-dir \
        "deepspeed>=0.15.0" \
        tensorboard


RUN pip install --no-cache-dir \
        "accelerate>=1.0.0" \
        "datasets>=3.0.0" \
        "peft>=0.14.0" \
        "wandb==0.18.7" \
        "jsonlines>=4.0.0" \
        "openai>=1.40.0" \
        "tenacity>=8.2.0" \
        "numpy<2.0" \
        "sentencepiece>=0.2.0" \
        "huggingface-hub>=0.27.0" \
        "tokenizers>=0.20.0" \
        "safetensors" \
        "math_verify>=0.5.0"


RUN pip install --no-cache-dir "vllm==0.8.5.post1"


COPY . /app

ENV HF_HOME=/data/hf_cache \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TOKENIZERS_PARALLELISM=false \
    NCCL_DEBUG=WARN \
    OMP_NUM_THREADS=8 \
    PYTHONUNBUFFERED=1 \
    WANDB_PROJECT=opd-distill

CMD ["/bin/bash"]
