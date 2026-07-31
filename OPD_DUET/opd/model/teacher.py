"""Teacher model loader: frozen, bf16, sdpa."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM


def load_teacher(model_name: str):
    teacher = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher
