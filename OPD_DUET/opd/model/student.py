"""Student model loader with full / LoRA branches."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase


def load_student(opd_cfg, tokenizer: PreTrainedTokenizerBase):
    """Load student model in either full-FT or LoRA mode.

    Returns:
        (model, peft_config_or_None)
    """
    model = AutoModelForCausalLM.from_pretrained(
        opd_cfg.student_model,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        pad_token_id=tokenizer.pad_token_id,
        trust_remote_code=True,
    )

    if opd_cfg.adapter_mode == "full":
        return model, None

    if opd_cfg.adapter_mode == "lora":
        from peft import LoraConfig, get_peft_model

        peft_cfg = LoraConfig(
            r=opd_cfg.lora_r,
            lora_alpha=opd_cfg.lora_alpha,
            lora_dropout=opd_cfg.lora_dropout,
            target_modules=list(opd_cfg.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        try:
            model.print_trainable_parameters()
        except Exception:
            pass
        return model, peft_cfg

    raise ValueError(f"unknown adapter_mode: {opd_cfg.adapter_mode!r}")
