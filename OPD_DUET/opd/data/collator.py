"""DataCollatorForOPD: builds left-padded prompt+ / prompt- tensors plus metadata.

Note: this collator does NOT emit labels. Labels are constructed in
`OPDTrainer.training_step` after the student rollout `y` is concatenated
to both prompts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from transformers import PreTrainedTokenizerBase


def _supports_enable_thinking(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Detect Qwen3-style chat templates that accept an `enable_thinking` kwarg.

    Qwen2.5 templates do not reference this variable; passing the kwarg there
    raises TypeError. We sniff the template string once to keep the call site
    agnostic of model family.
    """
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    return "enable_thinking" in tmpl


@dataclass
class DataCollatorForOPD:
    tokenizer: PreTrainedTokenizerBase
    max_length: int = 1024
    enable_thinking: bool = False  # Qwen3: when False, suppress <think> blocks

    def __post_init__(self):
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._template_supports_thinking = _supports_enable_thinking(self.tokenizer)

    def _maybe_thinking_kwargs(self) -> Dict[str, Any]:
        if self._template_supports_thinking:
            return {"enable_thinking": self.enable_thinking}
        return {}

    def _encode_messages(self, messages: List[Dict[str, str]]) -> List[int]:
        # If the last message is an assistant turn (e.g. T+ thinking-prefix
        # injected by tools/append_teacher_c.py), keep that turn OPEN so the
        # student rollout `y` is appended INSIDE it. Otherwise open a fresh
        # assistant turn the usual way.
        last_is_assistant = (
            bool(messages)
            and isinstance(messages[-1], dict)
            and messages[-1].get("role") == "assistant"
        )
        thinking_kwargs = self._maybe_thinking_kwargs()
        if last_is_assistant:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
                **thinking_kwargs,
            )
        else:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **thinking_kwargs,
            )
        ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]
        return ids

    def _left_pad(self, seqs: List[List[int]]) -> Dict[str, List[List[int]]]:
        pad_id = self.tokenizer.pad_token_id
        max_len = max(len(s) for s in seqs)
        ids_out, mask_out = [], []
        for s in seqs:
            pad = max_len - len(s)
            ids_out.append([pad_id] * pad + s)
            mask_out.append([0] * pad + [1] * len(s))
        return {"ids": ids_out, "mask": mask_out}

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _msgs(b: Dict[str, Any], key: str, fallback: str = "messages_pos") -> List[Dict[str, Any]]:
            v = b.get(key, b[fallback])
            return json.loads(v) if isinstance(v, str) else v

        pos = self._left_pad([self._encode_messages(_msgs(b, "messages_pos")) for b in batch])
        neg = self._left_pad([self._encode_messages(_msgs(b, "messages_neg")) for b in batch])
        # `messages_student` is set by load_paired_dataset; defaults to
        # messages_pos when no separate student file is configured.
        stu = self._left_pad([
            self._encode_messages(_msgs(b, "messages_student"))
            for b in batch
        ])

        return {
            "prompts":                   torch.tensor(pos["ids"], dtype=torch.long),
            "prompt_attention_mask":     torch.tensor(pos["mask"], dtype=torch.long),
            "neg_prompts":               torch.tensor(neg["ids"], dtype=torch.long),
            "neg_prompt_attention_mask": torch.tensor(neg["mask"], dtype=torch.long),
            "student_prompts":               torch.tensor(stu["ids"], dtype=torch.long),
            "student_prompt_attention_mask": torch.tensor(stu["mask"], dtype=torch.long),
            "bucket":    [b["bucket"] for b in batch],
            "task_type": [b["task_type"] for b in batch],
            "task_id":   [b["task_id"] for b in batch],
        }
