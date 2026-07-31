"""Trainer-side helper utilities."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Tuple

import torch


def build_full(
    prompt_ids: torch.Tensor,        # [B, P]
    prompt_mask: torch.Tensor,       # [B, P]
    y: torch.Tensor,                 # [B, L_y]
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate a rollout `y` to a left-padded prompt and build (ids, attn, labels).

    Labels mask out prompt positions and pad positions inside `y`.
    """
    full_ids = torch.cat([prompt_ids, y], dim=1)
    y_mask = (y != pad_id).long()
    full_mask = torch.cat([prompt_mask, y_mask], dim=1)

    full_labels = full_ids.clone()
    P = prompt_ids.shape[1]
    full_labels[:, :P] = -100
    full_labels[full_labels == pad_id] = -100
    return full_ids, full_mask, full_labels


@contextmanager
def maybe_disable_adapter(model):
    """If model has a peft `disable_adapter` API, use it; otherwise no-op."""
    fn = getattr(model, "disable_adapter", None)
    if callable(fn):
        with fn():
            yield
    else:
        with nullcontext():
            yield


def has_adapter(model) -> bool:
    return callable(getattr(model, "disable_adapter", None))
