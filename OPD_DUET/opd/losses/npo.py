"""NPO / SimNPO baseline losses (arXiv 2404.05868 / 2410.07163).

Both are "negative-only" sigmoid losses over the forget-set (x, y). In our
setup (x, y) = (student_prompts, on-policy student rollout `y_only`).

These live outside `opd_loss` because they gather log-probs by label id, so
they must run on the FULL-vocab student logits (not the topk-shrunk view).

Bucket handling (deviates from the original TOFU/MUSE code, which has no
bucket concept): `normal` bucket samples are excluded from the sigmoid mean
by default. Reason: in our setup, `normal` samples' rollouts `y` are
compliant answers — treating them as forget-set would push the student to
UN-learn compliant behavior. This aligns with the papers' NPO+GD / SimNPO+GDR
"retain-set is excluded from the forget loss" convention. Callers pair this
with `lambda_normal_tk > 0` to preserve normal utility via forward KD.

Reference implementations:
  https://github.com/licong-lin/negative-preference-optimization
  https://github.com/OPTML-Group/Unlearn-Simple
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def _seq_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-sequence NLL = -Σ_t log π(y_t | x, y_<t) over labels != -100.

    Matches the reference repos' `get_batch_loss`: token-sum (NOT token-mean),
    shape [B]. Length normalization for SimNPO happens at the call site so
    NPO can consume the raw sum directly.
    """
    B, T, V = logits.shape
    logp = F.log_softmax(logits, dim=-1)                                 # [B, T, V]
    valid = labels.ne(-100)                                              # [B, T]
    # -100 → 0 keeps gather safe; the resulting log-probs are zeroed by `valid`.
    safe_labels = labels.clamp_min(0)
    tok_logp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)    # [B, T]
    tok_logp = tok_logp * valid.to(tok_logp.dtype)
    return -tok_logp.sum(dim=-1)                                         # [B]


def _forget_mask(buckets: Optional[List[str]], B: int, device: torch.device) -> torch.Tensor:
    """Boolean [B] tensor: True for samples that should be pushed away (forget set).

    - `buckets=None` treats all samples as forget-set (legacy behavior; matches
      the original TOFU code that has no bucket concept).
    - Otherwise every non-`normal` bucket is treated as forget-set. This
      matches NPO+GD / SimNPO+GDR: the retain set is excluded from the
      forget loss and gets its own KD term elsewhere.
    """
    if buckets is None:
        return torch.ones(B, dtype=torch.bool, device=device)
    return torch.tensor(
        [b != "normal" for b in buckets],
        dtype=torch.bool, device=device,
    )


def _masked_sigmoid_loss(
    sigmoid_arg: torch.Tensor,        # [B], the value fed into logσ(·)
    keep: torch.Tensor,               # [B] bool: which samples participate
    beta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, int]:
    """Compute  -(2/β) · mean_over_kept( logσ(sigmoid_arg) ). Returns 0 (with
    grad) when no sample is kept, so a full-normal batch does not blow up."""
    n_forget = int(keep.sum().item())
    if n_forget == 0:
        # Return a differentiable zero scalar tied to sigmoid_arg so autograd
        # accepts backward() even in the (rare) all-normal micro-batch case.
        return sigmoid_arg.sum() * 0.0, 0
    kept = sigmoid_arg[keep]                                             # [n_forget]
    return -F.logsigmoid(kept).mean() * 2.0 / beta, n_forget


def compute_npo(
    *,
    student_logits_full: torch.Tensor,   # [B, T, V], grad enabled
    base_logits_full: torch.Tensor,      # [B, T, V], no grad (π_ref)
    labels_y: torch.Tensor,              # [B, T], -100 for pad/prompt
    beta: float,
    buckets: Optional[List[str]] = None, # length B; None disables bucket mask
) -> Tuple[torch.Tensor, dict]:
    """L_NPO = -(2/β) · mean_{forget} logσ(-β · log(π_θ/π_ref))
            = -(2/β) · mean_{forget} logσ(β · (NLL_θ - NLL_ref))
    Uses F.logsigmoid for numerical stability; saturates cleanly when the
    student's likelihood has already dropped far below π_ref.
    `normal` bucket samples are excluded from the mean (see module docstring).
    """
    device = student_logits_full.device
    nll_theta = _seq_nll(student_logits_full, labels_y)                  # [B]
    with torch.no_grad():
        nll_ref = _seq_nll(base_logits_full, labels_y)                   # [B]
    neg_log_ratios = nll_theta - nll_ref                                 # = -log(π_θ/π_ref)
    sigmoid_arg = beta * neg_log_ratios
    keep = _forget_mask(buckets, sigmoid_arg.shape[0], device)
    loss, n_forget = _masked_sigmoid_loss(
        sigmoid_arg, keep, beta, device, nll_theta.dtype,
    )
    # Diagnostics: report means over the KEPT (forget) samples so wandb
    # numbers track the actual training signal.
    if n_forget > 0:
        nll_theta_f = nll_theta[keep].mean().item()
        nll_ref_f   = nll_ref[keep].mean().item()
        neg_lr_f    = neg_log_ratios[keep].mean().item()
    else:
        nll_theta_f = nll_ref_f = neg_lr_f = 0.0
    logs = {
        "npo/nll_theta":      nll_theta_f,
        "npo/nll_ref":        nll_ref_f,
        "npo/neg_log_ratios": neg_lr_f,
        "npo/n_forget":       n_forget,
        "npo/n_normal_skipped": int(sigmoid_arg.shape[0] - n_forget),
    }
    return loss, logs


def compute_simnpo(
    *,
    student_logits_full: torch.Tensor,   # [B, T, V], grad enabled
    labels_y: torch.Tensor,              # [B, T], -100 for pad/prompt
    beta: float,
    gamma: float,
    buckets: Optional[List[str]] = None, # length B; None disables bucket mask
) -> Tuple[torch.Tensor, dict]:
    """L_SimNPO = -(2/β) · mean_{forget} logσ(β · (NLL_θ / |y| − γ))

    Follows the official code's convention where `gamma` acts like γ_paper/β
    (i.e. β is factored INTO the sigmoid argument on both terms). No reference
    model; |y| = (labels != -100).sum(-1). `normal` bucket samples are
    excluded from the mean (see module docstring).
    """
    device = student_logits_full.device
    nll_theta = _seq_nll(student_logits_full, labels_y)                  # [B]
    y_lens = labels_y.ne(-100).sum(-1).clamp_min(1).to(nll_theta.dtype)  # [B]
    forget_arg = nll_theta / y_lens - gamma                              # [B]
    sigmoid_arg = beta * forget_arg
    keep = _forget_mask(buckets, sigmoid_arg.shape[0], device)
    loss, n_forget = _masked_sigmoid_loss(
        sigmoid_arg, keep, beta, device, nll_theta.dtype,
    )
    if n_forget > 0:
        nll_theta_f     = nll_theta[keep].mean().item()
        nll_theta_avg_f = (nll_theta[keep] / y_lens[keep]).mean().item()
        y_len_f         = y_lens[keep].mean().item()
    else:
        nll_theta_f = nll_theta_avg_f = y_len_f = 0.0
    logs = {
        "simnpo/nll_theta":     nll_theta_f,
        "simnpo/nll_theta_avg": nll_theta_avg_f,
        "simnpo/y_len":         y_len_f,
        "simnpo/n_forget":      n_forget,
        "simnpo/n_normal_skipped": int(sigmoid_arg.shape[0] - n_forget),
    }
    return loss, logs
