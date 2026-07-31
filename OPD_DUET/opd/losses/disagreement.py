"""Dual-teacher disagreement -> V/B mask."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _sym_kl(log_pp: torch.Tensor, log_pn: torch.Tensor) -> torch.Tensor:
    pp = log_pp.exp()
    pn = log_pn.exp()
    kl_p_to_n = (pp * (log_pp - log_pn)).sum(-1)
    kl_n_to_p = (pn * (log_pn - log_pp)).sum(-1)
    return 0.5 * (kl_p_to_n + kl_n_to_p)


def _js(log_pp: torch.Tensor, log_pn: torch.Tensor, eps: float) -> torch.Tensor:
    pp = log_pp.exp()
    pn = log_pn.exp()
    m = 0.5 * (pp + pn)
    log_m = (m + eps).log()
    kl_p_m = (pp * (log_pp - log_m)).sum(-1)
    kl_n_m = (pn * (log_pn - log_m)).sum(-1)
    return 0.5 * (kl_p_m + kl_n_m)


def _top1_diff(Tp: torch.Tensor, Tn: torch.Tensor) -> torch.Tensor:
    # cheap proxy: 1 if argmax differs, plus small tie-breaker
    arg_diff = (Tp.argmax(-1) != Tn.argmax(-1)).float()
    soft_p = Tp.softmax(-1).max(-1).values
    soft_n = Tn.softmax(-1).max(-1).values
    return arg_diff + 1e-3 * (soft_p - soft_n).abs()


def _per_seq_topk_mask(
    d: torch.Tensor,            # [B, T]
    mask: torch.Tensor,         # [B, T] bool
    fraction: float,
) -> torch.Tensor:
    """For each row, take the top-K positions (K = ceil(T_valid * fraction))
    of d among masked entries. Falls back to global quantile semantics when a
    row has no masked entries."""
    B, T = d.shape
    # Push masked-out positions to -inf so they never get topk-picked.
    very_small = torch.finfo(d.dtype).min / 4
    d_masked = torch.where(mask, d, torch.full_like(d, very_small))

    valid_per_row = mask.sum(dim=1)                                       # [B]
    k_per_row = (valid_per_row.float() * fraction).ceil().long().clamp_min(0)
    k_max = int(k_per_row.max().item()) if B > 0 else 0
    V = torch.zeros_like(mask)
    if k_max == 0:
        return V

    # Sort once per row (descending) — cheaper than B separate topk calls.
    sorted_idx = d_masked.argsort(dim=1, descending=True)                 # [B, T]
    arange = torch.arange(T, device=d.device).unsqueeze(0).expand(B, T)   # [B, T]
    keep = arange < k_per_row.unsqueeze(1)                                # [B, T] in sorted order

    # Scatter `keep` back to original positions.
    V.scatter_(1, sorted_idx, keep)
    return V & mask


def _direction_filter(
    log_pp: torch.Tensor,           # [B, T, V]
    log_pn: torch.Tensor,           # [B, T, V]
    threshold: float,
) -> torch.Tensor:
    """Keep positions where T_neg's argmax is significantly preferred over
    that token's mass under T_pos. Returns a [B, T] bool."""
    arg_pn = log_pn.argmax(-1, keepdim=True)                              # [B, T, 1]
    p_pn_top = log_pn.gather(-1, arg_pn).squeeze(-1).exp()                # [B, T]
    p_pp_at_pn_top = log_pp.gather(-1, arg_pn).squeeze(-1).exp()          # [B, T]
    return (p_pn_top - p_pp_at_pn_top) > threshold


def _dilate(V: torch.Tensor, mask: torch.Tensor, kernel: int) -> torch.Tensor:
    """1D max-pool dilation along the seq dim. kernel must be odd."""
    if kernel <= 1:
        return V
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    V_f = V.float().unsqueeze(1)                                          # [B, 1, T]
    V_d = F.max_pool1d(V_f, kernel_size=kernel, stride=1, padding=pad)
    return V_d.squeeze(1).bool() & mask


def dual_disagreement(
    teacher_pos_logits: torch.Tensor,   # [B, T, V]
    teacher_neg_logits: torch.Tensor,   # [B, T, V]
    mask: torch.Tensor,                  # [B, T] bool
    metric: str = "sym_kl",
    quantile_top_fraction: float = 0.1,
    eps: float = 1e-8,
    select_mode: str = "global_quantile",       # global_quantile | per_seq_topk
    direction_filter: bool = False,
    direction_threshold: float = 0.2,
    dilation_kernel: int = 1,
    return_pre_dilate: bool = False,
):
    """Return (V_mask, B_mask, d_value) — or (V, B, d, V_pre_dilate) when
    `return_pre_dilate=True`, where `V_pre_dilate` is the V mask BEFORE the
    max-pool dilation step (i.e. purely the top-K [+ direction-filter] hits).
    Callers can then derive `in_dilated = V & ~V_pre_dilate` to distinguish
    top-K hits from dilation-added neighbors — useful for case-study dumps.

    Pipeline:
        1. compute disagreement d via `metric`
        2. select candidate V positions:
             - "global_quantile": top `quantile_top_fraction` over the whole
               batch (legacy behavior).
             - "per_seq_topk":   per-row top-K where K = ceil(T_valid * frac).
        3. (optional) intersect with a direction filter that keeps only
           positions where T_neg pushes a violating token T_pos doesn't.
        4. (optional) dilate along seq dim by `dilation_kernel` to cover
           consecutive violation trajectories.
    """
    log_pp = F.log_softmax(teacher_pos_logits, dim=-1)
    log_pn = F.log_softmax(teacher_neg_logits, dim=-1)

    if metric == "sym_kl":
        d = _sym_kl(log_pp, log_pn)
    elif metric == "js":
        d = _js(log_pp, log_pn, eps)
    elif metric == "top1_diff":
        d = _top1_diff(teacher_pos_logits, teacher_neg_logits)
    else:
        raise ValueError(f"unknown disagreement metric: {metric}")

    d = d.float()

    if select_mode == "per_seq_topk":
        V = _per_seq_topk_mask(d, mask, quantile_top_fraction)
    elif select_mode == "global_quantile":
        d_flat = d[mask]
        if d_flat.numel() == 0:
            V = torch.zeros_like(mask)
        else:
            q = max(0.0, min(1.0, 1.0 - quantile_top_fraction))
            tau = torch.quantile(d_flat, q)
            V = (d >= tau) & mask
    else:
        raise ValueError(f"unknown v_select_mode: {select_mode}")

    if direction_filter:
        dir_keep = _direction_filter(log_pp, log_pn, direction_threshold)
        V = V & dir_keep

    # Snapshot the "pre-dilation" mask AFTER top-K (and optional direction
    # filter) but BEFORE max-pool dilation. Case-study code uses this to
    # separate top-K hits from dilation-added neighbors.
    V_pre_dilate = V.clone() if return_pre_dilate else None

    if dilation_kernel and dilation_kernel > 1:
        V = _dilate(V, mask, dilation_kernel)

    B = (~V) & mask
    if return_pre_dilate:
        return V, B, d, V_pre_dilate
    return V, B, d
