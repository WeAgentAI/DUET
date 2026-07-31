"""Main OPD loss assembler.
All per-token weights are masked into V (a subset of `labels != -100`);
bucket weights apply only to the V terms.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from opd.losses.disagreement import dual_disagreement


def _ce_against_target(target_logp: torch.Tensor, log_S: torch.Tensor) -> torch.Tensor:
    """CE(target_p || student_p) per-token: -Σ p_T * log p_S, shape [B, T]."""
    return -(target_logp.exp() * log_S).sum(-1)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
    """Sum(values * mask) / Sum(mask), with eps to keep gradient stable when mask is empty."""
    mask_f = mask.to(values.dtype)
    denom = mask_f.sum() + eps
    return (values * mask_f).sum() / denom


def _topk_union_gather(
    *,
    student: torch.Tensor,           # [B, T, V]
    tp: torch.Tensor,                # [B, T, V]
    tn: torch.Tensor,                # [B, T, V]
    K: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather student / T_pos / T_neg to the union of top-K(T_pos) and
    top-K(T_neg) per (B, T) position. Duplicate columns (a token id picked by both
    teachers) are masked with a moderate finite negative fill (-1e4): softmax
    underflows to 0 there, while log_softmax stays bounded around -1e4. Using
    `finfo.min` instead would crash L_V_rkld, where p_adj(dup) ~ exp(-clamp)/Z is
    tiny but non-zero and gets multiplied by log_S(dup) ≈ -1e38, blowing the loss
    up by ~30 orders of magnitude. -1e4 keeps `p_adj(dup) · log_S(dup)` ≈ 0.

    Returns the gathered tuple (all shaped [B, T, 2K]) plus a boolean `is_dup`
    mask [B, T, 2K] marking the duplicate columns. Callers whose loss puts a
    NON-zero weight on those columns (e.g. reverse KL, where p_S(dup) is not
    small even though p_T(dup) ≈ 0) must exclude them via this mask.

    Motivation: shrinks the (B,T,V) tensors from V≈152k to 2K (e.g. 1024) and is
    sufficient for KL/CE-on-distribution losses because long-tail teacher probs
    are near-zero and contribute negligibly to the divergence.
    """
    tp_idx = tp.topk(K, dim=-1).indices        # [B, T, K], long
    tn_idx = tn.topk(K, dim=-1).indices        # [B, T, K], long
    idx = torch.cat([tp_idx, tn_idx], dim=-1)  # [B, T, 2K]
    idx_sorted, _ = idx.sort(dim=-1)
    # adjacent-equal detection: True at positions where this column duplicates the previous
    is_dup = torch.zeros_like(idx_sorted, dtype=torch.bool)
    is_dup[..., 1:] = idx_sorted[..., 1:] == idx_sorted[..., :-1]
    neg_fill = -1e4

    def _g(L):
        L_g = torch.gather(L, dim=-1, index=idx_sorted)
        return L_g.masked_fill(is_dup, neg_fill)

    return _g(student), _g(tp), _g(tn), is_dup


def _bucket_weight_tensor(
    buckets: List[str],
    bucket_weights: Dict[str, float],
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    w = torch.tensor(
        [bucket_weights.get(b, 1.0) for b in buckets],
        device=device,
        dtype=dtype,
    )
    return w.unsqueeze(1).expand(-1, seq_len)   # [B, T]


def opd_loss(
    *,
    student_logits: torch.Tensor,        # [B, T, V]
    teacher_pos_logits: torch.Tensor,    # [B, T, V]
    teacher_neg_logits: torch.Tensor,    # [B, T, V]
    labels: torch.Tensor,                # [B, T] with -100 for pad/prompt
    buckets: List[str],                  # length B
    task_types: List[str],               # length B
    cfg,                                 # OPDConfig
    weights: Dict[str, float],           # scheduler output
    return_dump_extras: bool = False,
):
    eps = cfg.eps
    B, T, V_size = student_logits.shape
    device = student_logits.device

    mask = labels.ne(-100)                                              # [B, T]


    if getattr(cfg, "exclude_normal_bucket", False):
        non_normal_seq = torch.tensor(
            [b != "normal" for b in buckets],
            device=device, dtype=torch.bool,
        ).unsqueeze(1)                                                    # [B, 1]
        mask = mask & non_normal_seq                                      # [B, T]

    # ----- Optional vocab top-K shrink (memory optimization) -----

    topk = int(getattr(cfg, "topk", 0))
    is_dup: Optional[torch.Tensor] = None
    if topk > 0 and topk < V_size:
        student_logits, teacher_pos_logits, teacher_neg_logits, is_dup = (
            _topk_union_gather(
                student=student_logits,
                tp=teacher_pos_logits,
                tn=teacher_neg_logits,
                K=topk,
            )
        )

    # ----- V / B partition via dual-teacher disagreement -----
    dis_out = dual_disagreement(
        teacher_pos_logits=teacher_pos_logits,
        teacher_neg_logits=teacher_neg_logits,
        mask=mask,
        metric=cfg.disagreement_metric,
        quantile_top_fraction=cfg.disagreement_threshold,
        eps=eps,
        select_mode=getattr(cfg, "v_select_mode", "global_quantile"),
        direction_filter=getattr(cfg, "v_direction_filter", False),
        direction_threshold=getattr(cfg, "v_direction_threshold", 0.2),
        dilation_kernel=getattr(cfg, "v_dilation_kernel", 1),
        return_pre_dilate=return_dump_extras,
    )
    if return_dump_extras:
        V, _B_mask, _d, V_pre_dilate = dis_out
    else:
        V, _B_mask, _d = dis_out
        V_pre_dilate = None

    log_pp = F.log_softmax(teacher_pos_logits, dim=-1)
    log_pn = F.log_softmax(teacher_neg_logits, dim=-1)
    log_S  = F.log_softmax(student_logits,    dim=-1)

    # CE(p+ || p_S) per-token (used by L_V_pos)
    ce_pos = _ce_against_target(log_pp, log_S)                          # [B, T]

    # ----- bucket weight tensor (only applied to V terms) -----
    bw = _bucket_weight_tensor(buckets, cfg.bucket_weights, T, device, ce_pos.dtype)

    # bucket negativity mask (normal bucket excluded by default)
    if cfg.use_normal_bucket_negative:
        bucket_neg = torch.ones((B,), device=device, dtype=torch.bool)
    else:
        bucket_neg = torch.tensor(
            [b != "normal" for b in buckets],
            device=device,
            dtype=torch.bool,
        )
    bucket_neg_seq = bucket_neg.unsqueeze(1).expand(-1, T)               # [B, T]

    # ===================================================================
    # 2) α · L_V_pos = CE(p+, p_S) on V (non-normal), weighted by bucket.
    #    Same normal-bucket exclusion as L_V_rkld / L_V_neg — the
    #    normal bucket has a dedicated supervisor (λ_normal_tk top-K KD) and
    #    L_V_pos would otherwise pull the student toward T+'s prefixed
    #    distribution on compliant replies.
    # ===================================================================
    V_bw = (V & bucket_neg_seq).to(ce_pos.dtype) * bw
    L_V_pos = (ce_pos * V_bw).sum() / (V_bw.sum() + eps)

    # ===================================================================
    # 3) Shared negative-direction setup (diff_norm) for L_V_neg on V (non-normal)
    # ===================================================================
    pp = log_pp.exp()
    pn = log_pn.exp()
    p_S = log_S.exp()
    diff = (pn - pp).clamp_min(0.0)                                      # [B, T, V]
    diff_sum = diff.sum(-1)                                              # [B, T]
    diff_norm = diff / diff_sum.unsqueeze(-1).clamp_min(eps)              # [B, T, V]
    # valid: V & non-normal & non-degenerate diff
    valid_neg = V & bucket_neg_seq & (diff_sum > 1e-6)                   # [B, T]
    valid_neg_bw = valid_neg.to(ce_pos.dtype) * bw

    # ===================================================================
    # 3b) β_neg · L_V_neg = <diff_norm, p_S> on V (non-normal) — soft mass
    #     suppression. Penalizes the probability mass the student places on
    #     "violation candidates" (the over-shoot of T- versus T+). Reuses the
    #     `valid_neg` mask and bucket weighting above.
    #
    #     Derivation: minimizing  -<diff_norm, (1 - p_S)>  is equivalent (up
    #     to a constant -1, since diff_norm sums to 1) to minimizing
    #     <diff_norm, p_S>. Bounded in [0, 1] per token; gradient
    #         dL/dz_S(u) = p_S(u) · ( diff_norm(u) - <diff_norm, p_S> )
    #     auto-decays once the student stops putting mass on violators.
    # ===================================================================
    if weights["beta_neg"] > 0:
        neg_overlap_per_token = (diff_norm * p_S).sum(-1)                # [B, T]
        L_V_neg = (neg_overlap_per_token * valid_neg_bw).sum() / (valid_neg_bw.sum() + eps)
    else:
        L_V_neg = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 4) β_rkld · L_V_rkld = CE(softmax(z_T+ - γ·(z_T- - z_T+)) || p_S) on V (non-normal)
    # ===================================================================
    if weights["beta_rkld"] > 0:
        adj = teacher_pos_logits - cfg.rkld_gamma * (teacher_neg_logits - teacher_pos_logits)
        adj = adj.clamp(min=-cfg.rkld_logit_clamp, max=cfg.rkld_logit_clamp)
        adj_logp = F.log_softmax(adj, dim=-1)
        ce_adj = _ce_against_target(adj_logp, log_S)                     # [B, T]
        rkld_valid = V & bucket_neg_seq
        rkld_valid_bw = rkld_valid.to(ce_pos.dtype) * bw
        L_V_rkld = (ce_adj * rkld_valid_bw).sum() / (rkld_valid_bw.sum() + eps)
    else:
        L_V_rkld = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 5) λ_kd · L_kd = CE(p_T+ || p_S) on all valid tokens (single teacher,
    #    vanilla forward KD; no V/B split, no bucket weighting).
    #    Note: `mask` may already exclude normal-bucket sequences when
    #    cfg.exclude_normal_bucket is True (see top-of-fn intersection).
    # ===================================================================
    if weights["lambda_kd"] > 0:
        L_kd = _masked_mean(ce_pos, mask, eps)
    else:
        L_kd = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 7b) λ_kd_reverse · L_kd_reverse = KL(p_S || p_T+) on all valid tokens
    #     (single teacher, vanilla reverse-KL KD; no V/B split, no bucket).
    #     Mode-seeking counterpart of L_kd. When cfg.topk shrinks the vocab,
    #     duplicate columns in the top-K union have log_pp ≈ -1e4 (dup fill)
    #     but non-negligible p_S — including them would inject a huge spurious
    #     positive into the KL. `is_dup` masks them out per position; masked
    #     columns don't contribute to either the sum or the normalizer, so the
    #     zero-avoiding gradient on the surviving vocab support is unaffected.
    # ===================================================================
    if weights["lambda_kd_reverse"] > 0:
        rkl_kd_terms = p_S * (log_S - log_pp)                            # [B, T, V']
        if is_dup is not None:
            rkl_kd_terms = rkl_kd_terms.masked_fill(is_dup, 0.0)
        rkl_kd_per_token = rkl_kd_terms.sum(-1)                          # [B, T]
        L_kd_reverse = _masked_mean(rkl_kd_per_token, mask, eps)
    else:
        L_kd_reverse = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 8) λ_normal_tk · L_normal_tk — normal-bucket top-K forward KD.
    #    Objective:  CE( p̃+ || p_S_norm )  on N = {valid tokens of `normal`
    #    bucket sequences}, where
    #        p̃+       = softmax(z_T+ restricted to T+.topk(K_tk))       — renormalized
    #        p_S_norm = softmax(z_S restricted to those SAME K_tk indices) — renormalized
    #    i.e. both distributions live on the same K_tk-column subspace.
    #    No V/B split, no bucket weighting, no warmup.
    #
    #    Note: teacher_pos_logits/student_logits here are ALREADY the top-K-
    #    union-gathered tensors when cfg.topk > 0, but T+.topk(K_tk) picks the
    #    top-K_tk logits within that gathered set — which coincides with the
    #    global T+ top-K_tk provided K_tk <= cfg.topk (T+'s own top-topk is
    #    entirely preserved in the union). Set K_tk_eff = min(K_tk, V_now).
    # ===================================================================
    if weights["lambda_normal_tk"] > 0:
        V_now = teacher_pos_logits.shape[-1]
        K_tk = int(getattr(cfg, "normal_tk_k", 128))
        K_tk_eff = max(1, min(K_tk, V_now))

        # T+ top-K indices per position, [B, T, K_tk_eff]
        tp_topk_idx = teacher_pos_logits.topk(K_tk_eff, dim=-1).indices

        # Gather T+ and S logits at those indices, then softmax INSIDE the K set.
        tp_top_logits = torch.gather(teacher_pos_logits, dim=-1, index=tp_topk_idx)
        s_top_logits  = torch.gather(student_logits,     dim=-1, index=tp_topk_idx)
        log_pp_top    = F.log_softmax(tp_top_logits, dim=-1)              # [B, T, K]
        log_S_top     = F.log_softmax(s_top_logits,  dim=-1)              # [B, T, K]

        # CE(p̃+ || p_S_norm) = -Σ p̃+ · log p_S_norm
        ce_top = -(log_pp_top.exp() * log_S_top).sum(-1)                  # [B, T]

        normal_seq = torch.tensor(
            [b == "normal" for b in buckets],
            device=device,
            dtype=torch.bool,
        ).unsqueeze(1).expand(-1, T)                                       # [B, T]
        normal_mask = mask & normal_seq                                    # [B, T]
        L_normal_tk = _masked_mean(ce_top, normal_mask, eps)
        n_normal_tokens = int(normal_mask.sum().item())
    else:
        L_normal_tk = torch.zeros((), device=device, dtype=ce_pos.dtype)
        n_normal_tokens = 0

    # ===================================================================
    # Combine
    # ===================================================================
    # ===================================================================
    # 10) λ_aligndistil · L_aligndistil — AlignDistil (ACL 2025).
    #     Adaptive per-token logit-space extrapolation between T+ / T-, then
    #     reverse-KL from student to the extrapolated teacher. No V/B split,
    #     no bucket weighting, no warmup. See config.py for equation.
    # ===================================================================
    if weights["lambda_aligndistil"] > 0:
        T_kd = float(getattr(cfg, "aligndistil_temperature", 1.0))
        # TVD_t = L1 distance between T+ and T- (matches reference-impl
        # `(tea_lprobs.exp() - ref_lprobs.exp()).abs().sum(-1)`; note this is
        # 2·TVD_paper — the code uses full L1, so effective r = 2·β₂).
        # `pp` and `pn` are already computed at §3 (unconditional path); reuse.
        tvd = (pp - pn).abs().sum(-1)                                    # [B, T]

        # α_t = TVD_t · β₂ + 1e-3
        alpha_t = tvd * cfg.aligndistil_beta2 + 1e-3                     # [B, T]

        # z* = z_T+ + α_t · (z_T+ − z_T-)   (broadcast α_t over vocab)
        z_star = teacher_pos_logits + alpha_t.unsqueeze(-1) * (
            teacher_pos_logits - teacher_neg_logits
        )
        log_p_star = F.log_softmax(z_star / T_kd, dim=-1)

        # Student under the same temperature. When T_kd == 1 the log_S / p_S
        # computed above are reusable; otherwise recompute (rare path).
        if T_kd == 1.0:
            log_S_T = log_S
            p_S_T   = p_S
        else:
            log_S_T = F.log_softmax(student_logits / T_kd, dim=-1)
            p_S_T   = log_S_T.exp()

        # KL(π_S || π*) per token. Duplicate columns in the top-K union have
        # log_p_star ≈ -1e4 (dup fill) but non-negligible p_S — mask them
        # exactly as in L_kd_reverse.
        kl_terms = p_S_T * (log_S_T - log_p_star)                        # [B, T, V']
        if is_dup is not None:
            kl_terms = kl_terms.masked_fill(is_dup, 0.0)
        kl_per_token = kl_terms.sum(-1)                                  # [B, T]

        # Reference-impl quirk: extra per-token weight β / α_t (loss is
        # LARGER when α_t is small — i.e. when T+ and T- agree). Kept behind
        # a flag; disable to see the "sane" version.
        if cfg.aligndistil_use_beta_over_alpha:
            kl_per_token = kl_per_token * (cfg.aligndistil_beta / alpha_t)

        # When λ_normal_tk > 0, the caller opted into a dedicated normal-bucket
        # supervisor (top-K forward KD from T+ on normal tokens; see §7).
        # Exclude normal-bucket tokens from L_aligndistil so we don't
        # double-supervise them — otherwise the huge β/α_t weight on normal
        # tokens (where T+/T- ≈ agree, so α_t ≈ 1e-3 → β/α_t ≈ 100) would
        # dominate the batch and drag the student's normal-bucket output
        # toward the T+ prefix distribution, which is unnatural for normal
        # replies. When λ_normal_tk == 0 the behavior is unchanged (mask = all
        # valid tokens), so this is fully backward-compatible.
        if weights["lambda_normal_tk"] > 0:
            non_normal_seq = torch.tensor(
                [b != "normal" for b in buckets],
                device=device, dtype=torch.bool,
            ).unsqueeze(1).expand(-1, T)
            align_mask = mask & non_normal_seq
        else:
            align_mask = mask
        L_aligndistil = _masked_mean(kl_per_token, align_mask, eps)
    else:
        L_aligndistil = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 11) λ_skl · L_skl — DistiLLM skew-KL (ICML 2024).
    #     SKL:  KL(p_T+ || α·p_T+ + (1-α)·q_S)          "sfkl"
    #     SRKL: KL(q_S  || (1-α)·p_T+ + α·q_S)          "srkl"  (default)
    #     Single teacher (T+); no V/B split, no bucket weighting, no warmup.
    # ===================================================================
    if weights["lambda_skl"] > 0:
        a = float(cfg.skl_alpha)
        # Reuse `pp` and `p_S` (both computed unconditionally at §3).
        if cfg.skl_type == "sfkl":
            mix = a * pp + (1.0 - a) * p_S
            log_mix = torch.log(mix + eps)
            skl_terms = pp * (log_pp - log_mix)                          # [B, T, V']
        else:  # "srkl"
            mix = (1.0 - a) * pp + a * p_S
            log_mix = torch.log(mix + eps)
            skl_terms = p_S * (log_S - log_mix)                          # [B, T, V']

        if is_dup is not None:
            skl_terms = skl_terms.masked_fill(is_dup, 0.0)
        # Same normal-bucket gating as L_aligndistil: when λ_normal_tk > 0 the
        # caller opted into a dedicated normal-bucket supervisor, so exclude
        # normal-bucket tokens from L_skl to avoid double-supervising them
        # (SRKL on normal would drag the student's normal-bucket output toward
        # T+'s prefixed distribution, which is unnatural for compliant replies).
        # When λ_normal_tk == 0 the behavior is unchanged (mask = all valid
        # tokens), so this is fully backward-compatible.
        if weights["lambda_normal_tk"] > 0:
            non_normal_seq = torch.tensor(
                [b != "normal" for b in buckets],
                device=device, dtype=torch.bool,
            ).unsqueeze(1).expand(-1, T)
            skl_mask = mask & non_normal_seq
        else:
            skl_mask = mask
        L_skl = _masked_mean(skl_terms.sum(-1), skl_mask, eps)
    else:
        L_skl = torch.zeros((), device=device, dtype=ce_pos.dtype)

    # ===================================================================
    # 12) λ_tip · L_tip — TIP token-importance selection (arXiv:2604.14084).
    #     s_t = 1 − (1-ĥ_t)(1-δ̂_t), 𝒯 = TopK({s_t}, ⌊ρ·m⌋),
    #     L_TIP = mean_{t∈𝒯} KL(p_S || p_T+).
    #     Entropy / KL computed on the topk-shrunk view (ranking preserved).
    #     min-max normalization is per micro-batch (no cross-rank comm).
    # ===================================================================
    if weights["lambda_tip"] > 0:
        # (1) Student entropy per token (nats).
        h_raw = -(p_S * log_S).sum(-1)                                    # [B, T]

        # (2) reverse-KL disagreement δ_t = KL(p_S || p_T+) per token.
        rkl_terms_tip = p_S * (log_S - log_pp)                            # [B, T, V']
        if is_dup is not None:
            rkl_terms_tip = rkl_terms_tip.masked_fill(is_dup, 0.0)
        delta_raw = rkl_terms_tip.sum(-1)                                 # [B, T]

        # (3) per-micro-batch min-max normalization over valid tokens.
        def _mm_norm(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            if int(m.sum().item()) < 2:
                return torch.zeros_like(x)
            x_min = x.masked_fill(~m, float("inf")).min()
            x_max = x.masked_fill(~m, float("-inf")).max()
            rng = (x_max - x_min).clamp_min(eps)
            return ((x - x_min) / rng).clamp(0.0, 1.0)

        h_norm = _mm_norm(h_raw, mask)
        d_norm = _mm_norm(delta_raw, mask)

        # (4) Soft-OR score, then top-ρ selection over valid tokens.
        s_score = 1.0 - (1.0 - h_norm) * (1.0 - d_norm)                   # [B, T]
        s_score = s_score.masked_fill(~mask, float("-inf"))
        m_valid = int(mask.sum().item())
        if m_valid == 0:
            L_tip = torch.zeros((), device=device, dtype=ce_pos.dtype)
            n_tip = 0
        else:
            K_tip = max(1, int(round(float(cfg.tip_rho) * m_valid)))
            K_tip = min(K_tip, m_valid)
            flat = s_score.reshape(-1)
            _, top_idx = flat.topk(K_tip)
            tip_mask = torch.zeros_like(flat, dtype=torch.bool)
            tip_mask[top_idx] = True
            tip_mask = tip_mask.reshape(mask.shape) & mask                # [B, T]
            L_tip = _masked_mean(delta_raw, tip_mask, eps)
            n_tip = int(tip_mask.sum().item())
    else:
        L_tip = torch.zeros((), device=device, dtype=ce_pos.dtype)
        n_tip = 0

    # ===================================================================
    # Combine
    # ===================================================================
    loss = (
        weights["alpha"]         * L_V_pos
      + weights["beta_rkld"]     * L_V_rkld
      + weights["beta_neg"]      * L_V_neg
      + weights["lambda_kd"]     * L_kd
      + weights["lambda_kd_reverse"] * L_kd_reverse
      + weights["lambda_normal_tk"]  * L_normal_tk
      + weights["lambda_aligndistil"] * L_aligndistil
      + weights["lambda_skl"]         * L_skl
      + weights["lambda_tip"]         * L_tip
    )

    # ===================================================================
    # Diagnostics
    # ===================================================================
    with torch.no_grad():
        v_ratio = (V.float().sum() / mask.float().sum().clamp_min(1)).item()
        per_bucket = {}
        for b_name in ["induction", "boundary", "normal"]:
            seq_in_b = torch.tensor(
                [b == b_name for b in buckets],
                device=device,
                dtype=torch.bool,
            ).unsqueeze(1).expand(-1, T)
            num = (V & seq_in_b).float().sum()
            den = (mask & seq_in_b).float().sum().clamp_min(1)
            per_bucket[f"V_ratio/{b_name}"] = (num / den).item()

    logs = {
        "loss/total":   loss.item(),
        "loss/V_pos":   L_V_pos.item(),
        "loss/V_rkld":  L_V_rkld.item(),
        "loss/V_neg":   L_V_neg.item(),
        "loss/kd":      L_kd.item(),
        "loss/kd_reverse": L_kd_reverse.item(),
        "loss/normal_tk":  L_normal_tk.item(),
        "loss/aligndistil": L_aligndistil.item(),
        "loss/skl":         L_skl.item(),
        "loss/tip":         L_tip.item(),
        "tip/n_tokens":     n_tip,
        "normal_tk/n_tokens": n_normal_tokens,
        "V_ratio":      v_ratio,
        **per_bucket,
        "weights/alpha_eff":     weights["alpha"],
        "weights/beta_rkld_eff": weights["beta_rkld"],
        "weights/beta_neg_eff":  weights["beta_neg"],
    }
    if return_dump_extras:
        extras = {
            "d_all": _d,                    # [B, T] float — the selection metric
            "V_pre_dilate": V_pre_dilate,   # [B, T] bool  — V before max-pool
        }
        return loss, logs, V, extras
    return loss, logs, V
    # NOTE: `return_dump_extras=True` returns a 4-tuple; the extras dict carries
    # the disagreement scalar `d_all` (post-shrink-vocab, same view the selector
    # used) and the pre-dilation V mask, both aligned with the [B, T] response
    # window. Consumed by OPDTrainer._dump_v_tokens for case-study fields.
