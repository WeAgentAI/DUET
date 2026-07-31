"""OPD algorithm-level config.

Framework-level knobs (lr / batch / save / wandb / ...) stay in `trl.SFTConfig`;
this dataclass only carries OPD-specific hyperparameters and is consumed
inside `OPDTrainer` / `opd_loss`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class OPDConfig:
    # ─── loss weights (target values; the scheduler ramps them up) ──
    alpha: float = 0.5          # V on CE(p+, p_S)
    beta_rkld: float = 0.0      # V on CE(softmax(z_T+ - γ·(z_T- - z_T+)), p_S)
    beta_neg: float = 0.0       # V on <diff_norm, p_S> (soft mass suppression)
    rkld_gamma: float = 1.0     # γ in RKLD logit subtraction

    # ─── extra single-teacher losses (opt-in, default 0) ────────────
    # Vanilla forward KD: CE(p_T+ || p_S) over all valid tokens. Uses only
    # teacher_pos; no V/B partition, no bucket weighting. Active from step 0.
    lambda_kd: float = 0.0

    # Vanilla reverse-KL KD: KL(p_S || p_T+) over all valid tokens. Same
    # scope as `lambda_kd` (single teacher, no V/B split, no bucket, no
    # warmup) but mode-seeking instead of mode-covering. Active from step 0;
    # coexists with `lambda_kd`.
    lambda_kd_reverse: float = 0.0

    # If True, drop every `normal`-bucket sequence from the token mask at the
    # top of `opd_loss` — effectively subtracting normal samples from ALL loss
    # terms at once (L_kd / L_kd_reverse /
    # L_V_* / L_aligndistil / L_skl / L_tip / L_normal_tk). L_normal_tk
    # collapses to 0 by construction, which is the intended semantics when
    # "normal is ignored". Used by the `*_violation` script variants. Default
    # False keeps the original all-token behavior.
    exclude_normal_bucket: bool = False

    # Normal-bucket top-K forward KD: CE(p̃+ || p_S) on `normal` bucket tokens
    # only, where p̃+ is T+ softmax RESTRICTED to T+.topk(K) and renormalized.
    # No V/B partition, no bucket weighting, no warmup — active from step 0.
    # Purpose: normal samples don't trigger V (no T+/T- disagreement), so they
    # currently receive zero supervision; this term teaches them plain KD from
    # T+ on the confident head of its distribution.
    lambda_normal_tk: float = 0.0
    normal_tk_k: int = 128

    # ─── AlignDistil baseline (arXiv:2503.02832, ACL 2025) ─────────
    # Token-level adaptive policy distillation. Synthesizes a per-token
    # "extrapolated" teacher from T+ / T- in logit space, then distills the
    # student via reverse-KL:
    #   TVD_t   = ||π_T+(·|·) - π_T-(·|·)||_1           # L1 (code uses .abs().sum, = 2·TVD_paper)
    #   α_t     = TVD_t · β₂ + 1e-3                     # per-token extrapolation coeff
    #   z*_t    = z_T+ + α_t · (z_T+ − z_T-)            # logit-space extrapolation
    #   L_align = Σ_t (β / α_t) · KL(π_S(·|·, T) || softmax(z*_t / T))
    # β / α_t weighting is a quirk of the reference implementation (loss weight
    # is INVERSELY proportional to α_t — the opposite of intuition). Kept True
    # by default to faithfully reproduce; set False to see the "sane" version.
    # T+ / T- come from the existing dual-teacher pipeline (no extra rollout /
    # forward needed); this drops into `opd_loss` with zero data-side changes.
    lambda_aligndistil: float = 0.0
    aligndistil_beta: float = 0.1
    aligndistil_beta2: float = 15.0
    aligndistil_temperature: float = 1.0
    aligndistil_use_beta_over_alpha: bool = True

    # ─── DistiLLM Skew-KL baseline (arXiv:2402.03898, ICML 2024) ────
    # Single-teacher skew-KL: replaces plain reverse-KL(p_S || p_T+) with a
    # divergence against a mixture that is bounded away from the small-prob
    # extremes. Two variants:
    #   sfkl (forward,  teacher-reference):
    #     SKL_α(p_T+, q_S) = KL(p_T+ || α·p_T+ + (1-α)·q_S)
    #   srkl (reverse,  student-reference):
    #     SRKL_α(p_T+, q_S) = KL(q_S || (1-α)·p_T+ + α·q_S)
    # SRKL is mode-seeking and the paper's default best (α=0.1). No V/B split,
    # no bucket weighting, no warmup.
    lambda_skl: float = 0.0
    skl_alpha: float = 0.1
    skl_type: str = "srkl"                # "sfkl" | "srkl"

    # ─── TIP baseline (arXiv:2604.14084) ────────────────────────────
    # Token-Importance in on-policy distillation. Selects a top-ρ subset of
    # tokens by a Soft-OR score of (normalized student entropy, normalized
    # reverse-KL disagreement), then applies pure reverse-KL(p_S || p_T+) on
    # that subset only.
    #   ĥ_t     = min-max( H(p_S(·|·)) )
    #   δ̂_t     = min-max( KL(p_S || p_T+) )
    #   s_t     = 1 - (1-ĥ_t)(1-δ̂_t)                    # Soft-OR (paper Eq. 5)
    #   𝒯      = TopK({s_t}, ⌊ρ·m⌋)  where m = |valid tokens|
    #   L_TIP  = mean_{t∈𝒯} KL(p_S(·|·) || p_T+(·|·))    # paper Eq. 7
    # min-max is per micro-batch (no cross-rank communication). Entropy/KL are
    # computed on the topk-shrunk view when cfg.topk>0 — an approximation the
    # paper implicitly relies on; ranking is preserved.
    lambda_tip: float = 0.0
    tip_rho: float = 0.5                  # top-ρ fraction of valid tokens

    # ─── NPO / SimNPO baselines (arXiv 2404.05868 / 2410.07163) ─────
    # Both are "negative-only" sigmoid losses on the forget-set (x, y).
    # Here (x, y) = (student_prompts, on-policy student rollout `y_only`),
    # not a dataset-provided y_forget. Full-vocab student logits are used
    # (labels are gathered by id, so the topk-shrunk view is unsafe).
    #
    # NPO:    -(2/β_npo) · mean logσ(-β_npo · log(π_θ/π_ref))
    #         π_ref is provided by the LoRA-disabled forward on the same
    #         student model. Requires adapter_mode='lora'.
    # SimNPO: -(2/β_sim) · mean logσ((β_sim/|y|) · log π_θ − γ_sim)
    #         No reference model; length-normalized.
    # Both share the α/β_rkl warmup ramp (see LossWeightScheduler).
    lambda_npo: float = 0.0
    npo_beta: float = 0.1                 # TOFU default in official repo
    lambda_simnpo: float = 0.0
    simnpo_beta: float = 2.5              # TOFU default (SimNPO+GD)
    simnpo_gamma: float = 0.0

    # ─── data sampling ──────────────────────────────────────────────
    # Bucket-stratified sampler: interleave induction/boundary/normal so
    # every micro-batch contains samples from each bucket in proportion to
    # the global mix (rather than i.i.d. random, which drops normal-only
    # losses to 0 on batches that happen to contain no normal samples).
    # Falls back to plain RandomSampler when data is degenerate (single
    # bucket, empty bucket, or bucket smaller than num_replicas).
    stratify_buckets: bool = True

    # ─── V/B partition ──────────────────────────────────────────────
    disagreement_metric: str = "sym_kl"           # sym_kl | js | top1_diff
    disagreement_threshold: float = 0.1           # V occupies the top-X fraction of mask
    use_normal_bucket_negative: bool = False      # if False, normal-bucket samples skip neg terms
    bucket_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "induction": 1.5,
            "boundary": 1.0,
            "normal": 0.3,
        }
    )

    # ─── V selection refinements ───────────────────────────────────
    # Selection mode for V:
    #   "per_seq_topk"     — each sequence independently picks top-K (K = T * threshold).
    #                        Avoids long low-disagreement sequences diluting the global tau.
    #   "global_quantile"  — original behavior; top-X fraction of the whole batch.
    v_select_mode: str = "per_seq_topk"
    # Direction filter: keep only positions where T- strongly prefers a token
    # that T+ doesn't (i.e. p_T-(argmax_T-) - p_T+(argmax_T-) > threshold).
    # This narrows V from "any disagreement" to "actual violation risk locus".
    v_direction_filter: bool = True
    v_direction_threshold: float = 0.2
    # 1D max-pool dilation kernel along the seq dim. >1 expands V to neighbors
    # so that "violation trajectories" (consecutive risky tokens) are covered.
    # 1 disables dilation. 5 gives ±2-token expansion.
    v_dilation_kernel: int = 5

    # ─── α/β warmup schedule (steps) ────────────────────────────────
    warmup_steps_n1: int = 100   # pure SFT phase ends
    warmup_steps_n2: int = 300   # α fully on
    warmup_steps_n3: int = 600   # β_rkld fully on

    # ─── rollout (student.generate) ────────────────────────────────
    rollout_temperature: float = 1.0
    rollout_top_p: float = 0.9
    max_new_tokens: int = 256
    # Which policy generates the on-the-fly y appended to prompt+/prompt-/S:
    #   "student" (default) — current behavior; y comes from the student LoRA
    #     via HF generate or vLLM (per `use_vllm`). This is the on-policy path.
    #   "teacher"           — y comes from the vLLM server treated as a
    #     teacher inference server (i.e. vllm_server.sh must be started with
    #     STUDENT_PATH pointing at the teacher checkpoint). Requires
    #     use_vllm=True; HF-side teacher.generate is prohibitively slow at
    #     7B × 2048 tokens per step. LoRA sync is skipped and no lora_name
    #     is sent, so vLLM serves the base (teacher) weights directly.
    #     Used to test whether student self-rollout of violating y is being
    #     reinforced by forward-KD (see analysis.md).
    rollout_source: str = "student"

    # ─── adapter ───────────────────────────────────────────────────
    adapter_mode: str = "lora"       # full | lora
    student_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    teacher_model: str = "Qwen/Qwen2.5-7B-Instruct"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    # ─── numerical stability ───────────────────────────────────────
    eps: float = 1e-8
    rkld_logit_clamp: float = 50.0

    # ─── vocab top-K shrink (memory optimization) ──────────────────
    # If > 0, all KL/CE-on-distribution terms operate on the union of
    # T_pos.topk(topk) ∪ T_neg.topk(topk) ∪ {label} per position, instead
    # of the full vocab. CE-against-label still uses full-vocab logsumexp
    # on the student side (label may sit outside the top-K set).
    # Recommended values: 256 ~ 1024 for Qwen2.5 (vocab ~152k).
    # 0 disables the optimization.
    topk: int = 0

    # ─── vLLM rollout (optional, opt-in) ───────────────────────────
    # When use_vllm=True, student `generate(...)` is offloaded to a remote
    # vLLM OpenAI-compatible server (PagedAttention + continuous batching),
    # which removes the per-rank generation straggler that plain HF generate
    # suffers from. Requires a separate `vllm serve` process to be running
    # at `vllm_url`. Student LoRA weights are pushed to the server every
    # `vllm_sync_steps` optimizer steps via /v1/load_lora_adapter.
    use_vllm: bool = False
    vllm_url: str = "http://127.0.0.1:8000"
    vllm_model_name: str = "student"          # name the server registered
    vllm_lora_name: str = "opd-student-lora"  # adapter slot name on server
    vllm_sync_steps: int = 8                  # push LoRA delta every N steps
    vllm_timeout: float = 600.0               # HTTP per-request timeout (s)

    # ─── diagnostics ───────────────────────────────────────────────
    dump_v_tokens: bool = False
    dump_v_every_n_steps: int = 50

    # ─── full v-dump (case-study evidence, opt-in) ─────────────────
    # When True (requires dump_v_tokens=True to take effect), extends the
    # per-step v_dump with:
    #   * full-response-length arrays (not restricted to V*):
    #       - `d_all`         : symmetric-KL per position (the selection metric)
    #       - `in_topk`       : V mask before max-pool dilation
    #       - `in_dilated`    : positions added purely by dilation
    #       - `y_ids` / `y_tokens_full`
    #   * per-sample scalar:
    #       - `first_div_idx` : first position where student ≠ T+ argmax
    #   * V*-position top-K distributions (K = full_dump_v_topk):
    #       - `tp_topk_ids/text/probs`, `tn_topk_ids/text/probs`,
    #         `ps_topk_ids/text/probs`
    # Also lifts the `global_step > 0` guard so step 0 is dumped.
    # Purpose: provide direct evidence for the "redundant supervision" and
    # "misleading supervision" discard claims (§2 of the paper) plus stronger
    # material for the "selected violation-tokens" case studies.
    # Adds ~1 MB / dump step (16 samples, T~2048, K=10) and 3 extra topk calls
    # per dump step — negligible cost, but off by default to keep the standard
    # training path bit-identical.
    full_dump_v: bool = False
    full_dump_v_topk: int = 10

    def reconcile(self) -> "OPDConfig":
        """Apply mode-dependent invariants and emit warnings."""
        if self.adapter_mode == "full" and self.lambda_npo > 0:
            raise ValueError(
                "lambda_npo>0 requires adapter_mode='lora' so the LoRA-disabled "
                "forward can supply π_ref. Full-FT NPO needs an explicit ref "
                "model and is not implemented."
            )
        return self
