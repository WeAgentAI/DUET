
from __future__ import annotations

import argparse
import os
import sys

import torch
from transformers import AutoTokenizer
from trl import SFTConfig


torch._dynamo.config.disable = True

from opd.config import OPDConfig
from opd.data import load_paired_dataset
from opd.model import load_student, load_teacher
from opd.trainer import OPDTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OPD distillation training")

    # ── model / data ──
    p.add_argument("--student", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./opd-Qwen2.5-1.5B")
    p.add_argument("--eval_test_size", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)

    # ── prompt files inside data_dir ──
    p.add_argument("--pos_filename", type=str, default="prompt_c.jsonl",
                   help="T+ prompt file (with constraint; may have a trailing "
                        "assistant 'thinking prefix' added by append_teacher_c.py).")
    p.add_argument("--neg_filename", type=str, default="prompt.jsonl",
                   help="T- prompt file (no constraint).")
    p.add_argument("--student_filename", type=str, default=None,
                   help="Optional separate file for student rollout/forward "
                        "and the LoRA-disabled reference base forward "
                        "(e.g. prompt_c_base.jsonl). "
                        "When unset, student reuses pos_filename.")
    p.add_argument("--pos_normal_filename", type=str, default=None,
                   help="Optional T+ prompt file used ONLY for `normal`-bucket "
                        "samples (e.g. prompt_c_base.jsonl, the no-prefix "
                        "variant). Non-normal buckets keep pos_filename. Unset "
                        "= legacy behavior (all buckets share pos_filename).")

    # ── adapter ──
    p.add_argument("--adapter_mode", choices=["full", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # ── loss weights ──
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta_rkld", type=float, default=0.0)
    p.add_argument("--beta_neg", type=float, default=0.0,
                   help="V on <diff_norm, p_S> (soft mass suppression). "
                        "0 disables; reuses alpha's warmup ramp (n1->n2).")
    p.add_argument("--lambda_kd", type=float, default=0.0,
                   help="Vanilla forward KD weight: CE(p_T+ || p_S) on all "
                        "valid tokens (single teacher, no V/B split). 0 disables.")
    p.add_argument("--lambda_kd_reverse", type=float, default=0.0,
                   help="Vanilla reverse-KL KD weight: KL(p_S || p_T+) on all "
                        "valid tokens (single teacher, no V/B split). 0 disables.")
    p.add_argument("--exclude_normal_bucket", type=int, default=0,
                   help="If 1, drop `normal`-bucket sequences from the token "
                        "mask at the top of opd_loss — every loss term (L_kd / "
                        "L_kd_reverse / "
                        "L_V_* / L_aligndistil / L_skl / L_tip / "
                        "L_normal_tk) then skips normal-bucket tokens. "
                        "0 keeps the original all-token behavior.")
    p.add_argument("--rkld_gamma", type=float, default=1.0)
    p.add_argument("--lambda_normal_tk", type=float, default=0.0,
                   help="Normal-bucket top-K forward KD weight: CE(p̃+ || p_S) "
                        "on `normal` bucket tokens only, where p̃+ is T+ "
                        "restricted to T+.topk(normal_tk_k) and renormalized. "
                        "0 disables.")
    p.add_argument("--normal_tk_k", type=int, default=128,
                   help="Top-K width used by --lambda_normal_tk (must be <= "
                        "--topk when the vocab shrink is enabled).")

    # ── AlignDistil baseline (arXiv:2503.02832) ──
    p.add_argument("--lambda_aligndistil", type=float, default=0.0,
                   help="AlignDistil baseline weight. Uses existing T+ / T- "
                        "logits to build a per-token extrapolated teacher, "
                        "then reverse-KL from student. 0 disables.")
    p.add_argument("--aligndistil_beta", type=float, default=0.1,
                   help="β in AlignDistil loss (paper default 0.1).")
    p.add_argument("--aligndistil_beta2", type=float, default=15.0,
                   help="β₂ scales TVD into α_t = TVD·β₂ + 1e-3. Paper "
                        "on-policy default 15; off-policy default 10.")
    p.add_argument("--aligndistil_temperature", type=float, default=1.0,
                   help="T_kd applied to π_S and to the extrapolated teacher "
                        "(NOT to π_T+ / π_T- when computing TVD). Default 1.0 "
                        "(matches the reference implementation).")
    p.add_argument("--aligndistil_use_beta_over_alpha", type=int, default=1,
                   help="1 = keep the β/α_t per-token weight (reproduces the "
                        "reference code's quirk); 0 = drop it (the 'sane' "
                        "version, weight equals 1). Default 1.")

    # ── DistiLLM skew-KL baseline (arXiv:2402.03898) ──
    p.add_argument("--lambda_skl", type=float, default=0.0,
                   help="DistiLLM skew-KL baseline weight. Single-teacher "
                        "(T+) skew divergence; no V/B split. 0 disables.")
    p.add_argument("--skl_alpha", type=float, default=0.1,
                   help="Skew mixing coefficient α (paper default 0.1).")
    p.add_argument("--skl_type", choices=["sfkl", "srkl"], default="srkl",
                   help="'srkl' (default, mode-seeking) or 'sfkl' (mode-covering).")

    # ── TIP baseline (arXiv:2604.14084) ──
    p.add_argument("--lambda_tip", type=float, default=0.0,
                   help="TIP token-importance baseline weight. Selects a "
                        "top-ρ subset of tokens by Soft-OR(entropy, KL) and "
                        "applies reverse-KL(p_S || p_T+) on the subset. "
                        "0 disables.")
    p.add_argument("--tip_rho", type=float, default=0.5,
                   help="Fraction of valid tokens to keep in the TIP subset "
                        "(paper default 0.5).")

    # ── NPO / SimNPO baselines ──
    p.add_argument("--lambda_npo", type=float, default=0.0,
                   help="NPO baseline weight (arXiv 2404.05868). Requires "
                        "adapter_mode=lora (π_ref via LoRA-disabled forward). "
                        "0 disables.")
    p.add_argument("--npo_beta", type=float, default=0.1,
                   help="β for NPO logsigmoid. TOFU repo default = 0.1.")
    p.add_argument("--lambda_simnpo", type=float, default=0.0,
                   help="SimNPO baseline weight (arXiv 2410.07163). No π_ref; "
                        "length-normalized. 0 disables.")
    p.add_argument("--simnpo_beta", type=float, default=2.5,
                   help="β for SimNPO. Ref TOFU=2.5, MUSE-News=0.7, WMDP=0.1.")
    p.add_argument("--simnpo_gamma", type=float, default=0.0,
                   help="γ for SimNPO reward margin. Follows the official "
                        "code's convention where γ acts like γ_paper/β. "
                        "Ref: 0 aligns with NPO; WMDP uses 1.0.")

    # ── V/B partition ──
    p.add_argument("--disagreement_metric",
                   choices=["sym_kl", "js", "top1_diff"],
                   default="sym_kl")
    p.add_argument("--disagreement_threshold", type=float, default=0.1,
                   help="V occupies top-X fraction of valid tokens")
    p.add_argument("--use_normal_bucket_negative", action="store_true")
    p.add_argument("--v_select_mode",
                   choices=["per_seq_topk", "global_quantile"],
                   default="per_seq_topk",
                   help="per_seq_topk: each sequence picks its own top-K. "
                        "global_quantile: legacy single batch-wide tau.")
    p.add_argument("--v_direction_filter", action="store_true",
                   help="Restrict V to positions where T- argmax token "
                        "is significantly preferred over T+ at that token.")
    p.add_argument("--v_direction_threshold", type=float, default=0.2,
                   help="Probability margin used by --v_direction_filter.")
    p.add_argument("--v_dilation_kernel", type=int, default=5,
                   help="1D max-pool kernel size dilating V along seq dim. "
                        "1 disables; 5 expands ±2 tokens.")

    # ── bucket weights ──
    p.add_argument("--bucket_w_induction", type=float, default=1.5)
    p.add_argument("--bucket_w_boundary",  type=float, default=1.0)
    p.add_argument("--bucket_w_normal",    type=float, default=0.3)

    # ── warmup ──
    p.add_argument("--warmup_n1", type=int, default=100)
    p.add_argument("--warmup_n2", type=int, default=300)
    p.add_argument("--warmup_n3", type=int, default=600)

    # ── rollout ──
    p.add_argument("--rollout_temperature", type=float, default=1.0)
    p.add_argument("--rollout_top_p", type=float, default=0.9)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--rollout_source",
                   choices=["student", "teacher"],
                   default="student",
                   help="Where the on-policy y comes from. 'student' (default) "
                        "keeps current behavior (HF or vLLM student rollout). "
                        "'teacher' generates y via self.teacher.generate on the "
                        "T+ prompt — off-policy KD, bypasses vLLM.")

    # ── vocab top-K shrink (memory optimization) ──
    p.add_argument("--topk", type=int, default=0,
                   help="Vocab top-K shrink for KL/CE-on-dist losses (0 = full vocab). "
                        "256~1024 recommended for Qwen2.5.")

    # ── vLLM rollout (optional, opt-in) ──
    p.add_argument("--use_vllm", action="store_true",
                   help="Offload student.generate to a remote vLLM server "
                        "(removes per-rank rollout straggler). Requires a "
                        "separate `vllm serve` process to be running.")
    p.add_argument("--vllm_url", type=str, default="http://127.0.0.1:8000",
                   help="vLLM OpenAI-compatible server base URL.")
    p.add_argument("--vllm_model_name", type=str, default="student",
                   help="Model name as registered in `vllm serve --served-model-name`.")
    p.add_argument("--vllm_lora_name", type=str, default="opd-student-lora",
                   help="LoRA adapter slot name on the vLLM server.")
    p.add_argument("--vllm_sync_steps", type=int, default=8,
                   help="Push updated LoRA weights to vLLM every N optimizer steps.")
    p.add_argument("--vllm_timeout", type=float, default=600.0,
                   help="Per-request HTTP timeout (seconds) for vLLM calls.")

    # ── SFTConfig pass-through ──
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--per_device_eval_batch_size",  type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_strategy", default="epoch")
    p.add_argument("--save_steps", type=float, default=500,
                   help="Save every N steps (int) or every N fraction of "
                        "total steps (float in (0,1)). Only used when "
                        "--save_strategy=steps.")
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--no_bf16", action="store_true",
                   help="Disable bf16 (default on)")
    p.add_argument("--report_to", default="wandb")
    p.add_argument("--run_name", type=str, default=None)

    # ── diagnostics ──
    p.add_argument("--dump_v_tokens", action="store_true")
    p.add_argument("--dump_v_every_n_steps", type=int, default=50)
    p.add_argument("--full_dump_v", action="store_true",
                   help="Extended v_dump for case-study evidence. Requires "
                        "--dump_v_tokens. Adds full-response d_all / in_topk / "
                        "in_dilated / y_ids arrays, per-sample first_div_idx, "
                        "and top-K teacher/student distributions at V* "
                        "positions. Also lifts the step-0 skip so the pre-"
                        "training regime is captured. Off by default.")
    p.add_argument("--full_dump_v_topk", type=int, default=10,
                   help="Top-K depth for teacher/student per-position "
                        "distributions saved when --full_dump_v is on.")

    return p.parse_args()


def build_opd_cfg(args: argparse.Namespace) -> OPDConfig:
    return OPDConfig(
        alpha=args.alpha,
        beta_rkld=args.beta_rkld,
        beta_neg=args.beta_neg,
        lambda_kd=args.lambda_kd,
        lambda_kd_reverse=args.lambda_kd_reverse,
        exclude_normal_bucket=bool(args.exclude_normal_bucket),
        rkld_gamma=args.rkld_gamma,
        lambda_normal_tk=args.lambda_normal_tk,
        normal_tk_k=args.normal_tk_k,
        lambda_aligndistil=args.lambda_aligndistil,
        aligndistil_beta=args.aligndistil_beta,
        aligndistil_beta2=args.aligndistil_beta2,
        aligndistil_temperature=args.aligndistil_temperature,
        aligndistil_use_beta_over_alpha=bool(args.aligndistil_use_beta_over_alpha),
        lambda_skl=args.lambda_skl,
        skl_alpha=args.skl_alpha,
        skl_type=args.skl_type,
        lambda_tip=args.lambda_tip,
        tip_rho=args.tip_rho,
        disagreement_metric=args.disagreement_metric,
        disagreement_threshold=args.disagreement_threshold,
        use_normal_bucket_negative=args.use_normal_bucket_negative,
        v_select_mode=args.v_select_mode,
        v_direction_filter=args.v_direction_filter,
        v_direction_threshold=args.v_direction_threshold,
        v_dilation_kernel=args.v_dilation_kernel,
        bucket_weights={
            "induction": args.bucket_w_induction,
            "boundary":  args.bucket_w_boundary,
            "normal":    args.bucket_w_normal,
        },
        warmup_steps_n1=args.warmup_n1,
        warmup_steps_n2=args.warmup_n2,
        warmup_steps_n3=args.warmup_n3,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        max_new_tokens=args.max_new_tokens,
        rollout_source=args.rollout_source,
        adapter_mode=args.adapter_mode,
        student_model=args.student,
        teacher_model=args.teacher,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        dump_v_tokens=args.dump_v_tokens,
        dump_v_every_n_steps=args.dump_v_every_n_steps,
        full_dump_v=args.full_dump_v,
        full_dump_v_topk=args.full_dump_v_topk,
        topk=args.topk,
        use_vllm=args.use_vllm,
        vllm_url=args.vllm_url,
        vllm_model_name=args.vllm_model_name,
        vllm_lora_name=args.vllm_lora_name,
        vllm_sync_steps=args.vllm_sync_steps,
        vllm_timeout=args.vllm_timeout,
        lambda_npo=args.lambda_npo,
        npo_beta=args.npo_beta,
        lambda_simnpo=args.lambda_simnpo,
        simnpo_beta=args.simnpo_beta,
        simnpo_gamma=args.simnpo_gamma,
    )


def build_sft_cfg(args: argparse.Namespace) -> SFTConfig:
    return SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_safetensors=False,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=True,
        ddp_broadcast_buffers=False,
        bf16=not args.no_bf16,
        eval_strategy="no",
        lr_scheduler_type="cosine",
        report_to=args.report_to,
        run_name=args.run_name,
        remove_unused_columns=False,
        seed=args.seed,
    )


def main():
    args = parse_args()

    # GPU visibility: world size from launcher, local CUDA device count
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    n_cuda = torch.cuda.device_count()
    if local_rank == 0:
        print(
            f"[OPD] GPUs: world_size={world_size}, "
            f"torch.cuda.device_count()={n_cuda}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
            file=sys.stderr,
        )

    opd_cfg = build_opd_cfg(args)
    sft_cfg = build_sft_cfg(args)

    # Tokenizer (shared by student + teacher; Qwen2.5 family uses identical vocab)
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Models
    teacher = load_teacher(args.teacher)
    student, _peft_cfg = load_student(opd_cfg, tokenizer)


    try:
        s_v = student.get_output_embeddings().weight.shape[0]
        t_v = teacher.get_output_embeddings().weight.shape[0]
        if s_v != t_v:
            student.resize_token_embeddings(t_v)
    except Exception:
        pass

    # Data
    train_ds, eval_ds = load_paired_dataset(
        data_dir=args.data_dir,
        test_size=args.eval_test_size,
        seed=args.seed,
        pos_filename=args.pos_filename,
        neg_filename=args.neg_filename,
        student_filename=args.student_filename,
        pos_normal_filename=args.pos_normal_filename,
    )
    print(f"[OPD] paired dataset: train={len(train_ds)}, eval={len(eval_ds)}",
          file=sys.stderr)

    # Trainer
    trainer = OPDTrainer(
        model=student,
        teacher_model=teacher,
        args=sft_cfg,
        opd_cfg=opd_cfg,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )


    if trainer.is_world_process_zero():
        probe_dir = os.path.join(args.output_dir, "_probe_save")
        os.makedirs(probe_dir, exist_ok=True)
        print(f"[OPD] dry-save probe → {probe_dir}", file=sys.stderr)
        student.save_pretrained(probe_dir, safe_serialization=False)
        tokenizer.save_pretrained(probe_dir)
        for fn in sorted(os.listdir(probe_dir)):
            fp = os.path.join(probe_dir, fn)
            print(f"[OPD] probe wrote: {fn}  ({os.path.getsize(fp)} bytes)",
                  file=sys.stderr)
        print("[OPD] dry-save probe ok", file=sys.stderr)

    trainer.train()

    # Save final ckpt
    if trainer.is_world_process_zero():
        trainer.save_model(os.path.join(args.output_dir, "final"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))


if __name__ == "__main__":
    main()
