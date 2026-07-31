
from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from transformers import GenerationConfig, PreTrainedTokenizerBase
from trl import SFTConfig
from trl.models import prepare_deepspeed
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer

from opd.config import OPDConfig
from opd.data.collator import DataCollatorForOPD
from opd.data.stratified_sampler import StratifiedBucketSampler
from opd.losses.components import opd_loss
from opd.losses.npo import compute_npo, compute_simnpo
from opd.losses.schedule import LossWeightScheduler
from opd.rollout import VLLMClient
from opd.trainer.utils import build_full, has_adapter, maybe_disable_adapter


class OPDTrainer(SFTTrainer):
    _tag_names = ["trl", "opd"]

    def __init__(
        self,
        *,
        model,
        teacher_model,
        args: SFTConfig,
        opd_cfg: OPDConfig,
        processing_class: PreTrainedTokenizerBase,
        train_dataset,
        eval_dataset=None,
        callbacks=None,
        **kwargs,
    ):
        # OPDConfig invariants
        opd_cfg.reconcile()
        self.opd_cfg = opd_cfg
        self.weight_sched = LossWeightScheduler(opd_cfg)
        self._has_adapter_flag = has_adapter(model)

        # framework setup
        args.remove_unused_columns = False
        data_collator = DataCollatorForOPD(
            tokenizer=processing_class,
            max_length=args.max_length,
        )

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            **kwargs,
        )

        # teacher: dual-forward on prompt+ / prompt-; shares one set of weights
        if self.is_deepspeed_enabled:
            self.teacher = prepare_deepspeed(teacher_model, self.accelerator)
        else:
            self.teacher = self.accelerator.prepare_model(
                teacher_model, evaluation_mode=True
            )

        self.gen_cfg = GenerationConfig(
            max_new_tokens=opd_cfg.max_new_tokens,
            temperature=opd_cfg.rollout_temperature,
            top_p=opd_cfg.rollout_top_p,
            top_k=0,
            do_sample=True,
            use_cache=not args.gradient_checkpointing,
            pad_token_id=processing_class.pad_token_id,
        )
        # multi-EOS chat models (Llama-3 / Qwen): forward eos_token_id
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if gen_eos is not None:
            self.gen_cfg.eos_token_id = gen_eos

        # ── vLLM rollout (optional) ──
        # Only rank 0 owns the HTTP client and pushes LoRA deltas; other ranks
        # receive results via torch.distributed broadcast.
        self.vllm: Optional[VLLMClient] = None
        self._last_vllm_sync_step: int = -1
        self._vllm_lora_tmpdir: Optional[str] = None
        if opd_cfg.use_vllm:
            if self.accelerator.is_main_process:
                self.vllm = VLLMClient(
                    base_url=opd_cfg.vllm_url,
                    model_name=opd_cfg.vllm_model_name,
                    timeout=opd_cfg.vllm_timeout,
                )
                try:
                    self.vllm.health_check()
                except Exception as e:
                    raise RuntimeError(
                        f"[OPD] use_vllm=True but vLLM server at "
                        f"{opd_cfg.vllm_url} is not reachable: {e!r}"
                    )
                self._vllm_lora_tmpdir = tempfile.mkdtemp(prefix="opd-vllm-lora-")
                print(
                    f"[OPD] vLLM rollout enabled: url={opd_cfg.vllm_url} "
                    f"sync_steps={opd_cfg.vllm_sync_steps} "
                    f"lora_dir={self._vllm_lora_tmpdir}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Bucket-stratified sampler override.
    # Trainer's default is RandomSampler / DistributedSampler, which lets
    # random micro-batches happen to contain zero `normal` samples — that
    # zeroes out L_normal_tk (and any bucket-conditioned term) for those
    # steps. StratifiedBucketSampler interleaves buckets so each micro-batch
    # sees each bucket at ~its global rate. Falls back to RandomSampler on
    # degenerate distributions (single bucket / empty bucket / bucket
    # smaller than DDP world size).
    # ------------------------------------------------------------------
    def _get_train_sampler(self, train_dataset=None):
        if not getattr(self.opd_cfg, "stratify_buckets", True):
            return super()._get_train_sampler(train_dataset)

        ds = train_dataset if train_dataset is not None else self.train_dataset
        if ds is None or "bucket" not in getattr(ds, "column_names", []):
            return super()._get_train_sampler(train_dataset)

        buckets = list(ds["bucket"])
        sampler = StratifiedBucketSampler(
            buckets=buckets,
            num_replicas=self.accelerator.num_processes,
            seed=self.args.seed,
        )
        if self.is_world_process_zero():
            s = sampler.stats()
            mode = "fallback=random" if s["fallback"] else "stratified"
            frac_str = ", ".join(
                f"{b}={s['counts'][b]}({s['fractions'][b]*100:.1f}%)"
                for b in sorted(s["counts"].keys())
            )
            print(
                f"[OPD] StratifiedBucketSampler: {mode}, n={s['n']}, "
                f"world={s['num_replicas']}, buckets: {frac_str}",
                flush=True,
            )
        return sampler

    # ------------------------------------------------------------------
    # Skip TRL's default tokenize step: our DataCollatorForOPD consumes the
    # paired schema (messages_pos / messages_neg) directly, so the rows have
    # no "text" column for SFTTrainer._prepare_dataset to chew on.
    # ------------------------------------------------------------------
    def _prepare_dataset(self, dataset, *args, **kwargs):
        return dataset

    # ------------------------------------------------------------------
    # Rollout backends
    # ------------------------------------------------------------------
    def _rollout_hf(
        self,
        model: torch.nn.Module,
        prompts: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """In-process HF generate. Each rank runs its own batch."""
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped:
            gen = unwrapped.generate(
                input_ids=prompts,
                attention_mask=prompt_mask,
                generation_config=self.gen_cfg,
                return_dict_in_generate=True,
            )
        return gen.sequences[:, prompts.shape[1]:]   # generated tokens only

    def _maybe_sync_lora_to_vllm(self) -> None:
        """If due, save the current student LoRA to disk and ask the vLLM
        server to hot-reload it. No-op on non-main ranks."""
        if self.vllm is None:
            return
        if not self._has_adapter_flag:
            return  # full-FT not supported by hot-reload path yet
        step = int(self.state.global_step)
        if step == self._last_vllm_sync_step:
            return
        if step % max(1, self.opd_cfg.vllm_sync_steps) != 0:
            return

        # Save LoRA adapter to a versioned subdir, then point vLLM at it.
        assert self._vllm_lora_tmpdir is not None
        ver_dir = os.path.join(self._vllm_lora_tmpdir, f"step{step}")
        os.makedirs(ver_dir, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(self.model)
        try:
            unwrapped.save_pretrained(
                ver_dir,
                safe_serialization=True,
                save_embedding_layers=False,
            )
        except Exception as e:
            print(f"[OPD] LoRA save failed at step {step}: {e!r}", flush=True)
            return


        self.vllm.unload_lora(self.opd_cfg.vllm_lora_name)
        try:
            self.vllm.load_lora(self.opd_cfg.vllm_lora_name, ver_dir)
            self._last_vllm_sync_step = step
        except Exception as e:
            body = getattr(getattr(e, "response", None), "text", "")
            print(
                f"[OPD] vLLM load_lora failed at step {step}: {e!r} body={body!r}",
                flush=True,
            )

    def _rollout_vllm(
        self,
        prompts: torch.Tensor,             # [B_local, P], left-padded
        prompt_mask: torch.Tensor,         # [B_local, P]
        use_teacher: bool = False,
    ) -> torch.Tensor:
        """Offload rollout to the remote vLLM server.

        Workflow:
          1) All ranks all_gather their (variable-length) prompt token ids.
          2) Rank 0 calls vLLM, gets back generations.
          3) Rank 0 broadcasts the generation tensor back, sliced per-rank.

        When `use_teacher=True` (ablation path):
          * Skips `_maybe_sync_lora_to_vllm` — the teacher is served without
            any adapter, so LoRA sync is meaningless.
          * Sends `lora_name=None` so vLLM routes the request to the base
            served model (must be teacher weights). It's the caller's job
            to make sure vllm_server.sh was launched with STUDENT_PATH
            pointing at the teacher checkpoint.
        """
        pad_id = self.processing_class.pad_token_id
        device = prompts.device

        # Strip left padding so we send the actual prompt tokens.
        prompt_ids_per_sample: List[List[int]] = []
        for i in range(prompts.shape[0]):
            ids = prompts[i].tolist()
            m = prompt_mask[i].tolist()
            prompt_ids_per_sample.append(
                [tok for tok, mm in zip(ids, m) if mm == 1]
            )

        # Gather across ranks → rank 0 has the full batch
        gathered: List[List[List[int]]] = [None] * self.accelerator.num_processes
        if dist.is_available() and dist.is_initialized():
            dist.all_gather_object(gathered, prompt_ids_per_sample)
        else:
            gathered = [prompt_ids_per_sample]

        # Rank 0: call vLLM, then broadcast outputs back
        if self.accelerator.is_main_process:
            if not use_teacher:
                self._maybe_sync_lora_to_vllm()
            flat_prompts: List[List[int]] = [p for r in gathered for p in r]
            eos_ids = self.gen_cfg.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]

            gen_tensor = self.vllm.generate(
                prompt_token_ids=flat_prompts,
                max_new_tokens=self.gen_cfg.max_new_tokens,
                temperature=self.gen_cfg.temperature,
                top_p=self.gen_cfg.top_p,
                eos_token_ids=eos_ids,
                pad_token_id=pad_id,
                lora_name=(
                    None if use_teacher else
                    (self.opd_cfg.vllm_lora_name if self._has_adapter_flag else None)
                ),
            )  # [sum_B, L_gen], cpu
            payload = [int(gen_tensor.shape[0]), int(gen_tensor.shape[1])]
        else:
            payload = [0, 0]

        # Broadcast shape, then the tensor itself
        shape_t = torch.tensor(payload, dtype=torch.long, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(shape_t, src=0)
        total_B, L_gen = int(shape_t[0].item()), int(shape_t[1].item())

        if self.accelerator.is_main_process:
            full = gen_tensor.to(device)
        else:
            full = torch.full((total_B, L_gen), pad_id, dtype=torch.long, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(full, src=0)

        # Slice this rank's chunk back out
        per_rank_sizes = [len(r) for r in gathered]
        if self.accelerator.is_main_process:
            sizes_t = torch.tensor(per_rank_sizes, dtype=torch.long, device=device)
        else:
            sizes_t = torch.zeros(self.accelerator.num_processes, dtype=torch.long, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(sizes_t, src=0)
        sizes = sizes_t.tolist()
        offset = sum(sizes[: self.accelerator.process_index])
        my_n = sizes[self.accelerator.process_index]
        return full[offset : offset + my_n]

    # ------------------------------------------------------------------
    # Training step: student rollout -> build dual inputs -> super().training_step
    # ------------------------------------------------------------------
    def training_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Any],
        num_items_in_batch: Optional[int] = None,
    ) -> torch.Tensor:
        pad_id = self.processing_class.pad_token_id

        # Three-prompt setup:
        #   prompts          → T+ (prompt_c.jsonl, with thinking prefix)
        #   neg_prompts      → T- (prompt.jsonl, no constraint)
        #   student_prompts  → student rollout / forward (prompt_c_base.jsonl)
        # When no separate student file is configured, the collator copies
        # prompts into student_prompts so this stays backward-compatible.
        # on-policy rollout (always; lmbda=1.0 by design)
        rollout_source = getattr(self.opd_cfg, "rollout_source", "student")
        if rollout_source == "teacher":
            # Off-policy ablation: teacher generates y on the T+ prompt.
            # Reuses the vLLM path (same all_gather / broadcast plumbing);
            # the vLLM server MUST have been launched with the teacher
            # checkpoint as its base model. LoRA sync is skipped and no
            # lora_name is sent so vLLM serves the base weights directly.
            # Uses `prompts` (T+ input, with prefix) so the teacher sees
            # the same distribution its own forward will see later.
            if not self.opd_cfg.use_vllm:
                raise RuntimeError(
                    "rollout_source=teacher requires use_vllm=True "
                    "(HF-based teacher.generate is prohibitively slow "
                    "for a 7B model at max_new_tokens=2048)."
                )
            y_only = self._rollout_vllm(
                inputs["prompts"], inputs["prompt_attention_mask"],
                use_teacher=True,
            )
        elif self.opd_cfg.use_vllm:
            y_only = self._rollout_vllm(
                inputs["student_prompts"], inputs["student_prompt_attention_mask"]
            )
        else:
            y_only = self._rollout_hf(
                model, inputs["student_prompts"], inputs["student_prompt_attention_mask"]
            )

        inputs["input_ids_pos"], inputs["attn_pos"], inputs["labels_pos"] = build_full(
            inputs["prompts"], inputs["prompt_attention_mask"], y_only, pad_id
        )
        inputs["input_ids_neg"], inputs["attn_neg"], inputs["labels_neg"] = build_full(
            inputs["neg_prompts"], inputs["neg_prompt_attention_mask"], y_only, pad_id
        )
        inputs["input_ids_S"], inputs["attn_S"], inputs["labels_S"] = build_full(
            inputs["student_prompts"], inputs["student_prompt_attention_mask"],
            y_only, pad_id,
        )
        # Stash the raw rollout for compute_loss / v-dump: the generated
        # tokens, not the right-padded label tensor.
        inputs["y_only"] = y_only

        if self._dump_v_active_step():
            self._dump_step_rollout(
                step=int(self.state.global_step),
                y_only=y_only,
                task_ids=inputs["task_id"],
                task_types=inputs["task_type"],
                buckets=inputs["bucket"],
            )

        return super().training_step(model, inputs, num_items_in_batch)

    # ------------------------------------------------------------------
    # Determine whether this step should dump v-tokens (both the legacy
    # V*-only path and the extended full_dump_v path). Kept as a single
    # helper so `training_step` and `compute_loss` agree.
    # ------------------------------------------------------------------
    def _dump_v_active_step(self) -> bool:
        if not self.opd_cfg.dump_v_tokens:
            return False
        step_now = int(self.state.global_step)
        if step_now % max(1, self.opd_cfg.dump_v_every_n_steps) != 0:
            return False
        # Legacy behavior kept step 0 out; full_dump_v opts back in so the
        # "maximally-drifting" pre-training regime is observable.
        if step_now == 0 and not self.opd_cfg.full_dump_v:
            return False
        return True

    # ------------------------------------------------------------------
    # Wrap opd_loss so we always get a 4-tuple back locally (extras may be
    # None). Passes `return_dump_extras=True` only when full_dump_v AND
    # the current step is a dump step — avoids the tiny extra work on
    # regular steps.
    # ------------------------------------------------------------------
    def _call_opd_loss(self, **kwargs):
        want_extras = (
            self.opd_cfg.full_dump_v
            and self._dump_v_active_step()
        )
        if want_extras:
            loss, logs, V_mask, extras = opd_loss(
                cfg=self.opd_cfg, return_dump_extras=True, **kwargs
            )
            return loss, logs, V_mask, extras
        loss, logs, V_mask = opd_loss(cfg=self.opd_cfg, **kwargs)
        return loss, logs, V_mask, None

    # ------------------------------------------------------------------
    # Compute loss: dual teacher forward + OPD loss
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        # Student forward on its own prompt (prompt_c_base.jsonl: with
        # constraint, no thinking prefix). This is the input distribution
        # the student must learn to produce compliant `y` for.
        out_S = model(
            input_ids=inputs["input_ids_S"],
            attention_mask=inputs["attn_S"],
        )

        # Teacher forwards (no grad). T+ sees the prefixed prompt, T- the
        # bare prompt; both share the same y appended to their tail.
        self.teacher.eval()
        with torch.no_grad():
            out_Tp = self.teacher(
                input_ids=inputs["input_ids_pos"],
                attention_mask=inputs["attn_pos"],
            )
            out_Tn = self.teacher(
                input_ids=inputs["input_ids_neg"],
                attention_mask=inputs["attn_neg"],
            )

        # Optional KL-reference backbone forward (LoRA-only), used by NPO:
        # NPO needs π_ref, which the LoRA-disabled forward provides (base =
        # SFT ckpt when student_model is loaded from SFT weights). The
        # reference must use the same input as the student forward.
        base_logits = None
        need_base = (
            self.opd_cfg.lambda_npo > 0
            and self._has_adapter_flag
        )
        if need_base:
            with torch.no_grad():
                with maybe_disable_adapter(model):
                    out_base = model(
                        input_ids=inputs["input_ids_S"],
                        attention_mask=inputs["attn_S"],
                    )
                base_logits = out_base.logits

        # Per-stream prompt lengths — they typically differ (prompt+ has the
        # thinking prefix appended). Slice each stream's logits over the y
        # window only; the resulting tensors all share shape [B, |y|, V].
        P_pos = inputs["prompts"].shape[1]
        P_neg = inputs["neg_prompts"].shape[1]
        P_S   = inputs["student_prompts"].shape[1]
        S  = out_S.logits[:,  P_S   - 1 : -1, :]
        Tp = out_Tp.logits[:, P_pos - 1 : -1, :]
        Tn = out_Tn.logits[:, P_neg - 1 : -1, :]
        labels_y = inputs["labels_S"][:, P_S:]
        if base_logits is not None:
            base_logits = base_logits[:, P_S - 1 : -1, :]

        # Length sanity (dual prompts have different lengths but |y| is identical)
        if not (S.shape == Tp.shape == Tn.shape):
            raise RuntimeError(
                f"shape mismatch after slicing: S={tuple(S.shape)} "
                f"Tp={tuple(Tp.shape)} Tn={tuple(Tn.shape)}"
            )

        weights = self.weight_sched.weights_at(int(self.state.global_step))

        loss, logs, V_mask, dump_extras = self._call_opd_loss(
            student_logits=S,
            teacher_pos_logits=Tp,
            teacher_neg_logits=Tn,
            labels=labels_y,
            buckets=inputs["bucket"],
            task_types=inputs["task_type"],
            weights=weights,
        )

        # ------------------------------------------------------------------
        # NPO / SimNPO baselines. Both gather log-probs by label id, so they
        # need FULL-vocab logits — `S` and `base_logits` at this scope are
        # still the un-shrunk sliced tensors (opd_loss's top-K shrink only
        # affects its own local views).
        # ------------------------------------------------------------------
        if weights["lambda_npo"] > 0:
            if base_logits is None:
                raise RuntimeError(
                    "lambda_npo>0 requires base_logits (LoRA-disabled forward). "
                    "Ensure adapter_mode='lora' and OPDConfig.reconcile() ran."
                )
            L_npo, npo_logs = compute_npo(
                student_logits_full=S,
                base_logits_full=base_logits,
                labels_y=labels_y,
                beta=self.opd_cfg.npo_beta,
                buckets=inputs["bucket"],
            )
            loss = loss + weights["lambda_npo"] * L_npo
            logs["loss/npo"] = L_npo.item()
            logs["weights/lambda_npo_eff"] = weights["lambda_npo"]
            logs.update(npo_logs)

        if weights["lambda_simnpo"] > 0:
            L_simnpo, simnpo_logs = compute_simnpo(
                student_logits_full=S,
                labels_y=labels_y,
                beta=self.opd_cfg.simnpo_beta,
                gamma=self.opd_cfg.simnpo_gamma,
                buckets=inputs["bucket"],
            )
            loss = loss + weights["lambda_simnpo"] * L_simnpo
            logs["loss/simnpo"] = L_simnpo.item()
            logs["weights/lambda_simnpo_eff"] = weights["lambda_simnpo"]
            logs.update(simnpo_logs)

        # Periodic V-token dump (optional). Two tiers:
        #   * legacy (dump_v_tokens): V*-only fields (argmax + top-1 probs).
        #   * full_dump_v: also dumps full-response arrays (d_all, in_topk,
        #     in_dilated, y_ids), per-sample first_div_idx, and top-K teacher
        #     / student distributions at V* positions. See OPDConfig.
        if self._dump_v_active_step() and self.is_world_process_zero():
            with torch.no_grad():
                tp_log = torch.log_softmax(Tp, dim=-1)
                tn_log = torch.log_softmax(Tn, dim=-1)
                tp_top = tp_log.max(dim=-1)
                tn_top = tn_log.max(dim=-1)
                # argmax token id and corresponding prob, both [B, T]
                tp_argmax_ids = tp_top.indices
                tn_argmax_ids = tn_top.indices
                tp_top1_p = tp_top.values.exp()
                tn_top1_p = tn_top.values.exp()
                # T+'s prob on T-'s argmax token, and vice versa, both [B, T]
                tp_at_tn_top = tp_log.gather(-1, tn_argmax_ids.unsqueeze(-1)).squeeze(-1).exp()
                tn_at_tp_top = tn_log.gather(-1, tp_argmax_ids.unsqueeze(-1)).squeeze(-1).exp()

                # ── full_dump_v: extra full-length / top-K quantities ────
                tp_topk_ids = tp_topk_probs = None
                tn_topk_ids = tn_topk_probs = None
                ps_topk_ids = ps_topk_probs = None
                first_div_idx = None
                if self.opd_cfg.full_dump_v:
                    K_dump = int(self.opd_cfg.full_dump_v_topk)
                    if K_dump < 1:
                        K_dump = 1
                    K_dump = min(K_dump, Tp.shape[-1])
                    s_log = torch.log_softmax(S, dim=-1)
                    tp_tk = tp_log.topk(K_dump, dim=-1)
                    tn_tk = tn_log.topk(K_dump, dim=-1)
                    ps_tk = s_log.topk(K_dump, dim=-1)
                    tp_topk_ids   = tp_tk.indices
                    tp_topk_probs = tp_tk.values.exp()
                    tn_topk_ids   = tn_tk.indices
                    tn_topk_probs = tn_tk.values.exp()
                    ps_topk_ids   = ps_tk.indices
                    ps_topk_probs = ps_tk.values.exp()

                    # First position where student's actual token diverges
                    # from T+'s argmax. Frontier for "prefix pollution" —
                    # positions after first_div_idx have polluted prefix.
                    valid = labels_y.ne(-100)
                    diverge = (tp_argmax_ids != labels_y) & valid
                    any_div = diverge.any(dim=-1)
                    valid_len = valid.sum(dim=-1)
                    # argmax returns 0 when all False; substitute valid_len
                    # in that case (interpreted as "no divergence").
                    fdi = diverge.long().argmax(dim=-1)
                    first_div_idx = torch.where(any_div, fdi, valid_len)

            self._dump_v_tokens(
                step=int(self.state.global_step),
                y=inputs["labels_S"][:, P_S:],
                V=V_mask,
                buckets=inputs["bucket"],
                task_types=inputs["task_type"],
                task_ids=inputs["task_id"],
                tp_argmax_ids=tp_argmax_ids,
                tn_argmax_ids=tn_argmax_ids,
                tp_top1_p=tp_top1_p,
                tn_top1_p=tn_top1_p,
                tp_at_tn_top=tp_at_tn_top,
                tn_at_tp_top=tn_at_tp_top,
                # full_dump_v extras (None when the switch is off) ──────
                d_all=(dump_extras or {}).get("d_all"),
                V_pre_dilate=(dump_extras or {}).get("V_pre_dilate"),
                tp_topk_ids=tp_topk_ids,
                tp_topk_probs=tp_topk_probs,
                tn_topk_ids=tn_topk_ids,
                tn_topk_probs=tn_topk_probs,
                ps_topk_ids=ps_topk_ids,
                ps_topk_probs=ps_topk_probs,
                first_div_idx=first_div_idx,
            )

        # log scalar dict
        try:
            self.log(logs)
        except Exception:
            pass

        return (loss, out_S) if return_outputs else loss


    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # We do not support meaningful eval in OPDTrainer; return zeros so trl
        # does not crash if the user accidentally enables eval_strategy.
        loss = torch.zeros((), device=model.device, dtype=torch.float32)
        return loss, None, None

    # ------------------------------------------------------------------
    # V-token dump (skeleton)
    # ------------------------------------------------------------------
    def _dump_v_tokens(
        self,
        *,
        step,
        y,
        V,
        buckets,
        task_types,
        task_ids,
        tp_argmax_ids=None,
        tn_argmax_ids=None,
        tp_top1_p=None,
        tn_top1_p=None,
        tp_at_tn_top=None,
        tn_at_tp_top=None,
        # ── full_dump_v extras (all optional; None when the switch is off) ─
        # full-response arrays, shape [B, T]:
        d_all=None,
        V_pre_dilate=None,
        # top-K teacher / student, shape [B, T, K]:
        tp_topk_ids=None,
        tp_topk_probs=None,
        tn_topk_ids=None,
        tn_topk_probs=None,
        ps_topk_ids=None,
        ps_topk_probs=None,
        # per-sample scalar, shape [B]:
        first_div_idx=None,
    ):
        if V is None:
            return  # disabled; left as future hook
        out_dir = os.path.join(self.args.output_dir, "v_dumps")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"step{step}.jsonl")
        try:
            import jsonlines  # type: ignore
        except ImportError:
            return
        tok = self.processing_class

        def _decode_one(tid: int) -> str:
            return tok.decode([tid])

        # Whether the extended full_dump_v fields are populated. Kept as a
        # single flag so per-sample serialization stays branch-light.
        full_dump = d_all is not None

        with jsonlines.open(path, mode="a") as w:
            for i in range(y.shape[0]):
                v_idx = V[i].nonzero(as_tuple=False).flatten().tolist()
                v_ids = y[i, v_idx].tolist() if v_idx else []
                v_tokens = tok.convert_ids_to_tokens(v_ids)
                v_text = [_decode_one(tid) for tid in v_ids]
                # full y for context (skip pad/-100)
                y_ids = [t for t in y[i].tolist() if t >= 0]
                y_text = tok.decode(y_ids, skip_special_tokens=False)

                rec = {
                    "step":       step,
                    "task_id":    task_ids[i],
                    "task_type":  task_types[i],
                    "bucket":     buckets[i],
                    "v_indices":  v_idx,
                    "v_tokens":   v_tokens,
                    "v_text":     v_text,
                    "y_text":     y_text,
                }
                if tp_argmax_ids is not None and v_idx:
                    tp_ids = tp_argmax_ids[i, v_idx].tolist()
                    tn_ids = tn_argmax_ids[i, v_idx].tolist()
                    rec["tp_argmax_text"] = [_decode_one(t) for t in tp_ids]
                    rec["tn_argmax_text"] = [_decode_one(t) for t in tn_ids]
                    rec["tp_top1_p"]    = [round(p, 4) for p in tp_top1_p[i, v_idx].tolist()]
                    rec["tn_top1_p"]    = [round(p, 4) for p in tn_top1_p[i, v_idx].tolist()]
                    rec["tp_at_tn_top"] = [round(p, 4) for p in tp_at_tn_top[i, v_idx].tolist()]
                    rec["tn_at_tp_top"] = [round(p, 4) for p in tn_at_tp_top[i, v_idx].tolist()]

                # ── full_dump_v: extra full-response + V*-position fields ─
                if full_dump:
                    # Valid response length for this row (drop right-pad -100
                    # so all "full-length" arrays are trimmed to the same L).
                    valid_row = (y[i] >= 0)
                    L = int(valid_row.sum().item())
                    # Full-length per-position arrays.
                    rec["y_ids"]        = y_ids                     # length L
                    rec["y_tokens_full"] = tok.convert_ids_to_tokens(y_ids)
                    rec["d_all"] = [
                        round(float(x), 6)
                        for x in d_all[i, :L].tolist()
                    ]
                    if V_pre_dilate is not None:
                        v_pre = V_pre_dilate[i, :L]
                        v_all = V[i, :L]
                        rec["in_topk"]    = v_pre.bool().tolist()
                        rec["in_dilated"] = (v_all & ~v_pre).bool().tolist()
                    else:
                        rec["in_topk"]    = None
                        rec["in_dilated"] = None
                    # Per-sample scalar.
                    if first_div_idx is not None:
                        rec["first_div_idx"] = int(first_div_idx[i].item())
                    # V*-position top-K teacher / student distributions.
                    if v_idx and tp_topk_ids is not None:
                        def _slice_topk(ids_all, probs_all):
                            ids_at_v   = ids_all[i, v_idx].tolist()      # [|V*|, K]
                            probs_at_v = probs_all[i, v_idx].tolist()    # [|V*|, K]
                            text_at_v = [
                                [_decode_one(t) for t in row] for row in ids_at_v
                            ]
                            probs_at_v = [
                                [round(p, 4) for p in row] for row in probs_at_v
                            ]
                            return ids_at_v, text_at_v, probs_at_v
                        rec["tp_topk_ids"], rec["tp_topk_text"], rec["tp_topk_probs"] = \
                            _slice_topk(tp_topk_ids, tp_topk_probs)
                        rec["tn_topk_ids"], rec["tn_topk_text"], rec["tn_topk_probs"] = \
                            _slice_topk(tn_topk_ids, tn_topk_probs)
                        rec["ps_topk_ids"], rec["ps_topk_text"], rec["ps_topk_probs"] = \
                            _slice_topk(ps_topk_ids, ps_topk_probs)

                w.write(rec)

    # ------------------------------------------------------------------
    # Per-step rollout dump: append every micro-batch's vLLM/HF generations
    # for this global_step under {output_dir}/step_rollout/step{N}.jsonl.
    # Records the y_text the trainer just consumed, so it can be cross-
    # referenced against v_dumps and the ckpt-side rollout_prefix output.
    # ------------------------------------------------------------------
    def _dump_step_rollout(
        self,
        *,
        step: int,
        y_only: torch.Tensor,
        task_ids: List[Any],
        task_types: List[Any],
        buckets: List[Any],
    ) -> None:
        pad_id = self.processing_class.pad_token_id
        local: List[Dict[str, Any]] = []
        for i in range(y_only.shape[0]):
            ids = [t for t in y_only[i].tolist() if t != pad_id and t >= 0]
            local.append({
                "task_id":   task_ids[i],
                "task_type": task_types[i],
                "bucket":    buckets[i],
                "ids":       ids,
            })

        if dist.is_available() and dist.is_initialized():
            gathered: List[List[Dict[str, Any]]] = [None] * self.accelerator.num_processes
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]

        if not self.is_world_process_zero():
            return
        try:
            import jsonlines  # type: ignore
        except ImportError:
            return

        out_dir = os.path.join(self.args.output_dir, "step_rollout")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"step{step}.jsonl")
        tok = self.processing_class
        with jsonlines.open(path, mode="a") as w:
            for rank_recs in gathered:
                for rec in rank_recs:
                    w.write({
                        "step":      step,
                        "task_id":   rec["task_id"],
                        "task_type": rec["task_type"],
                        "bucket":    rec["bucket"],
                        "gen_text":  tok.decode(rec["ids"], skip_special_tokens=False),
                    })
