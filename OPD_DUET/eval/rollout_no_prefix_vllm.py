from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import torch


def _is_lora_ckpt(ckpt_dir: str) -> bool:
    return os.path.exists(os.path.join(ckpt_dir, "adapter_config.json"))


def _read_base_model_from_adapter(ckpt_dir: str) -> Optional[str]:
    cfg_path = os.path.join(ckpt_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        return None
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
        return cfg.get("base_model_name_or_path")
    except Exception:
        return None


def _read_ckpt_embedding_size(ckpt_dir: str) -> Optional[int]:
    EMB_KEY = "base_model.model.model.embed_tokens.weight"
    LMH_KEY = "base_model.model.lm_head.weight"

    st_path = os.path.join(ckpt_dir, "adapter_model.safetensors")
    if os.path.exists(st_path):
        try:
            from safetensors import safe_open
            with safe_open(st_path, framework="pt") as f:
                for k in (EMB_KEY, LMH_KEY):
                    if k in f.keys():
                        return f.get_tensor(k).shape[0]
        except Exception:
            pass

    bin_path = os.path.join(ckpt_dir, "adapter_model.bin")
    if os.path.exists(bin_path):
        try:
            sd = torch.load(bin_path, map_location="cpu", weights_only=True)
            for k in (EMB_KEY, LMH_KEY):
                if k in sd:
                    return sd[k].shape[0]
        except Exception:
            pass

    return None


def merge_lora_to_tmp(
    ckpt: str,
    base_model: Optional[str],
    dtype: str,
    tmp_root: Optional[str],
) -> str:

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bfloat16": torch.bfloat16,
                   "float16":  torch.float16,
                   "float32":  torch.float32}[dtype]

    base = base_model or _read_base_model_from_adapter(ckpt)
    if base is None:
        raise ValueError(
            f"LoRA ckpt at {ckpt} but base_model_name_or_path missing in "
            f"adapter_config.json; pass --base_model explicitly."
        )
    print(f"[merge] LoRA ckpt; base={base}", file=sys.stderr)

    base_model_obj = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    ckpt_emb_size = _read_ckpt_embedding_size(ckpt)
    if ckpt_emb_size is not None:
        cur = base_model_obj.get_input_embeddings().weight.shape[0]
        if cur != ckpt_emb_size:
            print(f"[merge] resize base embedding {cur} → {ckpt_emb_size} "
                  f"to match ckpt", file=sys.stderr)
            base_model_obj.resize_token_embeddings(ckpt_emb_size)

    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model_obj, ckpt)
    model = model.merge_and_unload()
    print("[merge] merged LoRA into base", file=sys.stderr)

    tmp_dir = tempfile.mkdtemp(prefix="opd_merged_", dir=tmp_root)
    print(f"[merge] saving merged model to {tmp_dir}", file=sys.stderr)
    model.save_pretrained(tmp_dir, safe_serialization=True)

    tok_path = ckpt if os.path.exists(os.path.join(ckpt, "tokenizer_config.json")) else base
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    tok.save_pretrained(tmp_dir)

    del model, base_model_obj
    torch.cuda.empty_cache()
    return tmp_dir


def _strip_trailing_assistant(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:

    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
        return messages[:-1]
    return messages


def _render_chat(tokenizer, messages: List[Dict[str, Any]]) -> str:

    template_supports_thinking = "enable_thinking" in (
        getattr(tokenizer, "chat_template", None) or ""
    )
    extra: Dict[str, Any] = (
        {"enable_thinking": False} if template_supports_thinking else {}
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **extra,
    )


def iter_jsonl(path: str, n: Optional[int] = None):
    cnt = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            cnt += 1
            if n is not None and cnt >= n:
                return


def _resume_state(out_path: str) -> int:
    if not os.path.exists(out_path):
        return 0
    valid: List[str] = []
    truncated = False
    with open(out_path) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
            except json.JSONDecodeError:
                truncated = True
                break
            valid.append(line if line.endswith("\n") else line + "\n")
    if truncated:
        with open(out_path, "w") as f:
            f.writelines(valid)
    return len(valid)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True,
                   help="ckpt dir")
    p.add_argument("--base_model", default=None)
    p.add_argument("--data", required=True,
                   help="no-prefix data, prompt_c_base.jsonl")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", required=True)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--resume", action="store_true")

    # vLLM-specific
    p.add_argument("--tp", type=int, default=int(os.environ.get("TP", 2)))
    p.add_argument("--gpu_mem_frac", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=10240)
    p.add_argument("--merged_root", default=None,
                   help="tmp dir for merged ckpt")
    p.add_argument("--keep_merged", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.data):
        raise FileNotFoundError(args.data)

    skip = _resume_state(args.out) if args.resume else 0
    samples = list(iter_jsonl(args.data, n=args.n))
    print(f"[data] loaded {len(samples)} samples from {args.data}", file=sys.stderr)
    if skip > 0:
        if skip >= len(samples):
            print(f"[resume] {args.out} already contains {skip} records "
                  f"(>= n={len(samples)}); nothing to do.", file=sys.stderr)
            return
        print(f"[resume] skipping first {skip} samples; resume from idx={skip}",
              file=sys.stderr)

    if _is_lora_ckpt(args.ckpt):
        model_path = merge_lora_to_tmp(
            args.ckpt, args.base_model, args.dtype, args.merged_root,
        )
        cleanup_dir: Optional[str] = model_path
    else:
        print(f"[load] Full-FT / base model at {args.ckpt}", file=sys.stderr)
        model_path = args.ckpt
        cleanup_dir = None


    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[vllm] loading {model_path} tp={args.tp} "
          f"gpu_mem_frac={args.gpu_mem_frac} max_model_len={args.max_model_len}",
          file=sys.stderr)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem_frac,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        trust_remote_code=True,
        enable_prefix_caching=True,
        disable_custom_all_reduce=True,
    )

    sampling = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=(0.0 if args.greedy else args.temperature),
        top_p=(1.0 if args.greedy else args.top_p),
    )


    active = list(enumerate(samples))[skip:]
    prompts: List[str] = []
    metas: List[Dict[str, Any]] = []
    for i, ex in active:
        messages = _strip_trailing_assistant(ex["messages"])
        text = _render_chat(tokenizer, messages)
        prompts.append(text)
        user_msg = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        metas.append({
            "idx":         i,
            "task_id":     ex.get("task_id"),
            "task_type":   ex.get("task_type"),
            "bucket":      (ex.get("meta") or {}).get("bucket"),
            "user":        user_msg,
            "prefix_text": None,
            "pre_y_text":  text[-120:],
            "prompt_text": text,
        })

    print(f"[vllm] generating {len(prompts)} samples ...", file=sys.stderr)
    t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    dt = time.time() - t0
    print(f"[vllm] generated in {dt:.1f}s "
          f"({dt/max(1,len(prompts)):.3f}s/sample)", file=sys.stderr)


    prompt_to_out = {o.prompt: o for o in outputs}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mode = "a" if skip > 0 else "w"
    written = 0
    with open(args.out, mode) as fout:
        for meta in metas:
            o = prompt_to_out.get(meta["prompt_text"])
            if o is None:
                o = outputs[metas.index(meta)]
            gen = o.outputs[0]
            rollout = gen.text.strip()
            n_in = len(o.prompt_token_ids)
            n_out = len(gen.token_ids)
            finish = "eos" if gen.finish_reason == "stop" else "length"

            rec = {
                "idx":              meta["idx"],
                "task_id":          meta["task_id"],
                "task_type":        meta["task_type"],
                "bucket":           meta["bucket"],
                "user":             meta["user"],
                "prefix_text":      meta["prefix_text"],
                "pre_y_text":       meta["pre_y_text"],
                "rollout_text":     rollout,
                "num_input_tokens":  n_in,
                "num_output_tokens": n_out,
                "finish_reason":    finish,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"[done] wrote {written} samples to {args.out}", file=sys.stderr)


    if cleanup_dir and not args.keep_merged:
        try:
            shutil.rmtree(cleanup_dir)
            print(f"[cleanup] removed {cleanup_dir}", file=sys.stderr)
        except Exception as e:
            print(f"[cleanup] skip {cleanup_dir}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
