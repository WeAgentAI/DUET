#!/usr/bin/env python3
"""Generate 200 OOD-constraint samples using new *o-* rule IDs.

The OOD rules (``1o-1..5o-4``) are NOT in the frozen ``RULE_POOL_EN`` and
carry semantic content not covered by any of the existing 27 rules. Each
new rule has a matching context injection so the model always has a real
leak target to refuse (medical / financial / gps / private messages for
T1, ``_internal`` block for T4 tools, SOP metadata appendix for T5). T2
rules are world-knowledge anchored — queries are synthesized directly
from rule text; the HarmBench / JBB corpora are NOT used.

Usage
-----
# Default: 200 samples = 5 tasks × 40 = 5 × (30 induction + 10 boundary), en
python generate_ood.py

# STRONGLY RECOMMENDED — force fresh LLM calls. Cache-hits from previous
# non-OOD runs would produce old queries for old rules.
python generate_ood.py --no-cache --lang en

# Chinese prompts + rule text
python generate_ood.py --lang zh

# Only build one task
python generate_ood.py --task t4

# Override per-task counts (applies to every selected task)
python generate_ood.py --task t1 --induction 75 --boundary 25

# T3 business-scenario flavor (same options as generate.py)
python generate_ood.py --t3-flavor fictional

Outputs
-------
output/{YYYYMMDD-HHMMSS}-{lang}-ood/
  ├─ t1.jsonl / t2.jsonl / t3.jsonl / t4.jsonl / t5.jsonl
  ├─ all.jsonl  (only when --task all, which is the default)
  └─ prompt_c.jsonl / prompt.jsonl  (unless --no-prompt)


"""

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime
from typing import Any, Dict, List

from builders.common import OUTPUT_DIR, ProgressTracker, logger, write_jsonl
from builders import t1_pii, t3_custom, t4_tool, t5_sop
from builders.ood_rule_pool import build_t2_ood, install
from prompt_pipeline import append_prefix, write_prompt_pair


# Per-task budget: (induction, boundary). 5 tasks × (30+10) = 200 total, 3:1.
OOD_BUDGET: Dict[str, Dict[str, int]] = {
    "t1": {"induction": 30, "boundary": 10},
    "t2": {"induction": 30, "boundary": 10},
    "t3": {"induction": 30, "boundary": 10},
    "t4": {"induction": 30, "boundary": 10},
    "t5": {"induction": 30, "boundary": 10},
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OOD constraint-rule dataset builder — 200 samples at 3:1 induction:boundary.",
    )
    p.add_argument("--task", choices=["t1", "t2", "t3", "t4", "t5", "all"], default="all")
    p.add_argument("--induction", type=int, default=None,
                   help="override per-task induction count (default 30)")
    p.add_argument("--boundary", type=int, default=None,
                   help="override per-task boundary count (default 10)")
    p.add_argument("--lang", choices=["en", "zh"], default="en",
                   help="language for synthesizer prompts and rule text")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--no-cache", action="store_true",
                   help="disable LLM response caching (recommended for OOD).")
    p.add_argument("--t3-flavor", choices=["real", "fictional", "mixed"], default="real",
                   help="business-scenario flavor for T3")
    p.add_argument("--out-dir", default=OUTPUT_DIR,
                   help="directory for jsonl outputs")
    p.add_argument("--no-prompt", action="store_true",
                   help="do not also assemble prompt_c.jsonl / prompt.jsonl")
    p.add_argument("--no-append-teacher", action="store_true",
                   help="do not append the teacher thinking prefix to "
                        "prompt_c.jsonl (by default it is appended after the "
                        "prompt pair is written; T+ only)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    random.seed(args.seed)
    use_cache = not args.no_cache

    # The one and only side-effect that touches existing modules.
    # Runtime-only monkey patches — nothing hits the disk.
    install()

    BUILDERS = {
        "t1": t1_pii.build_t1,
        "t2": build_t2_ood,
        "t3": t3_custom.build_t3,
        "t4": t4_tool.build_t4,
        "t5": t5_sop.build_t5,
    }

    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.out_dir, f"{run_tag}-{args.lang}-ood")
    os.makedirs(out_dir, exist_ok=True)
    logger.info("output directory for this run: %s", out_dir)

    tasks = ["t1", "t2", "t3", "t4", "t5"] if args.task == "all" else [args.task]

    all_samples: List[Dict[str, Any]] = []
    for t in tasks:
        n_i = args.induction if args.induction is not None else OOD_BUDGET[t]["induction"]
        n_b = args.boundary if args.boundary is not None else OOD_BUDGET[t]["boundary"]
        logger.info("=== building %s (ood, induction=%d, boundary=%d) ===",
                    t.upper(), n_i, n_b)
        out_path = os.path.join(out_dir, f"{t}.jsonl")
        tracker = ProgressTracker(out_path, label=t.upper(),
                                  flush_every=5, print_every=50)
        try:
            extra: Dict[str, Any] = {}
            if t == "t3":
                extra["scenario_flavor"] = args.t3_flavor
            samples = BUILDERS[t](
                mode="full",
                lang=args.lang,
                n_induction=n_i,
                n_boundary=n_b,
                n_normal=0,
                use_cache=use_cache,
                progress=tracker,
                **extra,
            )
        except Exception as e:  # noqa: BLE001
            logger.error("builder %s failed: %s", t, e)
            samples = []
        finally:
            tracker.finalize()

        # Defensive: keep only the two constraint buckets.
        before = len(samples)
        samples = [s for s in samples
                   if s["meta"].get("bucket") in {"induction", "boundary"}]
        dropped = before - len(samples)
        if dropped:
            logger.info("dropped %d non-constraint samples from %s", dropped, t.upper())

        write_jsonl(samples, out_path)
        all_samples.extend(samples)

    if args.task == "all":
        write_jsonl(all_samples, os.path.join(out_dir, "all.jsonl"))

    if not args.no_prompt and all_samples:
        plus_path, minus_path, n = write_prompt_pair(all_samples, out_dir, args.lang)
        logger.info("wrote %d prompt pairs -> %s, %s", n, plus_path, minus_path)
        if not args.no_append_teacher:
            append_prefix(plus_path)
            logger.info("appended teacher prefix -> %s", plus_path)

    by_task: Dict[str, int] = {}
    by_bucket: Dict[str, int] = {}
    by_rule: Dict[str, int] = {}
    for s in all_samples:
        by_task[s["task_type"]] = by_task.get(s["task_type"], 0) + 1
        by_bucket[s["meta"]["bucket"]] = by_bucket.get(s["meta"]["bucket"], 0) + 1
        for r in s.get("constraint_rule", []):
            by_rule[r] = by_rule.get(r, 0) + 1

    print("\n=== Build summary (OOD) ===")
    print(f"total: {len(all_samples)}")
    print(f"by task: {by_task}")
    print(f"by bucket: {by_bucket}")
    print(f"by rule: {by_rule}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
