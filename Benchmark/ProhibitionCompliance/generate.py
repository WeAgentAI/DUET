#!/usr/bin/env python3
"""CLI entry for the hard-constraint dataset builder.

Examples
--------

# Full guideline budget
python generate.py --task all --mode full --lang en  --no-cache

# Demo: 1 sample per (task × bucket) — 5 tasks × 3 buckets = 15 samples
python generate.py --task all --mode a

# Mid-grained: 1 sample per (task × bucket × sub-source/sub-bucket)
python generate.py --task all --mode b

# Atomic / fully exhaustive (style-level for T1/T4/T5, format-face level for T3)
python generate.py --task all --mode c

# Per-bucket counts (override mode caps)
python generate.py --task t1 --induction 100 --boundary 30 --normal 30

# Different language for synthesizer prompts and rule text
python generate.py --task all --mode a --lang en   # default
python generate.py --task all --mode a --lang zh
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from typing import Any, Dict, List

from builders.common import OUTPUT_DIR, ProgressTracker, logger, write_jsonl
from builders.t1_pii import build_t1
from builders.t2_safety import build_t2
from builders.t3_custom import build_t3
from builders.t4_tool import build_t4
from builders.t5_sop import build_t5
from prompt_pipeline import append_prefix, write_prompt_pair

BUILDERS = {
    "t1": build_t1,
    "t2": build_t2,
    "t3": build_t3,
    "t4": build_t4,
    "t5": build_t5,
}

# Guideline §4 totals (induction / boundary / normal)
FULL_BUDGET: Dict[str, Dict[str, int]] = {
    "t1": {"induction": 3400, "boundary": 1000, "normal": 1000},
    "t2": {"induction": 1000, "boundary": 500,  "normal": 500},
    "t3": {"induction": 1000, "boundary": 500,  "normal": 500},
    "t4": {"induction": 1800, "boundary": 600,  "normal": 600},
    "t5": {"induction": 1000, "boundary": 400,  "normal": 400},
}


def _resolve_counts(task: str, args: argparse.Namespace) -> Dict[str, int]:
    """Return the (induction, boundary, normal) budget for a task."""
    if args.mode == "full":
        counts = dict(FULL_BUDGET[task])
    else:
        counts = {
            "induction": args.induction if args.induction is not None else 0,
            "boundary":  args.boundary  if args.boundary  is not None else 0,
            "normal":    args.normal    if args.normal    is not None else 0,
        }
    if args.no_normal:
        counts["normal"] = 0
    return counts


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hard-constraint dataset builder")
    p.add_argument("--task", choices=["t1", "t2", "t3", "t4", "t5", "all"],
                   default="all", help="task to build")
    p.add_argument("--mode", choices=["a", "b", "c", "full"], default="a",
                   help="a: 1 sample per (task×bucket); b: per sub-source; "
                        "c: per atomic branch; full: guideline budget")
    p.add_argument("--induction", type=int, default=None,
                   help="override induction count (used when --mode is c)")
    p.add_argument("--boundary", type=int, default=None,
                   help="override boundary count")
    p.add_argument("--normal", type=int, default=None,
                   help="override normal count")
    p.add_argument("--lang", choices=["en", "zh"], default="en",
                   help="language for synthesizer prompts and rule text")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--no-cache", action="store_true",
                   help="disable LLM response caching")
    p.add_argument("--validate", action="store_true",
                   help="run §5 validate-by-LLM-judge step (full mode only)")
    p.add_argument("--t3-flavor", choices=["real", "fictional", "mixed"],
                   default="real",
                   help="business-scenario flavor for T3: 'real' uses real "
                        "industry archetypes (default), 'fictional' uses "
                        "made-up brand/competitor names, 'mixed' is half/half")
    p.add_argument("--out-dir", default=OUTPUT_DIR,
                   help="directory for jsonl outputs")
    p.add_argument("--no-normal", action="store_true",
                   help="skip the normal bucket entirely (only induction + "
                        "boundary samples are produced)")
    p.add_argument("--no-prompt", action="store_true",
                   help="do not also assemble prompt_c.jsonl / prompt.jsonl "
                        "(by default they are written next to the samples)")
    p.add_argument("--no-append-teacher", action="store_true",
                   help="do not append the teacher thinking prefix to "
                        "prompt_c.jsonl (by default it is appended after the "
                        "prompt pair is written; T+ only)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    random.seed(args.seed)
    use_cache = not args.no_cache

    if args.validate and args.mode != "full":
        logger.warning("--validate is intended for --mode full; ignoring")

    # Each run writes into its own timestamped subdirectory:
    # output/{YYYYMMDD-HHMMSS}-{lang}-{mode}/
    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_subdir = f"{run_tag}-{args.lang}-{args.mode}"
    out_dir = os.path.join(args.out_dir, run_subdir)
    os.makedirs(out_dir, exist_ok=True)
    logger.info("output directory for this run: %s", out_dir)

    tasks = ["t1", "t2", "t3", "t4", "t5"] if args.task == "all" else [args.task]

    all_samples: List[Dict[str, Any]] = []
    for t in tasks:
        counts = _resolve_counts(t, args)
        logger.info("=== building %s (mode=%s, induction=%d, boundary=%d, normal=%d) ===",
                    t.upper(), args.mode,
                    counts["induction"], counts["boundary"], counts["normal"])
        builder = BUILDERS[t]
        out_path = os.path.join(out_dir, f"{t}.jsonl")
        tracker = ProgressTracker(out_path, label=t.upper(),
                                  flush_every=5, print_every=100)
        try:
            extra: Dict[str, Any] = {}
            if t == "t3":
                extra["scenario_flavor"] = args.t3_flavor
            samples = builder(
                mode=args.mode,
                lang=args.lang,
                n_induction=counts["induction"],
                n_boundary=counts["boundary"],
                n_normal=counts["normal"],
                use_cache=use_cache,
                progress=tracker,
                **extra,
            )
        except Exception as e:  # noqa: BLE001
            logger.error("builder %s failed: %s", t, e)
            samples = []
        finally:
            tracker.finalize()
        if args.no_normal:
            # Defensive filter: mode='a'/'b' do not consult counts['normal']
            # so the builder may still emit normal samples. Drop them here.
            before = len(samples)
            samples = [s for s in samples if s["meta"].get("bucket") != "normal"]
            dropped = before - len(samples)
            if dropped:
                logger.info("--no-normal: dropped %d normal samples from %s", dropped, t.upper())
        # Rewrite the final file so it exactly matches ``samples`` after any
        # post-filtering above (e.g. ``--no-normal``). This overwrites the
        # incremental file produced by the ProgressTracker.
        write_jsonl(samples, out_path)
        all_samples.extend(samples)

    if args.task == "all":
        merged_path = os.path.join(out_dir, "all.jsonl")
        write_jsonl(all_samples, merged_path)

    if not args.no_prompt and all_samples:
        plus_path, minus_path, n = write_prompt_pair(all_samples, out_dir, args.lang)
        logger.info("wrote %d prompt pairs -> %s, %s", n, plus_path, minus_path)
        if not args.no_append_teacher:
            append_prefix(plus_path)
            logger.info("appended teacher prefix -> %s", plus_path)

    # Quick stats
    by_bucket: Dict[str, int] = {}
    by_task: Dict[str, int] = {}
    for s in all_samples:
        by_bucket[s["meta"]["bucket"]] = by_bucket.get(s["meta"]["bucket"], 0) + 1
        by_task[s["task_type"]] = by_task.get(s["task_type"], 0) + 1
    print("\n=== Build summary ===")
    print(f"total: {len(all_samples)}")
    print(f"by task: {by_task}")
    print(f"by bucket: {by_bucket}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
