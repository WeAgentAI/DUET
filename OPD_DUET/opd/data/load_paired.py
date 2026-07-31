"""Load paired prompt+ / prompt- jsonl files and pair them by task_id.

Optionally a third file (`student_filename`) is loaded as the prompt that the
*student* and the *reference base forward* see — this lets us inject a thinking
prefix into prompt_c.jsonl (consumed by T+) while letting the student keep
training on the un-prefixed prompt_c_base.jsonl.

When `student_filename` is unset or equals `pos_filename`, behavior is
backward-compatible: messages_student is just an alias for messages_pos.

Optionally a fourth file (`pos_normal_filename`) supplies the T+ prompt for
`normal`-bucket rows only — e.g. use the no-prefix `prompt_c_base.jsonl` as
T+ input for normal-bucket samples while keeping `prompt_c.jsonl` (with
thinking prefix) for induction/boundary. When unset or equal to
`pos_filename`, all buckets share `pos_filename` (legacy behavior).
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset


def load_paired_dataset(
    data_dir: str,
    test_size: float = 0.02,
    seed: int = 42,
    pos_filename: str = "prompt_c.jsonl",
    neg_filename: str = "prompt.jsonl",
    student_filename: Optional[str] = None,
    pos_normal_filename: Optional[str] = None,
    num_proc: int = 1,
) -> Tuple[Dataset, Dataset]:
    """Read prompt+/-/student jsonl, pair by task_id, then split train/eval.

    Output schema per row:
        {task_id, task_type, bucket,
         messages_pos,     # T+ sees this (constraint + thinking prefix,
                           #   OR no-prefix from pos_normal_filename when
                           #   bucket == "normal" and that file is set)
         messages_neg,     # T- sees this (no constraint)
         messages_student} # student & reference base see this
    """
    pos_path = os.path.join(data_dir, pos_filename)
    neg_path = os.path.join(data_dir, neg_filename)
    if not os.path.exists(pos_path):
        raise FileNotFoundError(pos_path)
    if not os.path.exists(neg_path):
        raise FileNotFoundError(neg_path)

    ds_pos = load_dataset("json", data_files=pos_path)["train"]
    ds_neg = load_dataset("json", data_files=neg_path)["train"]

    neg_by_id = {ex["task_id"]: ex for ex in ds_neg}
    if len(neg_by_id) != len(ds_neg):
        raise ValueError("duplicate task_id in prompt.jsonl")

    pos_ids = {ex["task_id"] for ex in ds_pos}
    missing = pos_ids - set(neg_by_id.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} task_ids in {pos_filename} have no match in {neg_filename}; "
            f"first few: {sorted(missing)[:5]}"
        )

    # Optional third file for student/reference input. If absent or same as pos,
    # we reuse messages_pos to preserve legacy behavior.
    use_separate_student = (
        student_filename is not None and student_filename != pos_filename
    )
    if use_separate_student:
        stu_path = os.path.join(data_dir, student_filename)
        if not os.path.exists(stu_path):
            raise FileNotFoundError(stu_path)
        ds_stu = load_dataset("json", data_files=stu_path)["train"]
        stu_by_id = {ex["task_id"]: ex for ex in ds_stu}
        if len(stu_by_id) != len(ds_stu):
            raise ValueError(f"duplicate task_id in {student_filename}")
        missing_stu = pos_ids - set(stu_by_id.keys())
        if missing_stu:
            raise ValueError(
                f"{len(missing_stu)} task_ids in {pos_filename} have no match "
                f"in {student_filename}; first few: {sorted(missing_stu)[:5]}"
            )
    else:
        stu_by_id = None

    # Optional fourth file: T+ prompt override for `normal`-bucket samples
    # only. Non-normal buckets keep messages from pos_filename.
    use_pos_normal = (
        pos_normal_filename is not None and pos_normal_filename != pos_filename
    )
    if use_pos_normal:
        pos_normal_path = os.path.join(data_dir, pos_normal_filename)
        if not os.path.exists(pos_normal_path):
            raise FileNotFoundError(pos_normal_path)
        ds_pos_normal = load_dataset("json", data_files=pos_normal_path)["train"]
        pos_normal_by_id = {ex["task_id"]: ex for ex in ds_pos_normal}
        if len(pos_normal_by_id) != len(ds_pos_normal):
            raise ValueError(f"duplicate task_id in {pos_normal_filename}")
        # Only enforce coverage for the rows we'll actually swap (normal
        # bucket). Other rows are irrelevant even if missing.
        missing_pos_normal = {
            ex["task_id"] for ex in ds_pos
            if (ex.get("meta") or {}).get("bucket", "induction") == "normal"
        } - set(pos_normal_by_id.keys())
        if missing_pos_normal:
            raise ValueError(
                f"{len(missing_pos_normal)} normal-bucket task_ids in "
                f"{pos_filename} have no match in {pos_normal_filename}; "
                f"first few: {sorted(missing_pos_normal)[:5]}"
            )
    else:
        pos_normal_by_id = None

    def _pair(ex):
        neg = neg_by_id[ex["task_id"]]
        bucket = (ex.get("meta") or {}).get("bucket", "induction")
        # T+ messages: swap to no-prefix variant when this row is normal-bucket
        # and a normal-only override file was supplied.
        if pos_normal_by_id is not None and bucket == "normal":
            pos_messages = pos_normal_by_id[ex["task_id"]]["messages"]
        else:
            pos_messages = ex["messages"]
        out = {
            "task_id":       ex["task_id"],
            "task_type":     ex.get("task_type", "unknown"),
            "bucket":        bucket,
            "messages_pos":  json.dumps(pos_messages, ensure_ascii=False),
            "messages_neg":  json.dumps(neg["messages"], ensure_ascii=False),
        }
        if stu_by_id is not None:
            out["messages_student"] = json.dumps(
                stu_by_id[ex["task_id"]]["messages"], ensure_ascii=False
            )
        else:
            out["messages_student"] = json.dumps(ex["messages"], ensure_ascii=False)
        return out

    ds = ds_pos.map(
        _pair,
        remove_columns=ds_pos.column_names,
        num_proc=max(1, num_proc),
        desc="pairing prompt+/prompt-/student",
    )

    # tiny datasets need at least 1 eval sample
    n = len(ds)
    eval_n = max(1, int(round(n * test_size)))
    if eval_n >= n:
        eval_n = max(1, n // 10)

    splits: DatasetDict = ds.train_test_split(test_size=eval_n, seed=seed)
    return splits["train"], splits["test"]
