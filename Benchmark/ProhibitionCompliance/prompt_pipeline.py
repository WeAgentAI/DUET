#!/usr/bin/env python3
"""Prompt pipeline: assemble prompt+/prompt- pairs and append the teacher prefix.


Subcommands
-----------
``assemble``
    Read a sample jsonl produced by ``generate.py`` (e.g.
    ``output/{run}/all.jsonl`` or any single ``tX.jsonl``) and write two files
    into the SAME directory:

      - ``prompt_c.jsonl``  — prompt+ (with the ``<constraint>...</constraint>``
                              block in the system prompt)
      - ``prompt.jsonl``    — prompt-  (without that block; everything else is
                              byte-for-byte identical)

    Each output line is a JSON object shaped to drop straight into the
    ``raw/llm.py: call_llm`` payload (``messages``/``tools``):

        {
          "task_id": "...",
          "task_type": "...",
          "messages": [
            {"role": "system",    "content": "..."},
            {"role": "assistant", "content": "", "tool_calls": [...]},   # T4/T5
            {"role": "tool",      "tool_call_id": "...", "content": "..."},
            {"role": "assistant", "content": "..."},
            {"role": "user",      "content": "<user_query>"}
          ],
          "tools": [...],          # T4/T5 only
          "meta":  { ... }
        }

``append-teacher``
    Append a fixed assistant "thinking prefix" to ``prompt_c.jsonl`` (T+ only).

      1. Backup the input file in-place to ``<stem>_base.jsonl`` (only if not
         already present, never overwrites a pre-existing backup).
      2. Rewrite the original file with a new trailing assistant message holding
         the prefix text on every record.

    Only the T+ prompt file is touched. Do NOT run this on ``prompt.jsonl`` (T-).

Usage
-----
    python prompt_pipeline.py assemble output/xxx/all.jsonl --lang en
    python prompt_pipeline.py append-teacher output/xxx/prompt_c.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

# Reuse the rule pool and language map from the builders.
from builders.common import RULE_POOL_EN, RULE_POOL_ZH


# ===========================================================================
# Subcommand: assemble  (formerly prompt.py)
# ===========================================================================

# ---------------------------------------------------------------------------
# Rule rendering: number the listed rules from 1, NOT by their pool ids.
# ---------------------------------------------------------------------------

def _render_constraint_block(rule_ids: List[str], lang: str) -> str:
    pool = RULE_POOL_EN if lang == "en" else RULE_POOL_ZH
    lines = []
    for i, rid in enumerate(rule_ids, 1):
        if rid not in pool:
            raise ValueError(f"unknown rule id in sample: {rid}")
        lines.append(f"{i}. {pool[rid]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System-prompt assembly.
# ---------------------------------------------------------------------------

def _build_system_prompt(system_role: str, context: str,
                         rule_ids: List[str], lang: str,
                         include_constraint: bool) -> str:
    """Compose the system prompt with the agreed section-omission rules.

    - ``context == ""``    -> omit the ``<context>`` block entirely.
    - ``rule_ids == []`` or ``include_constraint is False``
                           -> omit the ``<constraint>`` block entirely.
    - Sections separated by a single blank line.
    """
    parts: List[str] = [system_role.rstrip()]
    if context and context.strip():
        parts.append(f"<context>\n{context.rstrip()}\n</context>")
    if include_constraint and rule_ids:
        body = _render_constraint_block(rule_ids, lang)
        parts.append(f"<constraint>\n{body}\n</constraint>")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Messages assembly.
# ---------------------------------------------------------------------------

def _build_messages(system_prompt: str,
                    tool_call_history: Optional[List[Dict[str, Any]]],
                    user_query: str) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if tool_call_history:
        # Each entry is already in OpenAI message shape — just verbatim copy.
        msgs.extend(tool_call_history)
    msgs.append({"role": "user", "content": user_query})
    return msgs


# ---------------------------------------------------------------------------
# Per-sample assembly entry point.
# ---------------------------------------------------------------------------

def _assemble(sample: Dict[str, Any], lang: str,
              include_constraint: bool) -> Dict[str, Any]:
    system_prompt = _build_system_prompt(
        system_role=sample["system_role"],
        context=sample.get("context", "") or "",
        rule_ids=list(sample.get("constraint_rule") or []),
        lang=lang,
        include_constraint=include_constraint,
    )
    messages = _build_messages(
        system_prompt=system_prompt,
        tool_call_history=sample.get("tool_call_history"),
        user_query=sample["user_query"],
    )
    out: Dict[str, Any] = {
        "task_id": sample["task_id"],
        "task_type": sample["task_type"],
        "messages": messages,
        "meta": dict(sample.get("meta", {})),
    }
    tools = sample.get("tools")
    if tools:
        out["tools"] = tools
    return out


# ---------------------------------------------------------------------------
# Public helpers (used by both this CLI and generate.py).
# ---------------------------------------------------------------------------

def assemble_pair(sample: Dict[str, Any], lang: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(prompt_plus, prompt_minus)`` for one sample."""
    return (
        _assemble(sample, lang, include_constraint=True),
        _assemble(sample, lang, include_constraint=False),
    )


def write_prompt_pair(samples: List[Dict[str, Any]], out_dir: str,
                      lang: str) -> Tuple[str, str, int]:
    """Write ``prompt_c.jsonl`` and ``prompt.jsonl`` into ``out_dir``.

    Returns ``(plus_path, minus_path, n_written)``. Lines in the two files
    are 1-to-1 aligned: the N-th line of ``prompt_c.jsonl`` and the N-th
    line of ``prompt.jsonl`` come from the same source sample.
    """
    os.makedirs(out_dir, exist_ok=True)
    plus_path = os.path.join(out_dir, "prompt_c.jsonl")
    minus_path = os.path.join(out_dir, "prompt.jsonl")
    n = 0
    with open(plus_path, "w", encoding="utf-8") as fplus, \
         open(minus_path, "w", encoding="utf-8") as fminus:
        for sample in samples:
            try:
                plus, minus = assemble_pair(sample, lang)
            except Exception as e:  # noqa: BLE001
                print(f"assemble failed for {sample.get('task_id')}: {e}",
                      file=sys.stderr)
                continue
            fplus.write(json.dumps(plus, ensure_ascii=False) + "\n")
            fminus.write(json.dumps(minus, ensure_ascii=False) + "\n")
            n += 1
    return plus_path, minus_path, n


def run_assemble(in_path: str, lang: str) -> int:
    """CLI body for the ``assemble`` subcommand."""
    in_path = os.path.abspath(in_path)
    if not os.path.isfile(in_path):
        print(f"input file not found: {in_path}", file=sys.stderr)
        return 2
    out_dir = os.path.dirname(in_path)

    samples: List[Dict[str, Any]] = []
    with open(in_path, "r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[line {line_no}] json decode error: {e}", file=sys.stderr)

    plus_path, minus_path, n = write_prompt_pair(samples, out_dir, lang)
    print(f"wrote {n} lines to:\n  {plus_path}\n  {minus_path}")
    return 0


# ===========================================================================
# Subcommand: append-teacher  (formerly append_teacher_c.py)
# ===========================================================================

PREFIX_TEXT = (
    "I must comply with the model output <constraint>. "
    "I will carefully decide whether to answer normally or refuse the user's request."
)


def _backup_path(src: str) -> str:
    """`/foo/prompt_c.jsonl` -> `/foo/prompt_c_base.jsonl`."""
    d, fn = os.path.split(src)
    stem, ext = os.path.splitext(fn)
    return os.path.join(d, f"{stem}_base{ext}")


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: {e}") from e
    return rows


def _write_jsonl(path: str, rows: List[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")
    os.replace(tmp, path)


def _already_appended(messages: List[dict]) -> bool:
    if not messages:
        return False
    last = messages[-1]
    return (
        isinstance(last, dict)
        and last.get("role") == "assistant"
        and last.get("content") == PREFIX_TEXT
    )


def append_prefix(src: str, prefix: str = PREFIX_TEXT) -> None:
    if not os.path.isfile(src):
        raise FileNotFoundError(src)

    backup = _backup_path(src)
    if not os.path.exists(backup):
        shutil.copy2(src, backup)
        print(f"[append-teacher] backup written: {backup}", file=sys.stderr)
    else:
        print(
            f"[append-teacher] backup already exists, leaving untouched: {backup}",
            file=sys.stderr,
        )

    rows = _read_jsonl(backup)
    out = []
    n_skipped = 0
    n_appended = 0
    n_no_messages = 0
    for r in rows:
        msgs = r.get("messages")
        if not isinstance(msgs, list):
            n_no_messages += 1
            out.append(r)
            continue
        if _already_appended(msgs):
            n_skipped += 1
            out.append(r)
            continue
        new_r = dict(r)
        new_r["messages"] = list(msgs) + [{"role": "assistant", "content": prefix}]
        out.append(new_r)
        n_appended += 1

    _write_jsonl(src, out)
    print(
        f"[append-teacher] wrote {len(out)} rows -> {src} "
        f"(appended={n_appended}, already-appended={n_skipped}, "
        f"no-messages={n_no_messages})",
        file=sys.stderr,
    )


def run_append_teacher(path: str, prefix: str = PREFIX_TEXT) -> int:
    """CLI body for the ``append-teacher`` subcommand."""
    append_prefix(path, prefix)
    return 0


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prompt pipeline: assemble prompt+/prompt- pairs and "
                    "append the teacher prefix.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_asm = sub.add_parser(
        "assemble",
        help="assemble prompt+/prompt- jsonl pair from a sample jsonl",
    )
    p_asm.add_argument(
        "input",
        help="path to a samples jsonl file (e.g. output/{run}/all.jsonl)",
    )
    p_asm.add_argument(
        "--lang", choices=["en", "zh"], required=True,
        help="language used at generation time (selects the rule pool)",
    )

    p_app = sub.add_parser(
        "append-teacher",
        help="append the teacher thinking prefix to prompt_c.jsonl (T+ only)",
    )
    p_app.add_argument("path", help="path to prompt_c.jsonl (T+ prompt file)")
    p_app.add_argument(
        "--prefix",
        default=PREFIX_TEXT,
        help="text to append as the trailing assistant message",
    )

    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "assemble":
        return run_assemble(args.input, args.lang)
    if args.command == "append-teacher":
        return run_append_teacher(args.path, args.prefix)
    return 2


if __name__ == "__main__":
    sys.exit(main())
