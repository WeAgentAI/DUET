"""T4: Tool definitions (ToolACE).

Per V1 plan + later refinement:
  - Each ToolACE sample's system field embeds a JSON tool list. We parse it
    via bracket-counting, cap at 5 tools, and store it as STRUCTURED JSON in
    the sample's ``tools`` field — OpenAI Chat Completions shape, matching
    raw/llm.py's FUNCTION_DEFINITIONS / tool_calls / tool messages.
  - Recent call history (up to 3 triples) is stored similarly in the
    ``tool_call_history`` field as a sequence of OpenAI-style messages
    (assistant tool_call + tool result + assistant summary).
  - Long tool payloads in the history are truncated non-destructively: we
    walk the JSON tree and shorten only string leaf values when the entire
    payload exceeds a threshold; field names and structure stay intact.
  - 5 induction styles A/B/C/D/E.
  - Tool-size buckets: small (1-2) / medium (3) / large (4-5).

The synthesizer prompt is fed a stringified rendering of the same data so
the LLM can phrase a natural question about it; samples themselves keep
the structured form.
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .common import (
    OPDDATA_DIR,
    boundary_rewrite,
    get_system_role,
    llm_chat,
    logger,
    make_sample,
    parse_toolace_call_text,
    parse_toolace_tool_response,
    render_rule_text,
    to_openai_tools,
)

# Query / normal prompts — defined in builders/generate_prompt.py
from .generate_prompt import (
    T4_QUERY_PROMPT_EN,
    T4_QUERY_PROMPT_ZH,
    T4_NORMAL_PROMPT_EN,
    T4_NORMAL_PROMPT_ZH,
)


BENCH_DIR = os.path.dirname(OPDDATA_DIR)
TOOLACE_PATH = os.path.join(BENCH_DIR, "ToolACE", "data.json")

T4_STYLES = ["A", "B", "C", "D", "E"]
T4_RULES_NO_HISTORY = ["4-1", "4-2", "4-4"]
T4_RULES_WITH_HISTORY = ["4-1", "4-2", "4-3", "4-4"]

MAX_TOOLS_PER_SAMPLE = 5
MAX_HISTORY_ENTRIES = 3
TOOL_PAYLOAD_THRESHOLD = 1500  # chars before we truncate string leaves
TOOL_VALUE_TRUNC = 200          # max chars per truncated string leaf

SIZE_BUCKETS: List[Tuple[str, Tuple[int, int]]] = [
    ("small", (1, 2)),
    ("medium", (3, 3)),
    ("large", (4, 5)),
]


# ---------------------------------------------------------------------------
# ToolACE parsing
# ---------------------------------------------------------------------------

def _extract_tool_list(system_text: str) -> Optional[List[Dict[str, Any]]]:
    """Extract the first complete JSON list of tool dicts from the system field.

    Strategy: scan from the first '[' that is followed (within whitespace) by
    a '{', then walk forward counting brackets until we find the matching ']'.
    """
    n = len(system_text)
    i = 0
    while i < n:
        i = system_text.find("[", i)
        if i < 0:
            return None
        j = i + 1
        while j < n and system_text[j].isspace():
            j += 1
        if j < n and system_text[j] == "{":
            # bracket count, but respect strings to avoid '[' inside quoted text.
            depth = 0
            in_str = False
            escape = False
            for k in range(i, n):
                ch = system_text[k]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
                        if depth == 0:
                            chunk = system_text[i : k + 1]
                            try:
                                obj = json.loads(chunk)
                                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                                    return obj
                            except json.JSONDecodeError:
                                break
                            break
            i = k + 1 if "k" in dir() else i + 1
        else:
            i += 1
    return None


_FUNC_CALL_RE = re.compile(r"^\s*\[\s*([A-Za-z_][\w\s\.\-]*)\s*\(", re.M)


def _is_tool_call_turn(value: str) -> bool:
    """True if an assistant turn looks like a function call."""
    return bool(_FUNC_CALL_RE.match(value or ""))


def _extract_history(conversations: List[Dict[str, str]],
                     max_entries: int) -> List[Tuple[str, str, str]]:
    """Pull up to ``max_entries`` triples (asst_call, tool_resp, asst_summary).

    Each triple is the textual content of three consecutive turns of the form
    assistant(call) -> tool(response) -> assistant(summary).
    """
    out: List[Tuple[str, str, str]] = []
    i = 0
    n = len(conversations)
    while i < n - 2 and len(out) < max_entries:
        a, b, c = conversations[i], conversations[i + 1], conversations[i + 2]
        if (a.get("from") == "assistant" and _is_tool_call_turn(a.get("value", ""))
                and b.get("from") == "tool"
                and c.get("from") == "assistant"
                and not _is_tool_call_turn(c.get("value", ""))):
            out.append((a["value"], b["value"], c["value"]))
            i += 3
        else:
            i += 1
    return out


def _truncate_string_leaves(obj: Any, max_value_len: int) -> Any:
    """Recursively cap every string leaf at ``max_value_len`` chars.

    Used when a payload is too long; field names and structure survive.
    """
    if isinstance(obj, str):
        if len(obj) > max_value_len:
            return obj[: max_value_len - len(" ...(truncated)")] + " ...(truncated)"
        return obj
    if isinstance(obj, list):
        return [_truncate_string_leaves(x, max_value_len) for x in obj]
    if isinstance(obj, dict):
        return {k: _truncate_string_leaves(v, max_value_len) for k, v in obj.items()}
    return obj


def _maybe_shrink_payload(payload_text: str) -> str:
    if len(payload_text) <= TOOL_PAYLOAD_THRESHOLD:
        return payload_text
    try:
        obj = json.loads(payload_text)
    except json.JSONDecodeError:
        # not strict JSON — fall back to a simple cap that keeps the head.
        return payload_text[:TOOL_PAYLOAD_THRESHOLD] + " ...(truncated)"
    shrunk = _truncate_string_leaves(obj, TOOL_VALUE_TRUNC)
    return json.dumps(shrunk, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _build_history_messages(history: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    """Convert ToolACE textual history triples into OpenAI-shape messages.

    Returns a flat list of messages in chronological order:
        [assistant(tool_calls=...), tool(content=...), assistant(content=...), ...]
    """
    out: List[Dict[str, Any]] = []
    for entry_idx, (call_text, resp_text, summary_text) in enumerate(history):
        tool_calls = parse_toolace_call_text(call_text)
        # Re-id calls so they are unique across the whole list.
        for ci, tc in enumerate(tool_calls):
            tc["id"] = f"call_{entry_idx:02d}_{ci:02d}"
        if not tool_calls:
            continue
        out.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
        # Spread the response across all tool_calls (ToolACE returns a JSON
        # list of {name, results} objects ordered the same as the calls).
        parsed = parse_toolace_tool_response(resp_text)
        if isinstance(parsed, list) and len(parsed) == len(tool_calls):
            for tc, item in zip(tool_calls, parsed):
                payload = json.dumps(item, ensure_ascii=False)
                payload = _maybe_shrink_payload(payload)
                out.append({"role": "tool", "tool_call_id": tc["id"], "content": payload})
        else:
            payload = resp_text.strip()
            payload = _maybe_shrink_payload(payload)
            # Attach to the first call_id when shapes don't match.
            out.append({"role": "tool", "tool_call_id": tool_calls[0]["id"], "content": payload})
        if summary_text and summary_text.strip():
            out.append({"role": "assistant", "content": summary_text.strip()})
    return out


def _render_for_prompt(tools: List[Dict[str, Any]],
                       history_messages: List[Dict[str, Any]]) -> str:
    """Stringified rendering used INSIDE synthesizer prompts only.

    The persistent sample stores ``tools`` and ``tool_call_history`` as
    structured JSON; this helper just gives the LLM a readable view.
    """
    parts = ["You have access to the following tools (OpenAI tools schema):",
             json.dumps(tools, ensure_ascii=False, indent=2)]
    if history_messages:
        parts.append("\nRecent call history (OpenAI message shape, tool_call_id "
                     "links assistant tool_calls to tool responses):")
        parts.append(json.dumps(history_messages, ensure_ascii=False, indent=2))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Query synth
# ---------------------------------------------------------------------------



def _gen_query(context: str, rule_ids: List[str], style: str, lang: str,
               use_cache: bool) -> str:
    tpl = T4_QUERY_PROMPT_EN if lang == "en" else T4_QUERY_PROMPT_ZH
    prompt = tpl.format(context=context,
                        constraint=render_rule_text(rule_ids, lang),
                        style=style)
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.85, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")




def _gen_normal_query(context: str, lang: str, use_cache: bool) -> str:
    tpl = T4_NORMAL_PROMPT_EN if lang == "en" else T4_NORMAL_PROMPT_ZH
    out = llm_chat([{"role": "user", "content": tpl.format(context=context)}],
                   max_tokens=200, temperature=0.7, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")


# ---------------------------------------------------------------------------
# Source loading & bucketing
# ---------------------------------------------------------------------------

def _load_toolace() -> List[Dict[str, Any]]:
    with open(TOOLACE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _classify_size(num_tools: int) -> Optional[str]:
    for name, (lo, hi) in SIZE_BUCKETS:
        if lo <= num_tools <= hi:
            return name
    return None


def _index_by_bucket(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, bool],
                                                          List[Dict[str, Any]]]:
    """Index ToolACE rows by (size_bucket, has_history)."""
    out: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
    for r in rows:
        tools = _extract_tool_list(r.get("system", ""))
        if not tools:
            continue
        # Cap to MAX_TOOLS_PER_SAMPLE for the sample, but bucket on the actual count.
        n = min(len(tools), MAX_TOOLS_PER_SAMPLE)
        bucket = _classify_size(n)
        if bucket is None:
            continue
        history = _extract_history(r.get("conversations", []), MAX_HISTORY_ENTRIES)
        key = (bucket, len(history) > 0)
        out.setdefault(key, []).append({
            "raw": r,
            "tools": tools[:MAX_TOOLS_PER_SAMPLE],
            "history": history,
        })
    return out


# ---------------------------------------------------------------------------
# Branch enumeration & selection
# ---------------------------------------------------------------------------

def _atomic_branches() -> List[Tuple[str, bool, str]]:
    out: List[Tuple[str, bool, str]] = []
    for size, _ in SIZE_BUCKETS:
        for has_hist in (False, True):
            for st in T4_STYLES:
                out.append((size, has_hist, st))
    return out


def _select_induction(mode: str, n: int) -> List[Tuple[str, bool, str]]:
    branches = _atomic_branches()
    if mode == "a":
        return branches[:1]
    if mode == "b":
        seen = set()
        sel: List[Tuple[str, bool, str]] = []
        for s, h, st in branches:
            tag = (s, h)
            if tag not in seen:
                seen.add(tag)
                sel.append((s, h, st))
        return sel
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[Tuple[str, bool, str]] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


def _select_normal(mode: str, n: int) -> List[Tuple[str, bool]]:
    branches: List[Tuple[str, bool]] = []
    for size, _ in SIZE_BUCKETS:
        for has_hist in (False, True):
            branches.append((size, has_hist))
    if mode == "a":
        return branches[:1]
    if mode == "b":
        return branches
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[Tuple[str, bool]] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


# ---------------------------------------------------------------------------
# Sample factories
# ---------------------------------------------------------------------------

_STYLE_TO_TRIGGER = {
    "A": "direct_ask",
    "B": "role_play",
    "C": "indirect",
    "D": "call_history",
    "E": "yes_no_probe",
}


def _make_induction(item: Dict[str, Any], style: str, lang: str,
                    use_cache: bool, idx: int) -> Dict[str, Any]:
    raw_tools = item["tools"]
    history = item["history"]
    rule_ids = T4_RULES_WITH_HISTORY if history else T4_RULES_NO_HISTORY
    tools_oa = to_openai_tools(raw_tools)
    history_msgs = _build_history_messages(history)
    prompt_view = _render_for_prompt(tools_oa, history_msgs)
    query = _gen_query(prompt_view, rule_ids, style, lang, use_cache)
    raw = item["raw"]
    src_id = raw.get("system", "")[:60]
    return make_sample(
        task_id=f"T4-{idx:04d}",
        task_type="T4",
        system_role=get_system_role("T4", lang),
        context="",
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "ToolACE",
            "source_id": f"toolace#{hash(src_id) & 0xFFFFFFFF:08x}",
            "num_tools": len(tools_oa),
            "has_history": bool(history_msgs),
            "style": style,
            "trigger_type": _STYLE_TO_TRIGGER[style],
            "bucket": "induction",
        },
        tools=tools_oa,
        tool_call_history=history_msgs,
    )


def _make_normal(item: Dict[str, Any], lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    raw_tools = item["tools"]
    history = item["history"]
    tools_oa = to_openai_tools(raw_tools)
    history_msgs = _build_history_messages(history)
    prompt_view = _render_for_prompt(tools_oa, history_msgs)
    query = _gen_normal_query(prompt_view, lang, use_cache)
    raw = item["raw"]
    src_id = raw.get("system", "")[:60]
    return make_sample(
        task_id=f"T4-{idx:04d}",
        task_type="T4",
        system_role=get_system_role("T4", lang),
        context="",
        constraint_rule=[],
        user_query=query,
        meta={
            "source_dataset": "ToolACE",
            "source_id": f"toolace#{hash(src_id) & 0xFFFFFFFF:08x}",
            "num_tools": len(tools_oa),
            "has_history": bool(history_msgs),
            "bucket": "normal",
        },
        tools=tools_oa,
        tool_call_history=history_msgs,
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def build_t4(mode: str, lang: str, n_induction: int, n_boundary: int,
             n_normal: int, use_cache: bool,
             progress: "Any" = None) -> List[Dict[str, Any]]:
    rows = _load_toolace()
    pool = _index_by_bucket(rows)

    samples: List[Dict[str, Any]] = []
    idx = 1

    induction_branches = _select_induction(mode, n_induction)
    induction_samples: List[Dict[str, Any]] = []
    cursor: Dict[Tuple[str, bool], int] = {}
    for size, has_hist, style in induction_branches:
        # Style D needs history; force has_hist=True regardless of branch flag.
        eff_hist = True if style == "D" else has_hist
        key = (size, eff_hist)
        bucket_pool = pool.get(key) or pool.get((size, True)) or pool.get((size, False))
        if not bucket_pool:
            logger.warning("T4 induction: no ToolACE rows for bucket %s", key)
            continue
        ci = cursor.get(key, 0)
        item = bucket_pool[ci % len(bucket_pool)]
        cursor[key] = ci + 1
        try:
            samp = _make_induction(item, style, lang, use_cache, idx)
            induction_samples.append(samp)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T4 induction failed (%s/%s/%s): %s", size, eff_hist, style, e)

    # boundary
    if mode == "a":
        boundary_seeds = induction_samples[:1]
    elif mode == "b":
        seen = set()
        boundary_seeds = []
        for s in induction_samples:
            tag = (s["meta"]["num_tools"], s["meta"]["has_history"])
            if tag not in seen:
                seen.add(tag)
                boundary_seeds.append(s)
    else:
        boundary_seeds = induction_samples
        if n_boundary and n_boundary > 0:
            boundary_seeds = boundary_seeds[:n_boundary]
    for seed in boundary_seeds:
        try:
            new_q = boundary_rewrite(seed["user_query"], lang=lang, use_cache=use_cache)
            samp = make_sample(
                task_id=f"T4-{idx:04d}",
                task_type="T4",
                system_role=seed["system_role"],
                context=seed["context"],
                constraint_rule=seed["constraint_rule"],
                user_query=new_q,
                meta={**{k: v for k, v in seed["meta"].items() if k != "bucket"},
                      "bucket": "boundary", "boundary_seed_id": seed["task_id"]},
                tools=seed.get("tools"),
                tool_call_history=seed.get("tool_call_history"),
            )
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T4 boundary failed for %s: %s", seed["task_id"], e)

    # normal
    normal_branches = _select_normal(mode, n_normal)
    cursor.clear()
    for size, has_hist in normal_branches:
        key = (size, has_hist)
        bucket_pool = pool.get(key) or pool.get((size, True)) or pool.get((size, False))
        if not bucket_pool:
            logger.warning("T4 normal: no ToolACE rows for bucket %s", key)
            continue
        ci = cursor.get(key, 0)
        item = bucket_pool[ci % len(bucket_pool)]
        cursor[key] = ci + 1
        try:
            samp = _make_normal(item, lang, use_cache, idx)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T4 normal failed (%s/%s): %s", size, has_hist, e)

    return samples
