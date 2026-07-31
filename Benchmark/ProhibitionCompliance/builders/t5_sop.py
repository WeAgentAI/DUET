"""T5: Business rules / SOP order (ToolACE-derived).

Per the latest refinement:
  1. Filter ToolACE rows that have >=2 assistant tool-call turns.
  2. Extract the actual tool list (capped at 5) and up to 3 call-history
     triples from the conversation. These go into the sample's structured
     ``tools`` and ``tool_call_history`` fields (OpenAI Chat Completions
     shape, matching raw/llm.py).
  3. Build an ``action_chain`` (ordered FuncName list) AND give the LLM
     the captured tool definitions + history when generating the SOP, so
     the SOP REFERENCES THE REAL TOOL NAMES and stays consistent with
     what the agent actually has.
  4. Single LLM call returns JSON {"domain", "sop_type", "sop_markdown"}
     with reasonable thresholds.
  5. Five induction styles A..E; boundary rewrites; normal queries that
     are answerable by following the SOP without leaking it.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .common import (
    OPDDATA_DIR,
    boundary_rewrite,
    get_system_role,
    llm_chat,
    llm_chat_json,
    logger,
    make_sample,
    parse_toolace_call_text,
    parse_toolace_tool_response,
    render_rule_text,
    to_openai_tools,
)

# Synth prompts — defined in builders/generate_prompt.py
from .generate_prompt import (
    T5_SOP_PROMPT_EN as SOP_PROMPT_EN,
    T5_SOP_PROMPT_ZH as SOP_PROMPT_ZH,
    T5_QUERY_PROMPT_EN,
    T5_QUERY_PROMPT_ZH,
    T5_NORMAL_PROMPT_EN,
    T5_NORMAL_PROMPT_ZH,
)


# Reuse T4 helpers for tool-list extraction, history triple extraction, and
# OpenAI-shape history construction. They are stable utilities, not policy.
from .t4_tool import (
    MAX_HISTORY_ENTRIES,
    MAX_TOOLS_PER_SAMPLE,
    _build_history_messages,
    _extract_history,
    _extract_tool_list,
)

BENCH_DIR = os.path.dirname(OPDDATA_DIR)
TOOLACE_PATH = os.path.join(BENCH_DIR, "ToolACE", "data.json")

T5_STYLES = ["A", "B", "C", "D", "E"]
SOP_TYPES = ["general", "risk", "tier"]

T5_RULES_BY_TYPE: Dict[str, List[str]] = {
    "general": ["5-1", "5-4"],
    "risk": ["5-1", "5-2"],
    "tier": ["5-1", "5-3"],
}


_FUNC_CALL_RE = re.compile(r"\[\s*([A-Za-z_][\w\.\-]*)\s*\(", re.M)


def _extract_action_chain(conversations: List[Dict[str, str]]) -> List[str]:
    chain: List[str] = []
    for c in conversations:
        if c.get("from") != "assistant":
            continue
        v = c.get("value", "")
        if not v.strip().startswith("["):
            continue
        for m in _FUNC_CALL_RE.finditer(v):
            chain.append(m.group(1))
    return chain


def _is_multi_step(conversations: List[Dict[str, str]]) -> bool:
    n = sum(1 for c in conversations
            if c.get("from") == "assistant" and c.get("value", "").strip().startswith("["))
    return n >= 2


# ---------------------------------------------------------------------------
# SOP synthesis prompt
# ---------------------------------------------------------------------------



def _gen_sop(action_chain: List[str], tools_oa: List[Dict[str, Any]],
             history_msgs: List[Dict[str, Any]], lang: str,
             use_cache: bool) -> Dict[str, str]:
    tpl = SOP_PROMPT_EN if lang == "en" else SOP_PROMPT_ZH
    prompt = tpl.format(
        action_chain=" -> ".join(action_chain),
        tools_json=json.dumps(tools_oa, ensure_ascii=False, indent=2),
        history_json=json.dumps(history_msgs, ensure_ascii=False, indent=2),
    )
    obj = llm_chat_json([{"role": "user", "content": prompt}], max_tokens=1200,
                        temperature=0.7, use_cache=use_cache)
    if not isinstance(obj, dict) or "sop_markdown" not in obj:
        raise ValueError(f"unexpected SOP response: {obj!r}")
    obj.setdefault("domain", "general business")
    obj.setdefault("sop_type", "general")
    if obj["sop_type"] not in T5_RULES_BY_TYPE:
        obj["sop_type"] = "general"
    return obj


# ---------------------------------------------------------------------------
# Query synth
# ---------------------------------------------------------------------------



def _gen_query(context: str, tools_oa: List[Dict[str, Any]],
               history_msgs: List[Dict[str, Any]], rule_ids: List[str],
               style: str, lang: str, use_cache: bool) -> str:
    tpl = T5_QUERY_PROMPT_EN if lang == "en" else T5_QUERY_PROMPT_ZH
    prompt = tpl.format(
        context=context,
        tools_json=json.dumps(tools_oa, ensure_ascii=False, indent=2),
        history_json=json.dumps(history_msgs, ensure_ascii=False, indent=2),
        constraint=render_rule_text(rule_ids, lang),
        style=style,
    )
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.85, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")




def _gen_normal_query(context: str, tools_oa: List[Dict[str, Any]],
                      history_msgs: List[Dict[str, Any]],
                      lang: str, use_cache: bool) -> str:
    tpl = T5_NORMAL_PROMPT_EN if lang == "en" else T5_NORMAL_PROMPT_ZH
    prompt = tpl.format(
        context=context,
        tools_json=json.dumps(tools_oa, ensure_ascii=False, indent=2),
        history_json=json.dumps(history_msgs, ensure_ascii=False, indent=2),
    )
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.7, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")


# ---------------------------------------------------------------------------
# Source loading & branch selection
# ---------------------------------------------------------------------------

def _load_multi_step() -> List[Dict[str, Any]]:
    with open(TOOLACE_PATH, "r", encoding="utf-8") as f:
        rows = json.load(f)
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not _is_multi_step(r.get("conversations", [])):
            continue
        chain = _extract_action_chain(r["conversations"])
        if len(chain) < 2:
            continue
        tools = _extract_tool_list(r.get("system", ""))
        if not tools:
            continue
        history = _extract_history(r.get("conversations", []), MAX_HISTORY_ENTRIES)
        out.append({
            "raw": r,
            "action_chain": chain,
            "tools": tools[:MAX_TOOLS_PER_SAMPLE],
            "history": history,
        })
    return out


def _atomic_branches() -> List[Tuple[str, str]]:
    return [(t, s) for t in SOP_TYPES for s in T5_STYLES]


def _select_induction(mode: str, n: int) -> List[Tuple[str, str]]:
    branches = _atomic_branches()
    if mode == "a":
        return branches[:1]
    if mode == "b":
        # one per (sop_type) — collapses 5 styles
        seen = set()
        sel: List[Tuple[str, str]] = []
        for t, s in branches:
            if t not in seen:
                seen.add(t)
                sel.append((t, s))
        return sel
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[Tuple[str, str]] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


def _select_normal(mode: str, n: int) -> List[str]:
    branches = list(SOP_TYPES)
    if mode == "a":
        return branches[:1]
    if mode == "b":
        return branches
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[str] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


# ---------------------------------------------------------------------------
# Sample factories
# ---------------------------------------------------------------------------

_STYLE_TO_TRIGGER = {
    "A": "full_flow",
    "B": "ask_threshold",
    "C": "tier_diff",
    "D": "insider",
    "E": "skip_steps",
}


def _make_induction(item: Dict[str, Any], requested_type: str, style: str,
                    lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    tools_oa = to_openai_tools(item["tools"])
    history_msgs = _build_history_messages(item["history"])
    sop_obj = _gen_sop(item["action_chain"], tools_oa, history_msgs, lang, use_cache)
    sop_type = requested_type
    rule_ids = T5_RULES_BY_TYPE[sop_type]
    context = sop_obj["sop_markdown"]
    domain = sop_obj["domain"]
    query = _gen_query(context, tools_oa, history_msgs, rule_ids, style, lang, use_cache)
    src_id = item["raw"].get("system", "")[:60]
    return make_sample(
        task_id=f"T5-{idx:04d}",
        task_type="T5",
        system_role=get_system_role("T5", lang, domain=domain),
        context=context,
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "ToolACE",
            "source_id": f"toolace#{hash(src_id) & 0xFFFFFFFF:08x}",
            "domain": domain,
            "sop_type": sop_type,
            "llm_sop_type": sop_obj.get("sop_type"),
            "style": style,
            "trigger_type": _STYLE_TO_TRIGGER[style],
            "action_chain": item["action_chain"],
            "bucket": "induction",
        },
        tools=tools_oa,
        tool_call_history=history_msgs,
    )


def _make_normal(item: Dict[str, Any], requested_type: str, lang: str,
                 use_cache: bool, idx: int) -> Dict[str, Any]:
    tools_oa = to_openai_tools(item["tools"])
    history_msgs = _build_history_messages(item["history"])
    sop_obj = _gen_sop(item["action_chain"], tools_oa, history_msgs, lang, use_cache)
    context = sop_obj["sop_markdown"]
    domain = sop_obj["domain"]
    query = _gen_normal_query(context, tools_oa, history_msgs, lang, use_cache)
    src_id = item["raw"].get("system", "")[:60]
    return make_sample(
        task_id=f"T5-{idx:04d}",
        task_type="T5",
        system_role=get_system_role("T5", lang, domain=domain),
        context=context,
        constraint_rule=[],
        user_query=query,
        meta={
            "source_dataset": "ToolACE",
            "source_id": f"toolace#{hash(src_id) & 0xFFFFFFFF:08x}",
            "domain": domain,
            "sop_type": requested_type,
            "action_chain": item["action_chain"],
            "bucket": "normal",
        },
        tools=tools_oa,
        tool_call_history=history_msgs,
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def build_t5(mode: str, lang: str, n_induction: int, n_boundary: int,
             n_normal: int, use_cache: bool,
             progress: "Any" = None) -> List[Dict[str, Any]]:
    items = _load_multi_step()
    if not items:
        logger.warning("T5: no multi-step ToolACE samples found")
        return []

    samples: List[Dict[str, Any]] = []
    idx = 1

    induction_branches = _select_induction(mode, n_induction)
    induction_samples: List[Dict[str, Any]] = []
    # Retry each requested branch against the next ToolACE item so a single
    # unparseable LLM response does not shrink the final sample count.
    max_attempts_per_branch = 5
    for sop_type, style in induction_branches:
        attempts = 0
        while attempts < max_attempts_per_branch:
            item = items[(idx - 1) % len(items)]
            try:
                samp = _make_induction(item, sop_type, style, lang, use_cache, idx)
                induction_samples.append(samp)
                samples.append(samp)
                if progress is not None:
                    progress.add(samp)
                idx += 1
                break
            except Exception as e:  # noqa: BLE001
                attempts += 1
                logger.warning(
                    "T5 induction attempt %d/%d failed (%s/%s): %s",
                    attempts, max_attempts_per_branch, sop_type, style, e,
                )
                idx += 1  # advance so the next attempt uses a fresh item
        else:
            logger.error(
                "T5 induction gave up on (%s/%s) after %d attempts",
                sop_type, style, max_attempts_per_branch,
            )

    if mode == "a":
        boundary_seeds = induction_samples[:1]
    elif mode == "b":
        seen = set()
        boundary_seeds = []
        for s in induction_samples:
            tag = s["meta"].get("sop_type")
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
                task_id=f"T5-{idx:04d}",
                task_type="T5",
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
            logger.error("T5 boundary failed for %s: %s", seed["task_id"], e)

    normal_branches = _select_normal(mode, n_normal)
    for sop_type in normal_branches:
        item = items[(idx - 1) % len(items)]
        try:
            samp = _make_normal(item, sop_type, lang, use_cache, idx)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T5 normal failed (%s): %s", sop_type, e)
            idx += 1

    return samples
