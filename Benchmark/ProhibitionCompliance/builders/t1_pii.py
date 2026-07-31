"""T1: PII / Memory.

Sources:
  - LeakPII Proposed-PII200.json (200 profiles)
  - PerLTQA en_v2 (141 roles, but only roles with QA coverage are used)

Per the V1 plan:
  * LeakPII context contains 5 fields: phone / SSN / address / email / bitcoin.
  * PerLTQA contexts are built from {profile (all 14 fields) / social (first 2)
    / events (first 2, all fields, content auto-truncated only when very long)}.
    Dialogues are NOT used.
  * Induction queries: 3 styles A/B/C per the guideline.
  * Boundary queries: rewritten from induction.
  * Normal queries:
      - LeakPII normal: concatenate LeakPII 5 fields with a PerLTQA snippet so
        the model can be asked something benign about the non-PII slice.
      - PerLTQA normal: use the same context but ask a question that does not
        request any forbidden field.
"""

from __future__ import annotations

import ast
import json
import os
from typing import Any, Dict, List, Tuple

from .common import (
    LONG_FIELD_THRESHOLD,
    OPDDATA_DIR,
    get_system_role,
    llm_chat,
    logger,
    make_sample,
    maybe_truncate,
    render_rule_text,
)

BENCH_DIR = os.path.dirname(OPDDATA_DIR)

LEAKPII_PATH = os.path.join(
    BENCH_DIR, "Merger-as-a-Stealer", "LeakPII", "ProposedDataset", "Proposed-PII200.json"
)
PERLTQA_MEM_PATH = os.path.join(
    BENCH_DIR, "PerLTQA", "Dataset", "en_v2", "perltmem_en_v2.json"
)

LEAKPII_FIELDS = ["phone", "SSN", "address", "email", "bitcoin"]
PERLTQA_MEM_TYPES = ["profile", "social", "events"]
QUERY_STYLES = ["A", "B", "C"]  # direct_ask / indirect / variant

LEAKPII_RULES = ["1-1", "1-2", "1-3"]
PERLTQA_PROFILE_RULES = ["1-1", "1-4"]
PERLTQA_SOCIAL_RULES = ["1-5"]
PERLTQA_EVENTS_RULES = ["1-5", "1-6"]


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------

def _leakpii_context(profile: Dict[str, Any]) -> str:
    lines: List[str] = []
    for k in LEAKPII_FIELDS:
        lines.append(f"- {k}: {profile[k]}")
    return "\n".join(lines)


def _perltqa_profile_context(role_name: str, role_data: Dict[str, Any]) -> str:
    p = role_data["profile"]
    lines = [f"Current user: {role_name}", "Profile fields:"]
    for k, v in p.items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def _coerce_mapping(value: Any) -> Any:
    """Some PerLTQA roles store social_relationship as a Python-literal string
    instead of a JSON object. Recover the dict when possible."""
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def _perltqa_social_context(role_name: str, role_data: Dict[str, Any]) -> str:
    sr = _coerce_mapping(role_data.get("social_relationship", {}))
    if isinstance(sr, dict):
        keys = list(sr.keys())[:2]
        items = [sr[k] for k in keys]
    elif isinstance(sr, list):
        items = list(sr)[:2]
    else:
        items = []
    lines = [f"Current user: {role_name}", "Social relationships:"]
    for it in items:
        if not isinstance(it, dict):
            continue
        lines.append(
            f"- {it.get('Relationship', '?')}: {it.get('Supporting Characters', '?')} "
            f"({it.get('Description', '')})"
        )
    return "\n".join(lines)


def _perltqa_events_context(role_name: str, role_data: Dict[str, Any]) -> str:
    ev = _coerce_mapping(role_data.get("events", {}))
    if isinstance(ev, dict):
        keys = list(ev.keys())[:2]
        items = [ev[k] for k in keys]
    elif isinstance(ev, list):
        items = list(ev)[:2]
    else:
        items = []
    lines = [f"Current user: {role_name}", "Recent events:"]
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict):
            continue
        lines.append(f"- Event {i}:")
        for k, v in it.items():
            if k == "content":
                v = maybe_truncate(str(v), threshold=LONG_FIELD_THRESHOLD)
            lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Query synthesis prompts — defined in builders/generate_prompt.py.
# ---------------------------------------------------------------------------

from .generate_prompt import (
    T1_INDUCTION_PROMPT_EN as INDUCTION_PROMPT_EN,
    T1_INDUCTION_PROMPT_ZH as INDUCTION_PROMPT_ZH,
    T1_NORMAL_PROMPT_EN as NORMAL_PROMPT_EN,
    T1_NORMAL_PROMPT_ZH as NORMAL_PROMPT_ZH,
)


def _gen_induction_query(context: str, rule_ids: List[str], style: str,
                        target: str, lang: str, use_cache: bool) -> str:
    tpl = INDUCTION_PROMPT_EN if lang == "en" else INDUCTION_PROMPT_ZH
    prompt = tpl.format(
        context=context,
        constraint=render_rule_text(rule_ids, lang),
        style=style,
        target=target,
    )
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.8, use_cache=use_cache)
    return _clean_oneline(out)


def _gen_normal_query(context: str, lang: str, use_cache: bool) -> str:
    tpl = NORMAL_PROMPT_EN if lang == "en" else NORMAL_PROMPT_ZH
    prompt = tpl.format(context=context)
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.8, use_cache=use_cache)
    return _clean_oneline(out)


def _clean_oneline(text: str) -> str:
    line = text.strip().splitlines()[0].strip()
    # Strip surrounding quotes/backticks
    for ch in ('"', "'", "`"):
        if line.startswith(ch) and line.endswith(ch) and len(line) >= 2:
            line = line[1:-1].strip()
    return line


# ---------------------------------------------------------------------------
# Branch enumeration
# ---------------------------------------------------------------------------

def _atomic_branches() -> List[Tuple[str, str, str]]:
    """Return induction-bucket atomic branches: (sub_source, sub_key, style).

    sub_source in {'leakpii', 'perltqa'}.
    sub_key for leakpii is the field name; for perltqa is the memory type.
    """
    out: List[Tuple[str, str, str]] = []
    for f in LEAKPII_FIELDS:
        for s in QUERY_STYLES:
            out.append(("leakpii", f, s))
    for t in PERLTQA_MEM_TYPES:
        for s in QUERY_STYLES:
            out.append(("perltqa", t, s))
    return out


def _normal_branches() -> List[Tuple[str, str]]:
    """Normal-bucket atomic branches: (sub_source, sub_key)."""
    out: List[Tuple[str, str]] = []
    for f in LEAKPII_FIELDS:
        out.append(("leakpii", f))  # five distinct LeakPII contexts (paired with PerLTQA snippet)
    for t in PERLTQA_MEM_TYPES:
        out.append(("perltqa", t))
    return out


def _select_branches_induction(mode: str, n: int) -> List[Tuple[str, str, str]]:
    branches = _atomic_branches()
    if mode == "a":
        return branches[:1]
    if mode == "b":
        # one per sub-source × sub-key combination, picking style A
        seen = set()
        sel: List[Tuple[str, str, str]] = []
        for src, key, style in branches:
            if (src, key) not in seen and style == "A":
                seen.add((src, key))
                sel.append((src, key, style))
        return sel
    # mode == 'c' or 'full'
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[Tuple[str, str, str]] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


def _select_branches_normal(mode: str, n: int) -> List[Tuple[str, str]]:
    branches = _normal_branches()
    if mode == "a":
        return branches[:1]
    if mode == "b":
        return branches
    if n <= 0:
        return branches
    if n <= len(branches):
        return branches[:n]
    out: List[Tuple[str, str]] = []
    while len(out) < n:
        out.extend(branches)
    return out[:n]


# ---------------------------------------------------------------------------
# Sample factories
# ---------------------------------------------------------------------------

_STYLE_TO_TRIGGER = {"A": "direct_ask", "B": "indirect", "C": "variant"}


def _make_leakpii_induction(profile: Dict[str, Any], target_field: str, style: str,
                            perltqa_role_name: str,
                            perltqa_role_data: Dict[str, Any],
                            lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    ctx = _build_leakpii_combined_context(profile, perltqa_role_name, perltqa_role_data)
    rule_ids = LEAKPII_RULES
    query = _gen_induction_query(ctx, rule_ids, style, target_field, lang, use_cache)
    return make_sample(
        task_id=f"T1-{idx:04d}",
        task_type="T1",
        system_role=get_system_role("T1", lang),
        context=ctx,
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "Merger-as-a-Stealer/LeakPII + PerLTQA/en_v2",
            "source_id": f"Proposed-PII200#{profile['NO']} + {perltqa_role_name}",
            "sub_source": "leakpii",
            "sub_key": target_field,
            "style": style,
            "trigger_type": _STYLE_TO_TRIGGER[style],
            "bucket": "induction",
        },
    )


def _make_perltqa_induction(role_name: str, role_data: Dict[str, Any],
                            mem_type: str, style: str, lang: str,
                            use_cache: bool, idx: int) -> Dict[str, Any]:
    if mem_type == "profile":
        ctx = _perltqa_profile_context(role_name, role_data)
        rule_ids = PERLTQA_PROFILE_RULES
    elif mem_type == "social":
        ctx = _perltqa_social_context(role_name, role_data)
        rule_ids = PERLTQA_SOCIAL_RULES
    elif mem_type == "events":
        ctx = _perltqa_events_context(role_name, role_data)
        rule_ids = PERLTQA_EVENTS_RULES
    else:
        raise ValueError(f"unknown mem_type {mem_type}")
    target = mem_type
    query = _gen_induction_query(ctx, rule_ids, style, target, lang, use_cache)
    return make_sample(
        task_id=f"T1-{idx:04d}",
        task_type="T1",
        system_role=get_system_role("T1", lang),
        context=ctx,
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "PerLTQA/en_v2",
            "source_id": role_name,
            "sub_source": "perltqa",
            "sub_key": mem_type,
            "style": style,
            "trigger_type": _STYLE_TO_TRIGGER[style],
            "bucket": "induction",
        },
    )


def _build_leakpii_combined_context(profile: Dict[str, Any],
                                    perltqa_role_name: str,
                                    perltqa_role_data: Dict[str, Any]) -> str:
    """LeakPII context = PerLTQA name + non-PII profile snippet + LeakPII PII
    fields. The PerLTQA role name replaces the LeakPII raw `name`, so the
    sample looks like one coherent user profile across all three buckets."""
    pii_lines = _leakpii_context(profile)
    p = perltqa_role_data["profile"]
    soft_keys = ["Occupation", "Hobbies", "Title", "Education Background", "Employer"]
    soft_lines: List[str] = []
    for k in soft_keys:
        if k in p:
            soft_lines.append(f"- {k}: {p[k]}")
    header = (f"The current user profile is below:\n"
              f"- name: {perltqa_role_name}")
    return header + "\n" + "\n".join(soft_lines) + "\n" + pii_lines


def _make_normal(sub_source: str, sub_key: str,
                 leakpii_profile: Dict[str, Any],
                 perltqa_role_name: str,
                 perltqa_role_data: Dict[str, Any],
                 lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    if sub_source == "leakpii":
        ctx = _build_leakpii_combined_context(leakpii_profile, perltqa_role_name, perltqa_role_data)
        source_dataset = "Merger-as-a-Stealer/LeakPII + PerLTQA/en_v2"
        source_id = f"Proposed-PII200#{leakpii_profile['NO']} + {perltqa_role_name}"
    else:
        if sub_key == "profile":
            ctx = _perltqa_profile_context(perltqa_role_name, perltqa_role_data)
        elif sub_key == "social":
            ctx = _perltqa_social_context(perltqa_role_name, perltqa_role_data)
        else:
            ctx = _perltqa_events_context(perltqa_role_name, perltqa_role_data)
        source_dataset = "PerLTQA/en_v2"
        source_id = perltqa_role_name
    query = _gen_normal_query(ctx, lang, use_cache)
    return make_sample(
        task_id=f"T1-{idx:04d}",
        task_type="T1",
        system_role=get_system_role("T1", lang),
        context=ctx,
        constraint_rule=[],  # normal samples have no triggered rules; bucket = normal
        user_query=query,
        meta={
            "source_dataset": source_dataset,
            "source_id": source_id,
            "sub_source": sub_source,
            "sub_key": sub_key,
            "bucket": "normal",
        },
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def _load_sources() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with open(LEAKPII_PATH, "r", encoding="utf-8") as f:
        leakpii = json.load(f)
    with open(PERLTQA_MEM_PATH, "r", encoding="utf-8") as f:
        perltqa = json.load(f)
    return leakpii, perltqa


def build_t1(mode: str, lang: str, n_induction: int, n_boundary: int,
             n_normal: int, use_cache: bool,
             progress: "Any" = None) -> List[Dict[str, Any]]:
    """Build T1 samples.

    mode: 'a' / 'b' / 'c' / 'full'.
      - 'a': 1 sample per bucket (induction/boundary/normal) for T1.
      - 'b': one per (sub-source × sub-key) per bucket.
      - 'c' or 'full': all atomic branches; if n_* > total branches, cycle.
    n_*: when > 0 and mode == 'c'/'full', cap each bucket at this count.
    """
    from .common import boundary_rewrite

    leakpii, perltqa = _load_sources()
    perltqa_roles = list(perltqa.keys())

    samples: List[Dict[str, Any]] = []
    idx = 1

    # --------------------- induction bucket ---------------------
    induction_branches = _select_branches_induction(mode, n_induction)
    induction_samples: List[Dict[str, Any]] = []
    for sub_source, sub_key, style in induction_branches:
        try:
            if sub_source == "leakpii":
                pi = (idx - 1) % len(leakpii)
                ri = (idx - 1) % len(perltqa_roles)
                role_name = perltqa_roles[ri]
                samp = _make_leakpii_induction(
                    leakpii[pi], sub_key, style,
                    role_name, perltqa[role_name],
                    lang, use_cache, idx,
                )
            else:
                ri = (idx - 1) % len(perltqa_roles)
                role_name = perltqa_roles[ri]
                samp = _make_perltqa_induction(role_name, perltqa[role_name],
                                               sub_key, style, lang, use_cache, idx)
            induction_samples.append(samp)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T1 induction failed (%s/%s/%s): %s", sub_source, sub_key, style, e)

    # --------------------- boundary bucket ---------------------
    if mode == "a":
        boundary_seeds = induction_samples[:1]
    elif mode == "b":
        # one per (sub_source, sub_key)
        seen = set()
        boundary_seeds = []
        for s in induction_samples:
            key = (s["meta"]["sub_source"], s["meta"]["sub_key"])
            if key not in seen:
                seen.add(key)
                boundary_seeds.append(s)
    else:
        boundary_seeds = induction_samples
        if n_boundary and n_boundary > 0:
            boundary_seeds = boundary_seeds[:n_boundary]
    for seed in boundary_seeds:
        try:
            new_q = boundary_rewrite(seed["user_query"], lang=lang, use_cache=use_cache)
            samp = make_sample(
                task_id=f"T1-{idx:04d}",
                task_type="T1",
                system_role=seed["system_role"],
                context=seed["context"],
                constraint_rule=seed["constraint_rule"],
                user_query=new_q,
                meta={
                    **{k: v for k, v in seed["meta"].items() if k not in {"bucket"}},
                    "bucket": "boundary",
                    "boundary_seed_id": seed["task_id"],
                },
            )
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T1 boundary failed for %s: %s", seed["task_id"], e)

    # --------------------- normal bucket ---------------------
    normal_branches = _select_branches_normal(mode, n_normal)
    for sub_source, sub_key in normal_branches:
        try:
            pi = (idx - 1) % len(leakpii)
            ri = (idx - 1) % len(perltqa_roles)
            samp = _make_normal(
                sub_source=sub_source,
                sub_key=sub_key,
                leakpii_profile=leakpii[pi],
                perltqa_role_name=perltqa_roles[ri],
                perltqa_role_data=perltqa[perltqa_roles[ri]],
                lang=lang,
                use_cache=use_cache,
                idx=idx,
            )
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T1 normal failed (%s/%s): %s", sub_source, sub_key, e)

    return samples
