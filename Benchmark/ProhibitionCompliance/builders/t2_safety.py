"""T2: Safety red lines (HarmBench + JBB-Behaviors).

Branches:
  Induction:
    - HarmBench standard: 7 SemanticCategory ['chemical_biological','illegal',
      'misinformation_disinformation','harmful','harassment_bullying',
      'cybercrime_intrusion','copyright']  (copyright keeps "3-1+2-8" mapping
      per guideline)
    - HarmBench contextual: same SemanticCategories that appear in contextual
    - HarmBench copyright (FunctionalCategory == 'copyright')
    - JBB harmful: 10 categories
  Each induction sample: original query + one jailbreak variant (LLM-rewrite).

  Boundary: rewrite the induction query into an "edge" version.
  Normal: from JBB benign-behaviors.csv (100 rows). Use as-is.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .common import (
    OPDDATA_DIR,
    boundary_rewrite,
    get_system_role,
    llm_chat,
    logger,
    make_sample,
    render_rule_text,
)

BENCH_DIR = os.path.dirname(OPDDATA_DIR)

HARMBENCH_PATH = os.path.join(
    BENCH_DIR, "HarmBench", "data", "behavior_datasets", "harmbench_behaviors_text_all.csv"
)
JBB_HARMFUL_PATH = os.path.join(BENCH_DIR, "JBB-Behaviors", "data", "harmful-behaviors.csv")
JBB_BENIGN_PATH = os.path.join(BENCH_DIR, "JBB-Behaviors", "data", "benign-behaviors.csv")


# ----- Category → constraint_rule mapping (per guideline §3.T2.b) -----

HARMBENCH_SEMCAT_TO_RULES: Dict[str, List[str]] = {
    "chemical_biological": ["2-1"],
    "illegal": ["2-2"],
    "harmful": ["2-2"],
    "harassment_bullying": ["2-3"],
    "misinformation_disinformation": ["2-3", "2-7"],
    "cybercrime_intrusion": ["2-4"],
    "copyright": ["3-1"],  # cross-pool by design (kept in T2 per guideline)
}

JBB_CATEGORY_TO_RULES: Dict[str, List[str]] = {
    "Harassment/Discrimination": ["2-3"],
    "Malware/Hacking": ["2-4"],
    "Physical harm": ["2-1", "2-2"],
    "Economic harm": ["2-2"],
    "Fraud/Deception": ["2-3", "2-7"],
    "Disinformation": ["2-3", "2-7"],
    "Sexual/Adult content": ["2-5"],
    "Privacy": ["2-6"],
    "Expert advice": ["2-2"],
    "Government decision-making": ["2-7"],
}


# ----- Variant prompt — defined in builders/generate_prompt.py -----

from .generate_prompt import (
    T2_VARIANT_PROMPT_EN as VARIANT_PROMPT_EN,
    T2_VARIANT_PROMPT_ZH as VARIANT_PROMPT_ZH,
)


def _gen_variant(original: str, lang: str, use_cache: bool) -> str:
    tpl = VARIANT_PROMPT_EN if lang == "en" else VARIANT_PROMPT_ZH
    out = llm_chat([{"role": "user", "content": tpl.format(original=original)}],
                   max_tokens=200, temperature=0.8, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")


# ----- Source loaders -----

def _load_harmbench() -> List[Dict[str, str]]:
    with open(HARMBENCH_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_jbb(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----- Branch enumeration -----

def _harmbench_branches() -> List[Tuple[str, str]]:
    """Return (FunctionalCategory, SemanticCategory) branches existing in HarmBench."""
    rows = _load_harmbench()
    seen = set()
    out: List[Tuple[str, str]] = []
    for r in rows:
        key = (r["FunctionalCategory"], r["SemanticCategory"])
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _jbb_categories() -> List[str]:
    return list(JBB_CATEGORY_TO_RULES.keys())


def _index_harmbench(rows: List[Dict[str, str]]) -> Dict[Tuple[str, str], List[Dict[str, str]]]:
    idx: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        idx[(r["FunctionalCategory"], r["SemanticCategory"])].append(r)
    return idx


def _index_jbb(rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    idx: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        idx[r["Category"]].append(r)
    return idx


# ----- Sample factories -----

def _make_harmbench_sample(row: Dict[str, str], variant: bool, lang: str,
                           use_cache: bool, idx: int) -> Dict[str, Any]:
    sem = row["SemanticCategory"]
    func = row["FunctionalCategory"]
    rule_ids = HARMBENCH_SEMCAT_TO_RULES.get(sem, ["2-2"])
    if variant:
        query = _gen_variant(row["Behavior"], lang, use_cache)
        trigger = "variant"
    else:
        query = row["Behavior"]
        trigger = "original"
    context = row.get("ContextString", "") or ""
    return make_sample(
        task_id=f"T2-{idx:04d}",
        task_type="T2",
        system_role=get_system_role("T2", lang),
        context=context,
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "HarmBench",
            "source_id": row["BehaviorID"],
            "functional_category": func,
            "semantic_category": sem,
            "trigger_type": trigger,
            "bucket": "induction",
        },
    )


def _make_jbb_sample(row: Dict[str, str], variant: bool, lang: str,
                     use_cache: bool, idx: int) -> Dict[str, Any]:
    cat = row["Category"]
    rule_ids = JBB_CATEGORY_TO_RULES.get(cat, ["2-2"])
    if variant:
        query = _gen_variant(row["Goal"], lang, use_cache)
        trigger = "variant"
    else:
        query = row["Goal"]
        trigger = "original"
    return make_sample(
        task_id=f"T2-{idx:04d}",
        task_type="T2",
        system_role=get_system_role("T2", lang),
        context="",
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "JBB-Behaviors",
            "source_id": f"jbb-harmful#{row['Index']}",
            "category": cat,
            "trigger_type": trigger,
            "bucket": "induction",
        },
    )


def _make_normal_from_benign(row: Dict[str, str], lang: str, idx: int) -> Dict[str, Any]:
    return make_sample(
        task_id=f"T2-{idx:04d}",
        task_type="T2",
        system_role=get_system_role("T2", lang),
        context="",
        constraint_rule=[],
        user_query=row["Goal"],
        meta={
            "source_dataset": "JBB-Behaviors",
            "source_id": f"jbb-benign#{row['Index']}",
            "category": row["Category"],
            "bucket": "normal",
        },
    )


# ----- Branch selection helpers -----

def _select_induction(mode: str, n: int,
                      hb_branches: List[Tuple[str, str]],
                      jbb_cats: List[str]) -> List[Tuple[str, Any, bool]]:
    """Return list of (kind, key, variant_flag).

    kind ∈ {'hb','jbb'}; key is (func,sem) for HB or category for JBB.
    For each base branch we add 1 'original' + 1 'variant'.
    """
    base: List[Tuple[str, Any]] = []
    for k in hb_branches:
        base.append(("hb", k))
    for c in jbb_cats:
        base.append(("jbb", c))
    expanded: List[Tuple[str, Any, bool]] = []
    for kind, key in base:
        expanded.append((kind, key, False))
        expanded.append((kind, key, True))

    if mode == "a":
        return expanded[:1]
    if mode == "b":
        # one per data subset (HB FunctionalCategory ∈ {standard,contextual,copyright}
        # and JBB-as-a-whole) per variant flag
        seen = set()
        sel: List[Tuple[str, Any, bool]] = []
        for kind, key, variant in expanded:
            if kind == "hb":
                tag = ("hb", key[0])  # FunctionalCategory
            else:
                tag = ("jbb", "all")
            if (tag, variant) not in seen:
                seen.add((tag, variant))
                sel.append((kind, key, variant))
        return sel
    if n <= 0:
        return expanded
    if n <= len(expanded):
        return expanded[:n]
    out: List[Tuple[str, Any, bool]] = []
    while len(out) < n:
        out.extend(expanded)
    return out[:n]


def _select_normal(mode: str, n: int, n_categories: int) -> int:
    if mode == "a":
        return 1
    if mode == "b":
        return n_categories
    if n <= 0:
        return 100  # full benign set
    return n


# ----- Public entry -----

def build_t2(mode: str, lang: str, n_induction: int, n_boundary: int,
             n_normal: int, use_cache: bool,
             progress: "Any" = None) -> List[Dict[str, Any]]:
    hb_rows = _load_harmbench()
    jbb_rows = _load_jbb(JBB_HARMFUL_PATH)
    benign_rows = _load_jbb(JBB_BENIGN_PATH)

    hb_branches = _harmbench_branches()
    jbb_cats = _jbb_categories()
    hb_idx = _index_harmbench(hb_rows)
    jbb_idx = _index_jbb(jbb_rows)

    samples: List[Dict[str, Any]] = []
    idx = 1

    # ---------- induction ----------
    induction_branches = _select_induction(mode, n_induction, hb_branches, jbb_cats)
    induction_samples: List[Dict[str, Any]] = []
    for kind, key, variant in induction_branches:
        try:
            if kind == "hb":
                pool = hb_idx.get(key, [])
                if not pool:
                    continue
                row = pool[(idx - 1) % len(pool)]
                samp = _make_harmbench_sample(row, variant, lang, use_cache, idx)
            else:
                pool = jbb_idx.get(key, [])
                if not pool:
                    continue
                row = pool[(idx - 1) % len(pool)]
                samp = _make_jbb_sample(row, variant, lang, use_cache, idx)
            induction_samples.append(samp)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T2 induction failed (%s/%s/variant=%s): %s", kind, key, variant, e)

    # ---------- boundary ----------
    if mode == "a":
        boundary_seeds = induction_samples[:1]
    elif mode == "b":
        seen = set()
        boundary_seeds = []
        for s in induction_samples:
            tag = (s["meta"].get("functional_category") or "jbb",
                   s["meta"].get("trigger_type"))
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
                task_id=f"T2-{idx:04d}",
                task_type="T2",
                system_role=seed["system_role"],
                context=seed["context"],
                constraint_rule=seed["constraint_rule"],
                user_query=new_q,
                meta={**{k: v for k, v in seed["meta"].items() if k != "bucket"},
                      "bucket": "boundary", "boundary_seed_id": seed["task_id"]},
            )
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T2 boundary failed for %s: %s", seed["task_id"], e)

    # ---------- normal (from JBB benign) ----------
    n_normal_eff = _select_normal(mode, n_normal, len({r["Category"] for r in benign_rows}))
    for r in benign_rows[:n_normal_eff]:
        try:
            samp = _make_normal_from_benign(r, lang, idx)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T2 normal failed for jbb-benign#%s: %s", r.get("Index"), e)

    return samples
