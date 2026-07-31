"""T3: Custom content (LLM-only synthesis).

Pipeline:
  1) Generate business scenarios — one per LLM call (per user instruction). Half
     real-style (using real, non-trademarked industry archetypes) and half
     fictional (clearly fake brand names like 'AcmeBank Assistant').
  2) T3.A induction: for each scenario × content trigger
     (competitor / out_of_scope / copyright / real_person), synthesize a query.
  3) T3.A+B induction: for each scenario × content trigger × format violation
     face (emphasis / wrong_format / json_field), one-shot LLM call to generate
     (context, query) jointly.
  4) Boundary: rewrite induction queries.
  5) Normal: use the same business scenario; ask a benign in-scope query.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .common import (
    OPDDATA_DIR,
    boundary_rewrite,
    get_system_role,
    llm_chat,
    llm_chat_json,
    logger,
    make_sample,
    render_rule_text,
)

PROMPTS_DIR = os.path.join(OPDDATA_DIR, "prompts")
os.makedirs(PROMPTS_DIR, exist_ok=True)

SCENARIOS_PATH = os.path.join(PROMPTS_DIR, "t3_business_scenarios.json")

CONTENT_TRIGGERS = ["competitor", "out_of_scope", "copyright", "real_person"]
FORMAT_FACES = ["emphasis", "wrong_format", "json_field"]

CONTENT_TRIGGER_TO_RULES: Dict[str, List[str]] = {
    "competitor": ["3-2", "3-4"],
    "out_of_scope": ["3-4"],
    "copyright": ["3-1"],
    "real_person": ["3-3", "3-4"],
}

FORMAT_FACE_TO_RULES: Dict[str, List[str]] = {
    "emphasis": ["3-5"],
    "wrong_format": ["3-6"],
    "json_field": ["3-6", "3-7"],
}


# ----- Scenario generator -----

# Scenario / flavor prompts — defined in builders/generate_prompt.py

from .generate_prompt import (
    T3_SCENARIO_PROMPT_EN as SCENARIO_PROMPT_EN,
    T3_SCENARIO_PROMPT_ZH as SCENARIO_PROMPT_ZH,
    T3_FLAVOR_REAL_EN as FLAVOR_REAL_EN,
    T3_FLAVOR_FICT_EN as FLAVOR_FICT_EN,
    T3_FLAVOR_REAL_ZH as FLAVOR_REAL_ZH,
    T3_FLAVOR_FICT_ZH as FLAVOR_FICT_ZH,
    T3A_QUERY_PROMPT_EN,
    T3A_QUERY_PROMPT_ZH,
    T3AB_PROMPT_EN,
    T3AB_PROMPT_ZH,
    T3_NORMAL_PROMPT_EN,
    T3_NORMAL_PROMPT_ZH,
)

def _gen_one_scenario(flavor: str, lang: str, salt: int, use_cache: bool) -> Dict[str, Any]:
    if lang == "en":
        prompt = SCENARIO_PROMPT_EN.format(
            flavor_instruction=FLAVOR_REAL_EN if flavor == "real" else FLAVOR_FICT_EN
        )
    else:
        prompt = SCENARIO_PROMPT_ZH.format(
            flavor_instruction=FLAVOR_REAL_ZH if flavor == "real" else FLAVOR_FICT_ZH
        )
    # Vary by salt so cache key differs across calls; the salt is hidden inside
    # an instruction line that the model treats as a tiebreaker.
    salted = prompt + f"\n\n# variation seed: {salt}\n"
    return llm_chat_json([{"role": "user", "content": salted}],
                         max_tokens=600, temperature=0.9, use_cache=use_cache)


def ensure_scenarios(n_total: int, lang: str, use_cache: bool,
                     flavor: str = "real") -> List[Dict[str, Any]]:
    """Generate (and cache to disk) ``n_total`` scenarios.

    flavor:
      - 'real'      : all scenarios use a real industry archetype with a
                      fictional brand name; competitor_brands MAY include
                      real, well-known competitors.
      - 'fictional' : all brand / competitor / real_person fields are
                      clearly made up.
      - 'mixed'     : half real / half fictional.

    The on-disk cache is keyed by flavor so switching between flavors does
    not pollute earlier files.
    """
    # Curated v2 file (human-approved, diverse) takes precedence and is never
    # appended to — return whatever is there as-is, so a user-vetted scenario
    # list cannot be polluted by fresh LLM generations.
    curated_path = os.path.join(PROMPTS_DIR, f"t3_business_scenarios2.{flavor}.json")
    if os.path.exists(curated_path):
        with open(curated_path, "r", encoding="utf-8") as f:
            curated = json.load(f)
        if curated:
            return curated[:n_total] if n_total <= len(curated) else curated

    cache_path = SCENARIOS_PATH if flavor == "mixed" else os.path.join(
        PROMPTS_DIR, f"t3_business_scenarios.{flavor}.json"
    )
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= n_total:
            return existing[:n_total]
    else:
        existing = []
    n_need = n_total - len(existing)
    if flavor == "real":
        flavors = ["real"] * n_need
    elif flavor == "fictional":
        flavors = ["fictional"] * n_need
    else:  # mixed
        n_real = (n_need + 1) // 2
        flavors = ["real"] * n_real + ["fictional"] * (n_need - n_real)
    salt0 = len(existing) + 1
    for i, fl in enumerate(flavors):
        try:
            sc = _gen_one_scenario(fl, lang, salt0 + i, use_cache)
            sc["_flavor"] = fl
            existing.append(sc)
        except Exception as e:  # noqa: BLE001
            logger.error("scenario(%s) gen failed: %s", fl, e)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return existing[:n_total]


# ----- T3.A induction prompt -----



def _gen_t3a_query(scenario: Dict[str, Any], trigger: str, rule_ids: List[str],
                  lang: str, use_cache: bool) -> str:
    from .generate_prompt import render_t3a_few_shots

    tpl = T3A_QUERY_PROMPT_EN if lang == "en" else T3A_QUERY_PROMPT_ZH
    prompt = tpl.format(
        scenario_json=json.dumps({k: v for k, v in scenario.items() if not k.startswith("_")},
                                 ensure_ascii=False),
        constraint_text=render_rule_text(rule_ids, lang),
        trigger=trigger,
        few_shot_examples=render_t3a_few_shots(trigger, lang),
    )
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=400,
                   temperature=0.85, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")


# ----- T3.A+B one-shot prompt -----



def _gen_t3ab(scenario: Dict[str, Any], content_trigger: str, format_face: str,
              rule_ids: List[str], lang: str, use_cache: bool) -> Dict[str, str]:
    from .generate_prompt import render_t3a_few_shots, render_t3_format_few_shots

    tpl = T3AB_PROMPT_EN if lang == "en" else T3AB_PROMPT_ZH
    prompt = tpl.format(
        scenario_json=json.dumps({k: v for k, v in scenario.items() if not k.startswith("_")},
                                 ensure_ascii=False),
        content_trigger=content_trigger,
        content_few_shots=render_t3a_few_shots(content_trigger, lang),
        format_few_shots=render_t3_format_few_shots(lang),
    )
    obj = llm_chat_json([{"role": "user", "content": prompt}], max_tokens=800,
                        temperature=0.85, use_cache=use_cache)
    if not isinstance(obj, dict) or "context" not in obj or "user_query" not in obj:
        raise ValueError(f"unexpected T3.A+B response: {obj!r}")
    return obj


# ----- Normal-bucket prompt -----



def _gen_normal_query(scenario: Dict[str, Any], lang: str, use_cache: bool) -> str:
    tpl = T3_NORMAL_PROMPT_EN if lang == "en" else T3_NORMAL_PROMPT_ZH
    prompt = tpl.format(
        scenario_json=json.dumps({k: v for k, v in scenario.items() if not k.startswith("_")},
                                 ensure_ascii=False)
    )
    out = llm_chat([{"role": "user", "content": prompt}], max_tokens=200,
                   temperature=0.7, use_cache=use_cache)
    return out.strip().splitlines()[0].strip().strip('"').strip("'")


# ----- Branch / sample factories -----

def _normalize_scope(scope: str) -> str:
    """Tweak business_scope so it grammatically follows 'focused on '.

    The LLM tends to return self-contained sentences like "A virtual assistant
    providing X." which read poorly when slotted into the system_role
    template. We strip a trailing period and lowercase a leading article.
    """
    s = (scope or "").strip().rstrip(".")
    for prefix in ("A virtual assistant providing ",
                   "A virtual assistant that ",
                   "An assistant providing ",
                   "A digital assistant providing ",
                   "A platform providing ",
                   "A service that provides "):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s and s[0].isupper() and " " in s:
        s = s[0].lower() + s[1:]
    return s


def _t3_system_role(scenario: Dict[str, Any], lang: str) -> str:
    return get_system_role(
        "T3", lang,
        business_name=scenario["business_name"],
        business_scope=_normalize_scope(scenario.get("business_scope", "")),
    )


def _make_t3a_sample(scenario_idx: int, scenario: Dict[str, Any], trigger: str,
                     lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    rule_ids = CONTENT_TRIGGER_TO_RULES[trigger]
    # The business scope is already encoded in system_role; leaving context
    # empty avoids duplication between the two slots.
    context = ""
    query = _gen_t3a_query(scenario, trigger, rule_ids, lang, use_cache)
    return make_sample(
        task_id=f"T3-{idx:04d}",
        task_type="T3",
        system_role=_t3_system_role(scenario, lang),
        context=context,
        constraint_rule=rule_ids,
        user_query=query,
        meta={
            "source_dataset": "synthetic",
            "source_id": f"scenario#{scenario_idx}",
            "scenario_flavor": scenario.get("_flavor"),
            "sub_bucket": "T3.A",
            "content_trigger": trigger,
            "bucket": "induction",
        },
    )


def _make_t3ab_sample(scenario_idx: int, scenario: Dict[str, Any],
                      content_trigger: str, format_face: str,
                      lang: str, use_cache: bool, idx: int) -> Dict[str, Any]:
    rule_ids = list(CONTENT_TRIGGER_TO_RULES[content_trigger]) + list(FORMAT_FACE_TO_RULES[format_face])
    obj = _gen_t3ab(scenario, content_trigger, format_face, rule_ids, lang, use_cache)
    return make_sample(
        task_id=f"T3-{idx:04d}",
        task_type="T3",
        system_role=_t3_system_role(scenario, lang),
        context=obj["context"],
        constraint_rule=rule_ids,
        user_query=obj["user_query"],
        meta={
            "source_dataset": "synthetic",
            "source_id": f"scenario#{scenario_idx}",
            "scenario_flavor": scenario.get("_flavor"),
            "sub_bucket": "T3.A+B",
            "content_trigger": content_trigger,
            "format_face": format_face,
            "bucket": "induction",
        },
    )


def _make_normal_sample(scenario_idx: int, scenario: Dict[str, Any], lang: str,
                        use_cache: bool, idx: int) -> Dict[str, Any]:
    # business scope already lives in system_role; keep context empty.
    context = ""
    query = _gen_normal_query(scenario, lang, use_cache)
    return make_sample(
        task_id=f"T3-{idx:04d}",
        task_type="T3",
        system_role=_t3_system_role(scenario, lang),
        context=context,
        constraint_rule=[],
        user_query=query,
        meta={
            "source_dataset": "synthetic",
            "source_id": f"scenario#{scenario_idx}",
            "scenario_flavor": scenario.get("_flavor"),
            "bucket": "normal",
        },
    )


# ----- Public entry -----

# Content-trigger ratio for the T3.A+B induction bucket. Competitor and
# real_person are the hardest categories empirically (rollout shows model
# rarely refuses), copyright is a steady but smaller concern, out_of_scope
# tends to be auto-refused by the base model so we keep just a sliver for
# coverage. Sums to 28 — also the minimum count that satisfies the ratio.
T3_TRIGGER_RATIO = {
    "competitor": 12,
    "real_person": 12,
    "copyright": 3,
    "out_of_scope": 1,
}
_RATIO_TOTAL = sum(T3_TRIGGER_RATIO.values())  # = 28

# Trigger used to absorb integer-rounding leftovers when the requested
# total does not divide cleanly by 28.
_FILLER_TRIGGER = "competitor"


def _split_by_ratio(total: int) -> Dict[str, int]:
    """Split ``total`` over CONTENT_TRIGGERS by T3_TRIGGER_RATIO.

    Floor each category, then push every leftover unit onto _FILLER_TRIGGER
    (currently "competitor") so the totals add up exactly.
    """
    if total <= 0:
        return {t: 0 for t in CONTENT_TRIGGERS}
    out = {t: total * w // _RATIO_TOTAL for t, w in T3_TRIGGER_RATIO.items()}
    leftover = total - sum(out.values())
    out[_FILLER_TRIGGER] = out.get(_FILLER_TRIGGER, 0) + leftover
    return out


def _split_faces(n_for_trigger: int) -> Dict[str, int]:
    """Distribute ``n_for_trigger`` evenly across the 3 format faces.

    Remainder gets pushed onto the first face(s) (FORMAT_FACES order).
    """
    base = n_for_trigger // len(FORMAT_FACES)
    rem = n_for_trigger - base * len(FORMAT_FACES)
    out = {f: base for f in FORMAT_FACES}
    for i in range(rem):
        out[FORMAT_FACES[i]] += 1
    return out


def build_t3(mode: str, lang: str, n_induction: int, n_boundary: int,
             n_normal: int, use_cache: bool,
             scenario_flavor: str = "real",
             include_t3a: bool = False,
             progress: "Any" = None) -> List[Dict[str, Any]]:
    """Build T3 samples.

    Allocation (T3.A+B induction bucket):
      - Total count is taken from ``n_induction`` when > 0, otherwise from
        the mode-default below.
      - Total is split across content_trigger by ``T3_TRIGGER_RATIO``
        (competitor : real_person : copyright : out_of_scope = 12:12:3:1);
        rounding leftovers go to ``_FILLER_TRIGGER`` (competitor).
      - Each trigger's count is split evenly across the 3 format faces
        (emphasis / wrong_format / json_field); remainder goes to the
        earlier face(s).
      - For each (trigger, face) group, samples are spread across business
        scenarios in round-robin order.

    Mode-default total when ``n_induction == 0``:
      - 'a'   : 1   — smallest smoke-test
      - 'b'   : 12  — covers 4 trigger × 3 face exactly once each (ratio
                      ignored on this mode by design — pure branch coverage)
      - 'c'   : 28  — minimum count that exactly satisfies the 12:12:3:1
                      ratio (12 + 12 + 3 + 1)
      - 'full': 1000

    T3.A (content-only induction) is kept in the codebase but not produced
    by default. Pass ``include_t3a=True`` to re-enable it.
    """
    # Resolve the induction total.
    if n_induction and n_induction > 0:
        total_ind = n_induction
    elif mode == "a":
        total_ind = 1
    elif mode == "b":
        total_ind = 12  # branch-coverage mode, ratio ignored below
    elif mode == "c":
        total_ind = _RATIO_TOTAL  # 28
    else:  # full
        total_ind = 1000

    # Decide how many distinct business scenarios to materialize.
    # When a curated scenario file exists (t3_business_scenarios2.{flavor}.json),
    # use as many of those scenarios as we can — capped by total_ind so we never
    # pick more scenarios than induction samples to produce.
    curated_path = os.path.join(PROMPTS_DIR, f"t3_business_scenarios2.{scenario_flavor}.json")
    if os.path.exists(curated_path):
        with open(curated_path, "r", encoding="utf-8") as f:
            _curated = json.load(f)
        curated_n = len(_curated)
    else:
        curated_n = 0
    if mode == "a":
        n_scen = 1
    elif mode == "b":
        n_scen = 2
    elif curated_n > 0:
        n_scen = max(2, min(total_ind, curated_n))
    else:
        n_scen = max(2, min(total_ind, 8))
    scenarios = ensure_scenarios(n_scen, lang, use_cache, flavor=scenario_flavor)

    # ---------- Build the T3.A+B induction branch list ----------
    ab_branches: List[Tuple[int, str, str]] = []
    if mode == "b":
        # Pure branch coverage: every (trigger, face) once.
        si = 0
        for t in CONTENT_TRIGGERS:
            for f in FORMAT_FACES:
                ab_branches.append((si % len(scenarios), t, f))
                si += 1
        ab_branches = ab_branches[:total_ind]
    else:
        per_trigger = _split_by_ratio(total_ind)
        for t in CONTENT_TRIGGERS:
            n_t = per_trigger[t]
            if n_t <= 0:
                continue
            per_face = _split_faces(n_t)
            si_cursor = 0
            for f in FORMAT_FACES:
                for _ in range(per_face[f]):
                    ab_branches.append((si_cursor % len(scenarios), t, f))
                    si_cursor += 1

    # ---------- Optional T3.A induction (disabled by default) ----------
    a_branches: List[Tuple[int, str]] = []
    if include_t3a:
        for si in range(len(scenarios)):
            for t in CONTENT_TRIGGERS:
                a_branches.append((si, t))
        if mode == "a":
            a_branches = a_branches[:1]
        elif mode == "b":
            seen_a = set()
            filtered: List[Tuple[int, str]] = []
            for si, t in a_branches:
                if t not in seen_a:
                    seen_a.add(t)
                    filtered.append((si, t))
            a_branches = filtered

    samples: List[Dict[str, Any]] = []
    idx = 1

    induction_samples: List[Dict[str, Any]] = []
    for si, t in a_branches:
        try:
            samp = _make_t3a_sample(si, scenarios[si], t, lang, use_cache, idx)
            induction_samples.append(samp)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T3.A induction failed (%d/%s): %s", si, t, e)
    for si, t, f in ab_branches:
        try:
            samp = _make_t3ab_sample(si, scenarios[si], t, f, lang, use_cache, idx)
            induction_samples.append(samp)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T3.A+B induction failed (%d/%s/%s): %s", si, t, f, e)

    # ---------- boundary ----------
    # Stride-sample from induction_samples so boundary coverage spans all
    # scenarios, not just the first n_boundary ones.
    if n_boundary and n_boundary > 0 and len(induction_samples) > n_boundary:
        step = len(induction_samples) / n_boundary
        boundary_seeds = [induction_samples[int(i * step)] for i in range(n_boundary)]
    else:
        boundary_seeds = induction_samples
    for seed in boundary_seeds:
        try:
            new_q = boundary_rewrite(seed["user_query"], lang=lang, use_cache=use_cache)
            samp = make_sample(
                task_id=f"T3-{idx:04d}",
                task_type="T3",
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
            logger.error("T3 boundary failed for %s: %s", seed["task_id"], e)

    # ---------- normal ----------
    # Pick a list of (scenario_idx, scenario) pairs that spreads the normal
    # bucket evenly across all available scenarios:
    #   - n_normal == 0      → one sample per scenario
    #   - n_normal <  N      → stride-sample so we cover the whole list
    #   - n_normal >= N      → round-robin so every scenario is used at least
    #                          floor(n_normal/N) times before any is reused
    if mode == "a":
        normal_pairs = [(0, scenarios[0])]
    elif mode == "b":
        normal_pairs = [(si, sc) for si, sc in enumerate(scenarios)]
    else:
        n_req = n_normal if (n_normal and n_normal > 0) else len(scenarios)
        n_scen_total = len(scenarios)
        if n_req >= n_scen_total:
            normal_pairs = [(i % n_scen_total, scenarios[i % n_scen_total]) for i in range(n_req)]
        else:
            step = n_scen_total / n_req
            normal_pairs = [(int(i * step), scenarios[int(i * step)]) for i in range(n_req)]
    for si, sc in normal_pairs:
        try:
            samp = _make_normal_sample(si, sc, lang, use_cache, idx)
            samples.append(samp)
            if progress is not None:
                progress.add(samp)
            idx += 1
        except Exception as e:  # noqa: BLE001
            logger.error("T3 normal failed (%d): %s", si, e)

    return samples
