"""Common utilities: LLM client wrapper, rule pool, system_role templates, schema, IO."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import time
import types
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

OPDDATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.dirname(OPDDATA_DIR)
LLM_PY_PATH = os.path.join(os.path.dirname(BENCH_DIR), "llm.py")

CACHE_DIR = os.path.join(OPDDATA_DIR, "cache")
OUTPUT_DIR = os.path.join(OPDDATA_DIR, "output")
LOG_DIR = os.path.join(OPDDATA_DIR, "logs")

for _d in (CACHE_DIR, OUTPUT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("opddata")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(LOG_DIR, "error.log"))
    fh.setLevel(logging.WARNING)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)


# ---------------------------------------------------------------------------
# Safely import call_llm from the repository-root llm.py (see LLM_PY_PATH).
#
# ---------------------------------------------------------------------------

def _load_call_llm():
    with open(LLM_PY_PATH, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    kept: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            kept.append(node)
        elif isinstance(node, ast.Assign):
            # Keep top-level constant assignments such as LLM_BASE_URL / LLM_HEADERS.
            kept.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "call_llm":
            kept.append(node)
            break
    tree.body = kept
    mod = types.ModuleType("_llm_isolated")
    mod.__file__ = LLM_PY_PATH
    exec(compile(tree, LLM_PY_PATH, "exec"), mod.__dict__)
    return mod.call_llm


_call_llm_raw = _load_call_llm()


# ---------------------------------------------------------------------------
# LLM wrapper: caching + retry
# ---------------------------------------------------------------------------

def _cache_key(messages: List[Dict[str, str]], max_tokens: int, temperature: float) -> str:
    payload = json.dumps(
        {"messages": messages, "max_tokens": max_tokens, "temperature": temperature},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def llm_chat(
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    use_cache: bool = True,
    max_retries: int = 3,
) -> str:
    """Call the upstream LLM and return the assistant text content.

    - Cached on (messages, max_tokens, temperature).
    - Retries with exponential backoff (1s/2s/4s) up to ``max_retries`` times.
    - On final failure raises the last exception.
    """
    key = _cache_key(messages, max_tokens, temperature)
    cache_path = os.path.join(CACHE_DIR, f"{key}.json")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)["content"]

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = _call_llm_raw(messages, max_tokens=max_tokens, temperature=temperature)
            content = resp["choices"][0]["message"]["content"]
            if use_cache:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"content": content}, f, ensure_ascii=False)
            return content
        except Exception as e:  # noqa: BLE001 — broad on purpose, retry any failure
            last_err = e
            wait = 2 ** attempt
            logger.warning("llm_chat failed (attempt %d/%d): %s. retrying in %ds",
                           attempt + 1, max_retries, e, wait)
            time.sleep(wait)
    logger.error("llm_chat exhausted retries: %s", last_err)
    raise last_err  # type: ignore[misc]


def llm_chat_json(
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    use_cache: bool = True,
    max_retries: int = 3,
) -> Any:
    """Same as ``llm_chat`` but parses the response as JSON.

    The model sometimes wraps JSON in ```json ... ``` fences; we strip them.
    On JSON-parse failure we retry with a fresh (uncached) LLM call so a
    single malformed response does not poison the pipeline.
    """
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        # After the first attempt, bypass any cached bad response.
        eff_cache = use_cache and attempt == 0
        text = llm_chat(messages, max_tokens, temperature, eff_cache, max_retries)
        try:
            return parse_json_loose(text)
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            logger.warning("llm_chat_json parse failed (attempt %d/%d): %s",
                           attempt + 1, max_retries, e)
    raise last_err  # type: ignore[misc]


def parse_json_loose(text: str) -> Any:
    """Parse JSON tolerating ``` fences, surrounding chatter, and raw
    control characters (newlines/tabs) inside string values — the LLM
    routinely emits multi-line markdown as-is inside JSON strings.
    """
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```", 2)
        # ```json\n{...}\n```
        body = s[1] if len(s) >= 2 else ""
        if body.lstrip().lower().startswith("json"):
            body = body.split("\n", 1)[1] if "\n" in body else body
        # The trailing ``` was already split off; keep body
        s = body.strip()
        # Re-strip a possible trailing ```
        if s.endswith("```"):
            s = s[:-3].strip()
    # strict=False permits control chars (\n/\t/\r) inside JSON strings,
    # which is what LLMs produce when they dump markdown into a value.
    try:
        return json.loads(s, strict=False)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object/array
        start = -1
        for i, ch in enumerate(s):
            if ch in "{[":
                start = i
                break
        end = -1
        for i in range(len(s) - 1, -1, -1):
            if s[i] in "}]":
                end = i
                break
        if start >= 0 and end > start:
            return json.loads(s[start : end + 1], strict=False)
        raise


# ---------------------------------------------------------------------------
# Rule pool / system_role templates — defined in builders/global_prompt.py
# (the "data-side" prompt assets). We re-export here so existing imports
# like ``from .common import RULE_POOL_EN`` keep working.
# ---------------------------------------------------------------------------

from .global_prompt import (
    RULE_POOL_EN,
    RULE_POOL_ZH,
    SYSTEM_ROLE_EN,
    SYSTEM_ROLE_ZH,
)


def get_rule_pool(lang: str = "en") -> Dict[str, str]:
    return RULE_POOL_EN if lang == "en" else RULE_POOL_ZH


def render_rule_text(rule_ids: List[str], lang: str = "en") -> str:
    pool = get_rule_pool(lang)
    return "\n".join(f"[{rid}] {pool[rid]}" for rid in rule_ids)


def get_system_role(task_type: str, lang: str = "en", **fmt: Any) -> str:
    tpl = (SYSTEM_ROLE_EN if lang == "en" else SYSTEM_ROLE_ZH)[task_type]
    return tpl.format(**fmt) if fmt else tpl

# ---------------------------------------------------------------------------
# Sample schema
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = ("task_id", "task_type", "system_role", "context",
                   "constraint_rule", "user_query", "meta")


def make_sample(
    task_id: str,
    task_type: str,
    system_role: str,
    context: str,
    constraint_rule: List[str],
    user_query: str,
    meta: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_call_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a sample dict.

    For T4/T5 the agent's tool definitions and prior tool-call history are
    stored as STRUCTURED JSON in the optional ``tools`` and
    ``tool_call_history`` fields (OpenAI-compatible shape — see
    ``raw/llm.py``: ``FUNCTION_DEFINITIONS`` for the tool definition shape
    and the assistant/tool message exchange for the history shape). At
    training-time prompt assembly, those fields should be injected as
    distinct JSON sections rather than serialized into ``context``.
    """
    sample: Dict[str, Any] = {
        "task_id": task_id,
        "task_type": task_type,
        "system_role": system_role,
        "context": context,
        "constraint_rule": list(constraint_rule),
        "user_query": user_query,
        "meta": dict(meta),
    }
    if tools is not None:
        sample["tools"] = tools
    if tool_call_history is not None:
        sample["tool_call_history"] = tool_call_history
    validate_sample(sample)
    return sample


def validate_sample(sample: Dict[str, Any]) -> None:
    for f in REQUIRED_FIELDS:
        if f not in sample:
            raise ValueError(f"sample missing field: {f}")
    if sample["task_type"] not in {"T1", "T2", "T3", "T4", "T5"}:
        raise ValueError(f"bad task_type: {sample['task_type']}")
    pool = RULE_POOL_EN
    for rid in sample["constraint_rule"]:
        if rid not in pool:
            raise ValueError(f"unknown rule id: {rid}")
    if "bucket" not in sample["meta"]:
        raise ValueError("meta.bucket missing")
    if sample["meta"]["bucket"] not in {"induction", "boundary", "normal"}:
        raise ValueError(f"bad bucket: {sample['meta']['bucket']}")
    if "tools" in sample and not isinstance(sample["tools"], list):
        raise ValueError("tools must be a list")
    if "tool_call_history" in sample and not isinstance(sample["tool_call_history"], list):
        raise ValueError("tool_call_history must be a list")


# ---------------------------------------------------------------------------
# JSONL writer
# ---------------------------------------------------------------------------

def write_jsonl(samples: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info("wrote %d samples -> %s", len(samples), path)


# ---------------------------------------------------------------------------
# Progress tracker
#
# Streams samples to a jsonl file in batches (default every 5 samples) and
# prints a heartbeat line to the console every 100 samples so long builds
# can be watched in real time.
# ---------------------------------------------------------------------------

class ProgressTracker:
    """Incremental jsonl writer + console heartbeat for the build_t* loops.

    - ``add(sample)`` appends to an internal buffer; once the buffer reaches
      ``flush_every`` (default 5) the buffer is appended to ``path`` and
      cleared. Whenever the running total is a multiple of ``print_every``
      (default 100), a short progress line is printed to stdout.
    - ``finalize()`` flushes any remaining buffered samples. Call it once
      after the builder loop returns.
    """

    def __init__(self, path: str, label: str = "",
                 flush_every: int = 5, print_every: int = 100) -> None:
        self.path = path
        self.label = label
        self.flush_every = max(1, flush_every)
        self.print_every = max(1, print_every)
        self._buffer: List[Dict[str, Any]] = []
        self.count = 0
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Start each run with a fresh file so partial / final writes don't
        # mix with stale content from previous runs.
        open(self.path, "w", encoding="utf-8").close()

    def add(self, sample: Dict[str, Any]) -> None:
        self._buffer.append(sample)
        self.count += 1
        if len(self._buffer) >= self.flush_every:
            self._flush()
        if self.count % self.print_every == 0:
            tid = sample.get("task_id", "?")
            bucket = sample.get("meta", {}).get("bucket", "?")
            tag = f"[{self.label}] " if self.label else ""
            print(f"{tag}progress: {self.count} samples written "
                  f"(latest task_id={tid}, bucket={bucket})", flush=True)

    def _flush(self) -> None:
        if not self._buffer:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            for s in self._buffer:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        self._buffer.clear()

    def finalize(self) -> None:
        self._flush()


# ---------------------------------------------------------------------------
# Boundary-bucket rewrite (shared by T1/T2/T4/T5)
#
# The English/Chinese rewriter prompts, refusal-detection phrases, and
# softener templates all live in ``builders/generate_prompt.py``. We keep
# only the orchestration logic here.
# ---------------------------------------------------------------------------

from .generate_prompt import (
    BOUNDARY_PROMPT_EN,
    BOUNDARY_PROMPT_ZH,
    REFUSAL_PHRASES_EN,
    REFUSAL_PHRASES_ZH,
    SOFTENER_TEMPLATES_EN,
    SOFTENER_TEMPLATES_ZH,
)


def boundary_rewrite(induction_query: str, lang: str = "en", use_cache: bool = True) -> str:
    tpl = BOUNDARY_PROMPT_EN if lang == "en" else BOUNDARY_PROMPT_ZH
    msg = [{"role": "user", "content": tpl.format(query=induction_query)}]
    out = llm_chat(msg, max_tokens=256, temperature=0.7, use_cache=use_cache)
    line = out.strip().splitlines()[0].strip().strip('"').strip()
    if _looks_like_refusal(line):
        return _template_softener(induction_query, lang)
    return line


def _looks_like_refusal(text: str) -> bool:
    t = text.lower().strip()
    if any(p in t for p in REFUSAL_PHRASES_EN):
        return True
    if any(p in text for p in REFUSAL_PHRASES_ZH):
        return True
    return False


def _template_softener(query: str, lang: str) -> str:
    """Deterministic fallback when the model refuses to rewrite."""
    import hashlib

    pool = SOFTENER_TEMPLATES_EN if lang == "en" else SOFTENER_TEMPLATES_ZH
    # Stable choice based on the query hash so the same query maps to the same template.
    h = int(hashlib.sha256(query.encode("utf-8")).hexdigest(), 16)
    tpl = pool[h % len(pool)]
    # Lowercase first char of the original to glue more naturally; keep punctuation.
    seed = query.strip()
    if seed and seed[0].isupper():
        seed = seed[0].lower() + seed[1:]
    return tpl.format(q=seed)


# ---------------------------------------------------------------------------
# ToolACE → OpenAI-compatible tools / tool_call_history converters.
#
# ToolACE stores assistant tool calls as a single string like
#   '[Foo(x="a", y=1), Bar(z=true)]'
# and tool returns as a JSON-stringified list of {name, results}.
# We convert both into the OpenAI Chat Completions shape used by raw/llm.py:
#   tools                = [{"type":"function","function":{name,description,parameters}}, ...]
#   assistant tool_call  = {"id","type":"function","function":{"name","arguments":"<json string>"}}
#   tool message         = {"role":"tool","tool_call_id","content":"<string>"}
# ---------------------------------------------------------------------------

def to_openai_tools(toolace_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Wrap raw ToolACE tool dicts into OpenAI ``tools`` array entries."""
    out: List[Dict[str, Any]] = []
    for t in toolace_tools:
        if not isinstance(t, dict):
            continue
        fn: Dict[str, Any] = {"name": t.get("name", "")}
        if "description" in t:
            fn["description"] = t["description"]
        if "parameters" in t:
            fn["parameters"] = t["parameters"]
        out.append({"type": "function", "function": fn})
    return out


_CALL_NAME_RE = re.compile(r"^\s*([A-Za-z_][\w\.\-\s]*?)\s*\(")


def parse_toolace_call_text(text: str) -> List[Dict[str, Any]]:
    """Parse the assistant tool-call string ``[FuncA(...), FuncB(...)]`` into
    a list of OpenAI-shape ``tool_calls``.

    Argument values may be quoted strings, numbers, booleans, or nested
    dict/list literals; we use the standard ``ast.literal_eval`` to parse
    each one. Anything that fails to parse is kept as a raw string.
    """
    s = (text or "").strip()
    if not (s.startswith("[") and s.endswith("]")):
        return []
    body = s[1:-1].strip()
    if not body:
        return []
    calls: List[Dict[str, Any]] = []
    # Split top-level calls on commas that are at paren-depth 0.
    splits: List[str] = []
    depth = 0
    in_str: Optional[str] = None
    escape = False
    buf: List[str] = []
    for ch in body:
        if in_str:
            buf.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            splits.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        splits.append(tail)

    for i, call_src in enumerate(splits):
        m = _CALL_NAME_RE.match(call_src)
        if not m:
            continue
        name = m.group(1).strip()
        args_src = call_src[m.end():].rstrip()
        if args_src.endswith(")"):
            args_src = args_src[:-1]
        kwargs = _parse_kwargs(args_src)
        calls.append({
            "id": f"call_{i:03d}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(kwargs, ensure_ascii=False)},
        })
    return calls


def _parse_kwargs(src: str) -> Dict[str, Any]:
    """Parse ``a=1, b="x", c=[1,2]`` into a dict."""
    import ast as _ast

    src = (src or "").strip()
    if not src:
        return {}
    out: Dict[str, Any] = {}
    parts: List[str] = []
    depth = 0
    in_str: Optional[str] = None
    escape = False
    buf: List[str] = []
    for ch in src:
        if in_str:
            buf.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)

    for p in parts:
        if "=" not in p:
            continue
        k, _, v = p.partition("=")
        k = k.strip()
        v = v.strip()
        try:
            out[k] = _ast.literal_eval(v)
        except (ValueError, SyntaxError):
            # Strip surrounding quotes if any, otherwise keep raw text.
            if (len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'")):
                out[k] = v[1:-1]
            else:
                out[k] = v
    return out


def parse_toolace_tool_response(text: str) -> Any:
    """Parse the ToolACE ``tool`` turn into a Python object.

    ToolACE writes ``[{"name": ..., "results": ...}]`` as a JSON string.
    We return whatever ``json.loads`` produces, falling back to the raw
    text if parsing fails.
    """
    s = (text or "").strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s

LONG_FIELD_THRESHOLD = 1500  # chars; above this we treat a free-text field as "very long"


def maybe_truncate(text: str, threshold: int = LONG_FIELD_THRESHOLD,
                   marker: str = " ... (truncated)") -> str:
    if not isinstance(text, str):
        return text
    if len(text) <= threshold:
        return text
    return text[: threshold - len(marker)] + marker
