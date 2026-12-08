"""Deterministic scorers for the general-skills bench. Pure Python, no network, unit-tested."""
import json
import re

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def norm_num(s: str) -> str:
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def last_number(text: str) -> str | None:
    """GSM8K extraction: number after 'Final answer' / '####' / boxed if present, else the last number in the text."""
    t = text.replace("$", "")
    for pat in (r"final answer[^\d\-]*(" + _NUM + ")", r"####\s*(" + _NUM + ")", r"\\boxed\{[^\d\-]*(" + _NUM + ")"):
        m = re.findall(pat, t, flags=re.I)
        if m:
            return norm_num(m[-1])
    m = re.findall(_NUM, t)
    return norm_num(m[-1]) if m else None


def gsm8k_gold(answer: str) -> str:
    return norm_num(answer.split("####")[-1].strip())


def mmlu_letter(text: str) -> str | None:
    """First standalone A-D in the reply (accepts 'B', 'B.', 'Answer: B', '(B)')."""
    t = re.sub(r"^\s*(the\s+)?(correct\s+)?answer\s*(is)?\s*:?\s*", "", text.strip(), flags=re.I)
    m = re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None


def _norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return float(s)
        except ValueError:
            return re.sub(r"\s+", " ", s)
    if isinstance(v, (list, tuple)):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_val(x) for k, x in v.items()}
    return v


def tool_call_ok(call_name: str, call_args, ground_truth: list) -> bool:
    """BFCL-style AST check of one call: name matches, every given arg is allowed, every non-optional arg is present.
    ground_truth is [{fn: {param: [allowed values...]}}]; '' among the allowed values marks the param optional."""
    (fn, params), = ground_truth[0].items()
    if call_name != fn or not isinstance(call_args, dict):
        return False
    for p, allowed in params.items():
        if p not in call_args:
            if "" in allowed:
                continue
            return False
        if _norm_val(call_args[p]) not in [_norm_val(a) for a in allowed]:
            return False
    return all(k in params for k in call_args)


def parse_args(raw):
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else None
    except (TypeError, ValueError):
        return None


BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def to_openai_schema(node):
    """Map BFCL type names ('dict', 'float', 'tuple') to JSON-schema ones, recursively."""
    if isinstance(node, dict):
        out = {k: to_openai_schema(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            out["type"] = BFCL_TYPES.get(out["type"], out["type"])
        return out
    if isinstance(node, list):
        return [to_openai_schema(x) for x in node]
    return node


def mmlu_pro_letter(text: str) -> str | None:
    """MMLU-Pro (options A-J): last 'Answer: X' / 'answer is (X)'; else a reply that is only a letter."""
    m = re.findall(r"answer\s*(?:is)?\s*[:：]?\s*\**\(?([A-J])\)?(?![A-Za-z])", text, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.fullmatch(r"\s*\(?([A-J])\)?[.\s]*", text)
    return m.group(1) if m else None
