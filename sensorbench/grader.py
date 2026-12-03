"""Parse and grade the model's FINAL_ANSWER line. Pure Python, no Halo imports."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any

_FINAL_RE = re.compile(r"^FINAL_ANSWER:\s*(\{.*\})\s*$")

_UNIT_ALIASES = {
    "°c": "c", "c": "c", "degc": "c", "celsius": "c", "degreec": "c", "degreescelsius": "c",
    "°f": "f", "f": "f", "degf": "f", "fahrenheit": "f",
    "k": "k", "kelvin": "k",
    "kwh": "kwh", "kw·h": "kwh", "kw-h": "kwh", "kwhr": "kwh",
    "mwh": "mwh", "wh": "wh",
    "kw": "kw", "kilowatt": "kw", "kilowatts": "kw",
    "w": "w", "watt": "w", "watts": "w", "mw": "mw",
    "%": "%", "pct": "%", "percent": "%", "percentage": "%",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "m/s": "m/s", "mps": "m/s",
    "m3/h": "m3/h", "m³/h": "m3/h", "m^3/h": "m3/h", "m3/hr": "m3/h", "m³/hr": "m3/h",
    "mm/s": "mm/s", "mm/sec": "mm/s", "mms": "mm/s",
    "bar": "bar", "kpa": "kpa", "pa": "pa", "psi": "psi", "hpa": "hpa",
    "v": "v", "volt": "v", "volts": "v", "a": "a", "amp": "a", "amps": "a",
    "l/min": "l/min", "lpm": "l/min", "m3": "m3", "m³": "m3",
    "count": "count", "counts": "count", "rows": "count", "events": "count",
}


def parse_final_answer(text: str | None) -> dict | None:
    """Exactly one ``FINAL_ANSWER: {...}`` line in ``text``; JSON object with a ``value`` key. Else None."""
    if not isinstance(text, str):
        return None
    matches = [m for m in (_FINAL_RE.match(line.rstrip("\r")) for line in text.split("\n")) if m]
    if len(matches) != 1:
        return None
    try:
        obj = json.loads(matches[0].group(1))
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or "value" not in obj:
        return None
    return {"value": obj["value"], "unit": obj.get("unit")}


def format_ok(text: str | None) -> bool:
    return parse_final_answer(text) is not None


def normalize_unit(unit: Any) -> str | None:
    if unit is None:
        return None
    u = str(unit).strip().casefold().replace(" ", "").replace("·", "")
    if u == "":
        return None
    return _UNIT_ALIASES.get(u, _UNIT_ALIASES.get(str(unit).strip().casefold(), u))


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x: Any) -> bool:
    return _is_num(x) and math.isfinite(x)


def _parse_ts(x: Any) -> datetime | None:
    if not isinstance(x, str):
        return None
    try:
        dt = datetime.fromisoformat(x.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0)


def _norm_str(x: Any) -> str | None:
    return x.strip().casefold() if isinstance(x, str) else None


def grade(parsed: dict | None, answer: dict | None) -> float:
    """1.0 if ``parsed`` matches ``answer`` (type-aware), else 0.0."""
    if parsed is None or not isinstance(answer, dict) or "value" not in answer:
        return 0.0
    gt, typ = answer["value"], answer.get("type")
    got = parsed.get("value")

    gu, pu = normalize_unit(answer.get("unit")), normalize_unit(parsed.get("unit"))
    if gu is not None and pu is not None and gu != pu:
        return 0.0

    if typ == "int":
        if _is_num(got) and _finite(got) and float(got) == int(got) and int(got) == int(gt):
            return 1.0
        return 0.0
    if typ == "float":
        if not _finite(got):
            return 0.0
        tol = answer.get("tol")
        if not _is_num(tol):
            tol = max(1e-3, 1e-4 * abs(gt))
        return 1.0 if abs(float(got) - float(gt)) <= tol + 1e-9 else 0.0
    if typ == "str":
        g, p = _norm_str(gt), _norm_str(got)
        return 1.0 if p is not None and p == g else 0.0
    if typ == "timestamp":
        g, p = _parse_ts(gt), _parse_ts(got)
        return 1.0 if g is not None and p is not None and g == p else 0.0
    if typ == "list[str]":
        if not isinstance(got, list) or not all(isinstance(i, str) for i in got):
            return 0.0
        return 1.0 if {i.strip().casefold() for i in got} == {i.strip().casefold() for i in gt} else 0.0
    return 0.0


def grade_text(text: str | None, answer: dict | None) -> float:
    return grade(parse_final_answer(text), answer)


def episode_stats(messages: list[dict]) -> dict[str, int]:
    """Counts of tool calls and tool errors (tool messages starting with ``Error:``) in a message list."""
    calls = sum(len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant")
    errors = sum(1 for m in messages if m.get("role") == "tool" and str(m.get("content", "")).startswith("Error:"))
    return {"n_tool_calls": calls, "n_errors": errors}
