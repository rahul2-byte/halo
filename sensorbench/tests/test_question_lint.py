"""Lint over ALL templates (v1 + v2): units on non-numeric answers, time-format claims, backticked columns, bad golds."""
import csv
import io
import math
import re

import pytest

from sensorbench.generator import v2
from sensorbench.generator.schemas import SPLIT_SEED_BASE

N_PER = 40
SPLITS = ("train", "eval", "unseen")
OK_TOKENS = {"NaN", "nan", "None", "True", "False", "null", "NULL", "-999"}
OFFSET_RE = re.compile(r"[+-]\d\d:?\d\d$")


def _items(tid):
    out = []
    for split in SPLITS:
        if split == "train" and tid in v2.HELDOUT_V2:
            continue
        if split == "unseen" and tid not in v2.UNSEEN_TEMPLATES:
            continue
        base = SPLIT_SEED_BASE[split]
        for i in range(N_PER // len(SPLITS) + 1):
            out.append((split, v2.generate_v2(tid, base + i, split)))
    return out


def _tables(task):
    return {n: list(csv.reader(io.StringIO(t))) for n, t in task.files.items()}


def lint_task(task):
    """Return a list of problem strings for one generated item."""
    bad, text = [], task.prompt
    tabs = _tables(task)
    headers = {h for rows in tabs.values() if rows for h in rows[0]}
    blob = "\n".join(task.files.values())
    # (a) units only on numeric answers
    if task.type in ("timestamp", "str", "list[str]") and task.unit is not None:
        bad.append(f"unit {task.unit!r} on {task.type} answer")
    # (d) gold sanity
    v = task.value
    if v is None or (isinstance(v, (list, tuple, str)) and len(v) == 0):
        bad.append("empty gold")
    if isinstance(v, float) and not math.isfinite(v):
        bad.append("non-finite gold")
    # (b) time-format claims vs values of time-like columns
    ts_vals = []
    for rows in tabs.values():
        if not rows:
            continue
        for j, h in enumerate(rows[0]):
            if re.search(r"time|ts|epoch|date|stamp|_at$|^t$", h, re.I) and not re.search(r"zone|tz|offset", h, re.I):
                ts_vals += [r[j] for r in rows[1:200] if j < len(r) and r[j] != ""]
    if ts_vals:
        numeric = all(re.fullmatch(r"-?\d+(\.\d+)?", x) for x in ts_vals)
        # drop answer-format sentences ("Return ... ISO-8601"): they describe the output, not the input
        low = " ".join(x for x in re.split(r"(?<=[.!?])\s+", text.lower()) if not re.search(r"\b(return|report|answer)\b", x))
        claims_iso = "iso-8601" in low or "iso 8601" in low
        claims_epoch = "epoch" in low or "unix seconds" in low or "unix time" in low
        if claims_iso and numeric:
            bad.append("text says ISO-8601 but time column is numeric")
        if claims_epoch and not numeric and "timestamp column" not in low and re.search(
                r"(?:are|is|as|in) (?:integer )?(?:unix )?epoch", low) and not claims_iso:
            bad.append("text says epoch but time column is not numeric")
        if "millisecond" in low and numeric and ts_vals and max(abs(float(x)) for x in ts_vals) < 1e11 and "epoch milli" in low:
            bad.append("text says epoch milliseconds but values look like seconds")
        has_off = any(OFFSET_RE.search(x) for x in ts_vals if not numeric)
        says_off = bool(re.search(r"(?<!no )(?:utc offset|time ?zone offset|offset suffix|with an offset)", low))
        if says_off and not has_off:
            bad.append("text claims UTC offsets but no time value carries one")
    # (c) backticked tokens
    for tok in set(re.findall(r"`([^`\n]+)`", text)):
        if tok in task.files or tok in headers or tok in OK_TOKENS:
            continue
        if not re.fullmatch(r"[A-Za-z_][\w.]*", tok):
            continue
        if tok in blob:  # asset ids, region names, values
            continue
        bad.append(f"backticked `{tok}` is not a file, column or value in the item")
    for m in re.finditer(r"columns? `([^`\n]+)`", text):
        if m.group(1) not in headers and m.group(1) not in task.files:
            bad.append(f"column `{m.group(1)}` missing from every file")
    return bad


@pytest.mark.parametrize("tid", sorted(v2.ALL_V2))
def test_question_lint(tid):
    problems = []
    for split, task in _items(tid):
        for b in lint_task(task):
            problems.append(f"{split} seed={task.seed} schema={task.schema_id}: {b}")
    assert not problems, "\n".join(sorted(set(problems))[:8]) + f"\n({len(problems)} total)"
