"""Run a reference solution in the sandbox and turn its output into a gold answer.

Contract for a solution: ``def solve(prev):`` where ``prev`` is the list of the earlier turns' gold values, and it
returns ``{"value": ..., "candidates": [[label, score], ...]}`` (candidates only for argmax-type answers). Only the
CSV files of the bundle are visible to the code. The gold is the executed value, never a number written by a model.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from sensorbench import sandbox

MARK = "__HARD_RESULT__"
ANSWER_TYPES = ("int", "float", "str", "timestamp", "list[str]")
MARGIN_MIN = 0.01          # top-2 relative margin rule (design, global rules)
ARGMAX_RE = re.compile(r"\b(which|highest|lowest|most|least|largest|smallest|worst|best|maximum|minimum|max|min)\b", re.I)


class ExecError(Exception):
    """A solution failed to run or returned a non-gradable answer. `reason` is the drop label."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass
class Gold:
    value: object
    type: str
    unit: str | None
    tol: float
    margin: float | None       # relative top-2 margin when candidates were given

    def as_answer(self) -> dict:
        return {"value": self.value, "type": self.type, "unit": self.unit, "tol": self.tol}


def wrap(solution: str, prev: list) -> str:
    """Program run in the sandbox: prev values, the solution, then the single result line."""
    return (
        "import json as __j\n"
        f"prev = __j.loads({json.dumps(prev)!r})\n"
        + solution + "\n"
        "__r = solve(prev)\n"
        f"print({MARK!r} + __j.dumps(__r, default=str))\n"
    )


def parse_result(stdout: str) -> dict:
    line = next((ln for ln in reversed(stdout.splitlines()) if ln.startswith(MARK)), None)
    if line is None:
        raise ExecError("no_result", stdout[-200:])
    try:
        return json.loads(line[len(MARK):])
    except json.JSONDecodeError as e:
        raise ExecError("bad_json", str(e)) from e


def normalize(raw: dict, answer_type: str, unit: str | None) -> Gold:
    """Type-normalise the executed value and compute the candidate margin. Raises ExecError on anything ungradable."""
    if not isinstance(raw, dict) or "value" not in raw:
        raise ExecError("no_value_key")
    v = raw["value"]
    if answer_type not in ANSWER_TYPES:
        raise ExecError("bad_answer_type", answer_type)
    if answer_type in ("int", "float"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ExecError("non_numeric", repr(v)[:80])
        if answer_type == "int":
            if float(v) != int(v):
                raise ExecError("non_integer", repr(v))
            v = int(v)
            tol = 0
        else:
            v = round(float(v), 3)
            tol = max(1e-3, 1e-4 * abs(v))
    elif answer_type == "list[str]":
        if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
            raise ExecError("non_list", repr(v)[:80])
        v = sorted(v)
        tol = 0
    else:
        if not isinstance(v, str) or not v:
            raise ExecError("non_str", repr(v)[:80])
        tol = 0
    margin = None
    cands = raw.get("candidates")
    if cands is not None:
        margin = top2_margin(cands)
    return Gold(v, answer_type, unit, tol, margin)


def top2_margin(cands) -> float:
    """Relative margin between the two best scores: (s1 - s2) / |s1|. Ties or fewer than 2 candidates give 0."""
    try:
        scores = sorted((float(c[1]) for c in cands), reverse=True)
    except (TypeError, ValueError, IndexError) as e:
        raise ExecError("bad_candidates", str(e)) from e
    if len(scores) < 2:
        return 0.0
    s1, s2 = scores[0], scores[1]
    if s1 == 0:
        return 0.0
    return (s1 - s2) / abs(s1)


def run_turn(session, solution: str, prev: list, timeout: float = 20.0) -> dict:
    """Execute one turn in an open sandbox session. Returns the raw result dict or raises ExecError."""
    res = session.run(wrap(solution, prev), timeout=timeout)
    if res.timed_out:
        raise ExecError("timeout")
    if not res.ok:
        tail = (res.stderr or "").strip().splitlines()[-1:] or [""]
        raise ExecError("runtime_error", tail[0][:200])
    return parse_result(res.stdout)


def open_session(files: dict, backend: str = "auto"):
    """Sandbox session over the bundle files (bytes). `auto` tries the jailed backends first."""
    return sandbox.make_sandbox(backend).open_session({k: v.encode() for k, v in files.items()})


def is_argmax_question(text: str) -> bool:
    return bool(ARGMAX_RE.search(text))


def same_answer(a: Gold, b: Gold) -> bool:
    """Tolerance agreement the grader uses: exact for int/str/list, the float tolerance otherwise."""
    if a.type != b.type:
        return False
    if a.type == "float":
        return abs(float(a.value) - float(b.value)) <= max(a.tol, b.tol)
    return a.value == b.value
