"""Big-model pipeline for SensorBench-Hard sessions: generate, execute the gold, check with a second model, filter.

Flow per bundle (code builds the bundle; models only write questions and solution code):
  1. GEN (DeepSeek-V4-Pro on Baseten) writes a 2-3 turn analyst session plus one Python solution per turn.
  2. Lint: ambiguity phrases, edge rules present, answer type known.
  3. Gold = executed generator solutions in the sandbox, chained through ``prev``. Margin rule for argmax turns.
  4. CHECK (GLM-5.4 on Nebius) gets only the question texts, the schema and head of the files, and the earlier
     answers as a transcript; it writes its own solutions. Its executed answers must agree with the gold per turn.
Money goes through llm_variants.common.Budget with llm_models prices; caps are enforced per provider.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field

from sensorbench.generator.llm_variants import common as C
from sensorbench.scripts import llm_models as M

from . import execute as X
from .bundles import Bundle, schema_text
from .kinds import GLOBAL_EDGE_RULES, Kind

GEN = ("baseten", "deepseek-ai/DeepSeek-V4-Pro-0813")
CHECK = ("nebius", "zai-org/GLM-5.4")
GEN_MAX_TOKENS = 16000
CHECK_MAX_TOKENS = 12000
HEDGE_RE = re.compile(r"\b(approximately|roughly|around|about|probably|maybe|perhaps|or so|i think|estimate)\b", re.I)
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)
MAX_TRIES = 5


class DropSession(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class HardBudget(C.Budget):
    """llm_variants Budget with per-provider prices from llm_models (the shared price table)."""

    def __init__(self, provider: str, max_usd: float):
        super().__init__(max_requests=10**9, max_usd=max_usd)
        self.provider = provider

    def add_usage(self, model: str, usage) -> float:
        tin = int(getattr(usage, "prompt_tokens", 0) or 0)
        tout = int(getattr(usage, "completion_tokens", 0) or 0)
        cached, reas = C.cached_tokens(usage), C.reasoning_tokens(usage)
        usd = M.cost_usd(self.provider, model, tin, tout, cached)
        with self.lock:
            self.prompt_tokens += tin
            self.completion_tokens += tout
            self.cached_tokens += cached
            self.reasoning_tokens += reas
            self.usd += usd
        return usd


class Pacer:
    """Minimum gap between requests to one provider (rpm = 0.75 x the measured or assumed limit)."""

    def __init__(self, rpm: float):
        self.gap = 60.0 / max(rpm, 1e-6)
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.gap
        if start > now:
            time.sleep(start - now)


@dataclass
class Caller:
    """One provider endpoint with its budget, pacer, and the rate-limit headers it returned."""
    provider: str
    model: str
    client: object
    budget: HardBudget
    pacer: Pacer
    headers: dict = field(default_factory=dict)
    calls: int = 0
    retries: int = 0

    def chat(self, messages: list[dict], max_tokens: int) -> tuple[str, object]:
        last = None
        for attempt in range(MAX_TRIES):
            self.pacer.wait()
            self.budget.take()
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.7)
            except Exception as e:  # openai.APIStatusError and connection errors
                status = getattr(e, "status_code", None)
                last = e
                if status is not None and status not in RETRY_STATUS:
                    raise
                self.retries += 1
                wait = float(getattr(getattr(e, "response", None), "headers", {}).get("retry-after", 0) or 0)
                time.sleep(max(wait, 2.0 * (2 ** attempt)))
                continue
            self.calls += 1
            for k, v in raw.headers.items():
                if k.lower().startswith("x-ratelimit") or k.lower() == "retry-after":
                    self.headers.setdefault(k.lower(), v)
            resp = raw.parse()
            usage = resp.usage
            self.budget.add_usage(self.model, usage)
            return resp.choices[0].message.content or "", usage
        raise DropSession("api_failed", repr(last)[:200])


# ------------------------------------------------------------------ prompts
GEN_SYSTEM = (
    "You write hard analyst sessions for a benchmark built on real sensor and energy data. Each session is a short "
    "conversation: a facility or energy engineer asks 2-3 questions on the same files, and each follow-up builds on "
    "the previous answer. Every answer must be exactly one value that a careful analyst could compute with code. "
    "You also write the reference Python solution for every turn. Output one JSON object and nothing else."
)

GEN_USER = """\
Bundle {bundle_id}: dataset {dataset} (license {license}). Files: {file_names}.
Schema and head of each file (the full files are NOT shown; your code will run on the full files):
{schema}

Data notes (facts about this export, not answers):
{notes}

Seed kind: {kind_id} {kind_name}.
Chained steps to use (adapt to the data and the session): {steps}
Typical failure this kind should catch: {fails}
Global edge rules that apply to every turn: {rules}

Difficulty {difficulty} of 3: {difficulty_text}
Write exactly {n_turns} turns. Make the business intent realistic (for example a baseline audit, a tariff or
peak-demand check, sensor QA before a report, a commissioning comparison) and vary it beyond the seed kind's wording.
Turn 1 must start from the raw files. Turns 2 and 3 must refer back to the previous answer ("that building",
"that station", "that episode") and depend on it.

Rules for every turn:
- The question is self-contained apart from the earlier answers, and states its own edge rules (missing values,
  duplicates, windows, time zone, units, rounding, ties). Exactly one correct answer must follow from the text.
- No hedging words (approximately, roughly, about, around, probably, estimate).
- If the question asks which, highest, lowest, most, least, largest or similar, the solution must also return
  "candidates": a list of [label, score] for every candidate, so the top-2 margin can be checked.
- answer_type is one of: int, float, str, timestamp (ISO text), list[str]. float answers say how many decimals.
- unit is the unit of the answer (for example "kWh", "%", "degC") or null.
- solution is Python 3 that defines solve(prev) and returns {{"value": ..., "candidates": ...}}. prev is the list
  of earlier answers: prev[0] is turn 1's value, prev[1] is turn 2's value. Read the files from the current
  directory by their exact names. Use only pandas, numpy and the standard library. Do not print anything.

Return one JSON object:
{{"title": str, "turns": [{{"question": str, "edge_rules": str, "answer_type": str, "unit": str|null,
  "solution": str}}]}}
"""

DIFF_TEXT = {
    1: "two chained steps, clean edge rules, one join at most.",
    2: "three or four chained steps; include a time-zone or window rule and at least one join or unit conversion.",
    3: "four to six chained steps across files; the messiness in the notes must be handled in the question's edge "
       "rules; the follow-ups must need the earlier answer.",
}

CHECK_SYSTEM = (
    "You are an independent analyst. You solve a multi-turn question session on CSV files by writing Python code. "
    "You do not see anyone else's code. Output only the code blocks requested."
)

CHECK_USER = """\
Files in the current directory: {file_names}.
Schema and head of each file (the full files are not shown):
{schema}

Session. Each turn's question includes its edge rules. The earlier turns' answers are already known and correct.
{transcript}

Write one Python code block per turn, in order, each starting with a comment line "# TURN k". Each block defines
solve(prev) and returns {{"value": ..., "candidates": ...}} where prev is the list of earlier answers (prev[0] is
turn 1's value). Use only pandas, numpy and the standard library. Read the files by their exact names and follow
every edge rule in the question text. Do not print anything.
"""


def generator_messages(bundle: Bundle, kind: Kind, n_turns: int) -> list[dict]:
    user = GEN_USER.format(
        bundle_id=bundle.bundle_id, dataset=bundle.dataset, license=bundle.license,
        file_names=", ".join(bundle.files), schema=schema_text(bundle.files),
        notes="\n".join(f"- {n}" for n in bundle.notes) or "- none",
        kind_id=kind.id, kind_name=kind.name, steps=kind.seed_steps, fails=kind.fails_because,
        rules=GLOBAL_EDGE_RULES, difficulty=bundle.difficulty, difficulty_text=DIFF_TEXT[bundle.difficulty],
        n_turns=n_turns)
    return [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": user}]


def checker_messages(bundle: Bundle, questions: list[str], gold_values: list) -> list[dict]:
    transcript = []
    for i, q in enumerate(questions, 1):
        transcript.append(f"Turn {i} question: {q}")
        if i <= len(gold_values):
            transcript.append(f"Turn {i} answer (correct): {json.dumps(gold_values[i - 1], default=str)}")
    user = CHECK_USER.format(file_names=", ".join(bundle.files), schema=schema_text(bundle.files),
                             transcript="\n".join(transcript))
    return [{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": user}]


# ------------------------------------------------------------------ parsing and lint
def parse_json_object(text: str) -> dict:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise DropSession("gen_parse", "no JSON object")
    try:
        return json.loads(s[i: j + 1])
    except json.JSONDecodeError as e:
        raise DropSession("gen_parse", str(e)[:120]) from e


def validate_session(obj: dict, n_min: int, n_max: int) -> list[dict]:
    turns = obj.get("turns")
    if not isinstance(turns, list) or not (n_min <= len(turns) <= n_max):
        raise DropSession("gen_schema", f"turns={len(turns) if isinstance(turns, list) else 'missing'}")
    out = []
    for t in turns:
        if not isinstance(t, dict) or not all(isinstance(t.get(k), str) and t.get(k).strip()
                                              for k in ("question", "edge_rules", "answer_type", "solution")):
            raise DropSession("gen_schema", "turn fields")
        if t["answer_type"] not in X.ANSWER_TYPES:
            raise DropSession("gen_schema", f"answer_type {t['answer_type']!r}")
        if "def solve" not in t["solution"]:
            raise DropSession("gen_schema", "solution has no solve()")
        if HEDGE_RE.search(t["question"]):
            raise DropSession("lint_hedge", HEDGE_RE.search(t["question"]).group(0))
        if t["answer_type"] == "float" and not re.search(r"decimal|round", t["edge_rules"], re.I):
            raise DropSession("lint_rounding", "float turn without rounding rule")
        if len(t["question"]) > 1500:
            raise DropSession("lint_length", str(len(t["question"])))
        unit = t.get("unit")
        question = f"{t['question'].strip()} Edge rules: {t['edge_rules'].strip()}"
        if len(question) > 1500:
            raise DropSession("lint_length", str(len(question)))
        out.append({"question": question, "answer_type": t["answer_type"],
                    "unit": unit if isinstance(unit, str) and unit else None, "solution": t["solution"]})
    return out


def parse_check_blocks(text: str, n: int) -> list[str]:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    by_turn = {}
    for b in blocks:
        m = re.search(r"#\s*TURN\s*(\d+)", b)
        if m:
            by_turn[int(m.group(1))] = b
    if sorted(by_turn) != list(range(1, n + 1)):
        if len(blocks) == n:
            return blocks
        raise DropSession("check_parse", f"{len(blocks)} blocks for {n} turns")
    return [by_turn[i] for i in range(1, n + 1)]


# ------------------------------------------------------------------ session flow
def execute_gold(bundle: Bundle, turns: list[dict], backend: str) -> list[X.Gold]:
    """Run the generator's solutions in order, chained through prev. Drops the session on any failure."""
    sess = X.open_session(bundle.files, backend)
    golds, prev = [], []
    try:
        for i, t in enumerate(turns, 1):
            try:
                raw = X.run_turn(sess, t["solution"], prev)
                g = X.normalize(raw, t["answer_type"], t["unit"])
            except X.ExecError as e:
                raise DropSession(f"gold_t{i}_{e.reason}", e.detail) from e
            if X.is_argmax_question(t["question"]) and g.margin is None:
                raise DropSession(f"gold_t{i}_margin_missing")
            if g.margin is not None and g.margin < X.MARGIN_MIN:
                raise DropSession(f"gold_t{i}_margin", f"{g.margin:.5f}")
            golds.append(g)
            prev.append(g.value)
    finally:
        sess.close()
    return golds


def check_session(bundle: Bundle, turns: list[dict], golds: list[X.Gold], caller: Caller, backend: str) -> tuple[list[str], list[bool]]:
    """Ask the checker for one solution per turn, run it, and return (solutions, per-turn agreement)."""
    text, _ = caller.chat(checker_messages(bundle, [t["question"] for t in turns], [g.value for g in golds]),
                          CHECK_MAX_TOKENS)
    sols = parse_check_blocks(text, len(turns))
    sess = X.open_session(bundle.files, backend)
    agree, prev = [], []
    try:
        for i, (sol, t, g) in enumerate(zip(sols, turns, golds), 1):
            try:
                raw = X.run_turn(sess, sol, prev)
                other = X.normalize(raw, t["answer_type"], t["unit"])
                agree.append(X.same_answer(g, other))
            except X.ExecError:
                agree.append(False)
            prev.append(g.value)
    finally:
        sess.close()
    return sols, agree


def process_session(bundle: Bundle, kind: Kind, n_turns: int, gen: Caller, chk: Caller, backend: str) -> dict:
    """One bundle -> one record with status kept | dropped (and the reason). Never raises on a bad session."""
    rec = {"bundle_id": bundle.bundle_id, "kind": kind.id, "difficulty": bundle.difficulty,
           "dataset": bundle.dataset, "pool": bundle.pool, "status": "dropped", "reason": None}
    try:
        text, _ = gen.chat(generator_messages(bundle, kind, n_turns), GEN_MAX_TOKENS)
        turns = validate_session(parse_json_object(text), 2, 3)
        golds = execute_gold(bundle, turns, backend)
        sols, agree = check_session(bundle, turns, golds, chk, backend)
    except DropSession as e:
        rec["reason"] = e.reason
        rec["detail"] = e.detail[:300]
        return rec
    rec["turn_agreement"] = agree
    if not all(agree):
        bad = agree.index(False) + 1
        rec["reason"] = f"disagree_t{bad}"
        rec["session_turns"] = [t | {"gold": g.as_answer(), "margin": g.margin}
                                for t, g in zip(turns, golds)]
        rec["solutions_check"] = sols
        return rec
    rec["status"] = "kept"
    rec["reason"] = "kept"
    rec["session_turns"] = [t | {"gold": g.as_answer(), "margin": g.margin} for t, g in zip(turns, golds)]
    rec["solutions_check"] = sols
    return rec
