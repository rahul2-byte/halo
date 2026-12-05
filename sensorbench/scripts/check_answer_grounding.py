"""Deterministic check that every SFT row's FINAL_ANSWER value actually appears in an earlier tool output.

White Circle (the LLM policy judge) cannot reliably tell whether the final answer value is grounded in the
trace's tool outputs (a positive control with FINAL_ANSWER 987654.321 present in no tool output was NOT
flagged), so this is checked in code instead.

Input: a jsonl of SFT rows (default data/final_mix/sft_final_t16.jsonl plus its val file). Replay rows
(template is null) are skipped. For each row the final answer is parsed with sensorbench.grader.parse_final_answer
from the last assistant message, all tool-message contents are collected and their trailing
``[tool calls left: N]`` reminder lines stripped (same REMINDER_RE as build_sft_mix.py), and the row counts as
grounded when the answer value can be found in the tool outputs:

  * numbers: any number token in the tool outputs within the grader's tolerance of the value (int: exact,
    134 == 134.0; float: tol = max(1e-3, 1e-4*|v|) as in grader.grade), or a relative tolerance of 1e-6,
    or equal to a printed number rounded to the answer's decimal places;
  * strings / dates / timestamps / labels: case-insensitive substring match, plus timestamp format variants
    ("2014-04-14" inside "2014-04-14 00:00:00+00:00", "T" vs space, trailing "Z" vs "+00:00", tz-aware equality
    to the second), plus a date shown as separate year / month / day columns (groupby row "2013 3 26 ...",
    "(2013, 3, 26)");
  * lists / dicts: every element must be grounded.

Outputs (under --out-dir, default data/answer_grounding):
  * report.md          - grounded vs ungrounded counts per source (inferred like wc_audit.py) and per template,
                         plus 15 ungrounded examples with the final answer and the last 2 tool outputs (truncated);
  * ungrounded_ids.txt - one "id<TAB>row_sha" line per ungrounded row, to be fed to build_sft_mix.py
                         --drop-rows so only that specific path is dropped. row_sha = sha256 of
                         json.dumps(row["prompt"], sort_keys=True), first 16 hex chars (build_sft_mix.row_sha).

Nothing is dropped here; the report only. Local code and data only: no network, no paid APIs.

    uv run --offline --no-project --python 3.12 python sensorbench/scripts/check_answer_grounding.py
    uv run --offline --no-project --python 3.12 python sensorbench/scripts/check_answer_grounding.py \
        --input data/final_mix/sft_final_t16.jsonl --out-dir data/answer_grounding
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench.grader import parse_final_answer  # noqa: E402
from sensorbench.scripts.build_sft_mix import REMINDER_RE, row_sha  # noqa: E402
from sensorbench.scripts.wc_audit import infer_source  # noqa: E402

DEFAULT_INPUTS = [ROOT / "data/final_mix/sft_final_t16.jsonl", ROOT / "data/final_mix/val_final_t16.jsonl"]
DEFAULT_OUT_DIR = ROOT / "data/answer_grounding"
N_EXAMPLES = 15
SNIPPET_CHARS = 600

REMINDER_LINE_RE = re.compile(r"\[tool calls left: \d+\](?:[^\n]*)?")
# number tokens: thousands separators allowed; not glued to a word char or a dot on the left (skips V61, 1.2.3)
NUM_RE = re.compile(r"(?<![\w.])([-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)")
TS_TOKEN_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")


def strip_reminders(content: Any) -> str:
    """Tool-message content without the trailing ``[tool calls left: N]`` reminder line(s) (REMINDER_RE as in
    build_sft_mix.convert, plus any reminder-looking line, so a reminder can never create a match)."""
    if not isinstance(content, str):
        return "" if content is None else str(content)
    out = REMINDER_RE.sub("", content)
    return "\n".join(l for l in out.split("\n") if not REMINDER_LINE_RE.fullmatch(l.strip()))


def number_tokens(text: str) -> list[float]:
    out = []
    for m in NUM_RE.finditer(text):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return out


def decimals_of(v: float) -> int:
    """Decimal places of the answer's JSON rendering (0 for ints and scientific notation)."""
    s = str(v)
    if "e" in s.lower() or "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def number_grounded(v: int | float, toks: list[float]) -> bool:
    """A tool-output number within the grader's tolerance of ``v`` (int: exact, 134 == 134.0; float:
    tol = max(1e-3, 1e-4*|v|) like grader.grade), or within a relative 1e-6, or equal to a printed number
    rounded to the answer's decimal places."""
    fv = float(v)
    is_int = isinstance(v, int) and not isinstance(v, bool)
    d = decimals_of(v)
    for t in toks:
        if is_int and float(t).is_integer() and int(t) == int(v):
            return True
        if isinstance(v, float) and abs(t - fv) <= max(1e-3, 1e-4 * abs(fv)) + 1e-9:
            return True
        if abs(t - fv) <= 1e-6 * max(1.0, abs(fv)):
            return True
        if d and round(t, d) == fv:
            return True
    return False


def _parse_dt(s: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        return None
    return dt


def _to_sec(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0)


def _ts_variants(s: str) -> set[str]:
    """Case-folded variants of a string with timestamp separators normalised: 'T' between digits -> space,
    trailing 'Z' / '+00:00' removed."""
    out = {s.casefold()}
    v = re.sub(r"(?<=\d)[Tt](?=\d)", " ", s)
    v = re.sub(r"(?:[Zz]|[+-]00:00)\s*$", "", v)
    out.add(v.casefold())
    return out


DATE_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
DATE_SEP = r"[\s,/\-'\"()\[\]]+"


def date_as_columns(v: str, blob: str) -> bool:
    """A plain date answer "YYYY-MM-DD" shown by the tool as separate year / month / day values: a groupby table
    row ``2013 3     26   24  182.95``, a tuple / index ``Name: (2013, 3, 26)``, or ``2013-3-26`` (month and day
    with or without leading zeros)."""
    m = DATE_RE.fullmatch(v.strip())
    if not m:
        return False
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    pat = rf"(?<!\d){y}{DATE_SEP}0?{mo}{DATE_SEP}0?{d}(?!\d)"
    return re.search(pat, blob) is not None


def string_grounded(v: str, blob: str) -> bool:
    """Case-insensitive substring match of ``v`` in the tool outputs, plus timestamp format variants
    (date inside a full timestamp, 'T' vs space, 'Z' vs '+00:00', tz-aware equality to the second)."""
    needles = _ts_variants(v.strip())
    for hay in _ts_variants(blob):
        if any(n in hay for n in needles):
            return True
    if date_as_columns(v, blob):
        return True
    vd = _parse_dt(v)
    if vd is not None:
        vs = _to_sec(vd)
        for m in TS_TOKEN_RE.finditer(blob):
            d = _parse_dt(m.group(0))
            if d is not None and _to_sec(d) == vs:
                return True
    return False


def value_grounded(value: Any, blob: str, toks: list[float]) -> bool:
    """Is the final-answer value found in the (reminder-stripped) tool outputs? Lists/dicts: every element."""
    if isinstance(value, bool):
        return str(value).lower() in blob.casefold()
    if isinstance(value, (int, float)):
        return number_grounded(value, toks)
    if isinstance(value, str):
        return string_grounded(value, blob)
    if isinstance(value, list):
        return all(value_grounded(x, blob, toks) for x in value)
    if isinstance(value, dict):
        return all(value_grounded(x, blob, toks) for x in value.values())
    return False  # null and anything else: not grounded in any tool output


def check_row(row: dict) -> dict:
    """One row -> {grounded, parsed, tool_texts, sha}: final answer from the last assistant message, tool
    contents with reminder lines stripped."""
    prompt = row.get("prompt") or []
    last_assistant = next((m for m in reversed(prompt) if m.get("role") == "assistant"), None)
    parsed = parse_final_answer(last_assistant.get("content")) if last_assistant else None
    tool_texts = [strip_reminders(m.get("content")) for m in prompt if m.get("role") == "tool"]
    blob = "\n".join(t for t in tool_texts if t)
    toks = number_tokens(blob)
    grounded = parsed is not None and value_grounded(parsed["value"], blob, toks)
    return {"grounded": grounded, "parsed": parsed, "tool_texts": tool_texts, "sha": row_sha(row.get("prompt"))}


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def run(inputs: list[Path], out_dir: Path, n_examples: int = N_EXAMPLES, snippet: int = SNIPPET_CHARS) -> dict:
    per_source: Counter = Counter()          # (source, "grounded"/"ungrounded")
    per_template: Counter = Counter()        # (template, "grounded"/"ungrounded")
    per_input: Counter = Counter()
    ungrounded: list[dict] = []
    n_rows = 0
    for p in inputs:
        for row in load_rows(p):
            if row.get("template") is None:
                continue  # replay rows are not checked
            n_rows += 1
            res = check_row(row)
            src, tpl = infer_source(row), row.get("template")
            state = "grounded" if res["grounded"] else "ungrounded"
            per_source[(src, state)] += 1
            per_template[(str(tpl), state)] += 1
            per_input[(str(p), state)] += 1
            if not res["grounded"]:
                ungrounded.append({"id": row.get("id"), "sha": res["sha"], "source": src, "template": tpl,
                                   "input": str(p), "parsed": res["parsed"],
                                   "tool_texts": res["tool_texts"]})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ungrounded_ids.txt").write_text(
        "".join(f"{u['id']}\t{u['sha']}\n" for u in ungrounded))
    lines = ["# Answer grounding audit", "",
             "Deterministic check that each row's FINAL_ANSWER value appears in an earlier tool output",
             "(reminder lines `[tool calls left: N]` stripped). Replay rows (template null) are skipped.", "",
             f"Inputs: {', '.join(str(p) for p in inputs)}", "",
             f"Rows checked (non-replay): {n_rows}, grounded: {n_rows - len(ungrounded)}, "
             f"ungrounded: {len(ungrounded)} ({(len(ungrounded) / n_rows * 100 if n_rows else 0):.2f}%)", "",
             "## Per input", "", "| input | rows | grounded | ungrounded | ungrounded % |", "|---|---|---|---|---|"]
    for p in sorted({k[0] for k in per_input}):
        g, u = per_input[(p, "grounded")], per_input[(p, "ungrounded")]
        lines.append(f"| {p} | {g + u} | {g} | {u} | {u / (g + u) * 100 if g + u else 0:.2f}% |")
    lines += ["", "## Per source", "", "| source | rows | grounded | ungrounded | ungrounded % |", "|---|---|---|---|---|"]
    for src in sorted({k[0] for k in per_source}):
        g, u = per_source[(src, "grounded")], per_source[(src, "ungrounded")]
        lines.append(f"| {src} | {g + u} | {g} | {u} | {u / (g + u) * 100 if g + u else 0:.2f}% |")
    lines += ["", "## Per template (all templates, sorted by ungrounded count)", "",
              "| template | rows | grounded | ungrounded | ungrounded % |", "|---|---|---|---|---|"]
    for (tpl, state) in sorted(per_template, key=lambda k: (-per_template[(k[0], "ungrounded")], k[0])):
        if state != "ungrounded":
            continue
        tpl = str(tpl)
        g, u = per_template[(tpl, "grounded")], per_template[(tpl, "ungrounded")]
        lines.append(f"| {tpl} | {g + u} | {g} | {u} | {u / (g + u) * 100 if g + u else 0:.2f}% |")
    lines += ["", f"## {min(n_examples, len(ungrounded))} ungrounded examples", ""]
    for u in ungrounded[:n_examples]:
        ans = json.dumps(u["parsed"], ensure_ascii=False) if u["parsed"] is not None else "<no parseable FINAL_ANSWER>"
        lines += [f"### {u['id']} (source {u['source']}, template {u['template']}, sha {u['sha']})", "",
                  f"final answer: `{ans}`", "", "last tool outputs:", ""]
        for t in u["tool_texts"][-2:]:
            snippet_txt = t if len(t) <= snippet else t[:snippet] + f"... [{len(t) - snippet} chars truncated]"
            lines += ["```", snippet_txt, "```", ""]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    summary = {"inputs": [str(p) for p in inputs], "rows": n_rows, "grounded": n_rows - len(ungrounded),
               "ungrounded": len(ungrounded),
               "ungrounded_rate": round(len(ungrounded) / n_rows, 6) if n_rows else 0.0,
               "per_source": {s: {"rows": per_source[(s, "grounded")] + per_source[(s, "ungrounded")],
                                  "grounded": per_source[(s, "grounded")], "ungrounded": per_source[(s, "ungrounded")]}
                              for s in sorted({k[0] for k in per_source})},
               "out_dir": str(out_dir)}
    return summary


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", action="append", default=None, metavar="JSONL",
                    help=f"SFT jsonl to check (repeatable; default: {' '.join(str(p) for p in DEFAULT_INPUTS)})")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="report.md and ungrounded_ids.txt are written here")
    ap.add_argument("--examples", type=int, default=N_EXAMPLES, help="ungrounded examples in report.md")
    ap.add_argument("--snippet", type=int, default=SNIPPET_CHARS, help="chars per tool output in the examples")
    args = ap.parse_args(argv)
    inputs = [Path(p) for p in (args.input or [str(p) for p in DEFAULT_INPUTS])]
    summary = run(inputs, Path(args.out_dir), n_examples=args.examples, snippet=args.snippet)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
