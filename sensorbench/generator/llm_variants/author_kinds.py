"""Step 1 (author): DeepSeek-V4-Pro proposes ~60 NEW question kinds for sensor/meter/fleet time-series CSVs.

    uv run --offline --no-project --python 3.12 --with openai==3.63.0 python -m sensorbench.generator.llm_variants.author_kinds \
        --out data/new_types --max-usd 1.0

Writes data/new_types/kinds_raw.json: a JSON array of kind objects
    {kind_id, name, answer_type, unit, tol, tier, definition, question_template, example_question}
and logs the batch in runs/jobs.json + runs/spend.json. The 7 held-out type ids are passed to the author as a
forbidden list (ids only) so it avoids them; the full-text similarity judge runs later in judge_leakage.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.generator.llm_variants import common as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
GEN_TPL = ROOT / "sensorbench" / "generator" / "templates"

def _existing_ids() -> list[str]:
    ids = set()
    for m in ("anomaly.py", "joins.py", "resample.py", "rolling.py", "timezones.py"):
        ids.update(re.findall(r'Template\("([^"]+)"', (GEN_TPL / m).read_text()))
    for m in sorted((GEN_TPL / "llm").glob("*.py")):
        text = m.read_text()
        if 'ID = "' in text:
            ids.add(text.split('ID = "', 1)[1].split('"', 1)[0])
    return sorted(ids)


EXISTING_IDS = _existing_ids()
FORBIDDEN_IDS = ["anomaly.episode_count", "bins.dominant_decile_label", "joins.region_median",
                 "missing.interpolation_completeness_gain_asset", "quality.longest_sentinel_aware_gap",
                 "ratio.time_weighted_mean_ratio", "timezones.mixed_offset_nearest_join"]

AUTHOR_SYSTEM = (
    "You are a dataset designer for a time-series CSV question-answering benchmark. You propose NEW question kinds "
    "that are unambiguous, deterministic, and solvable with pandas/numpy in a handful of steps. You answer with JSON "
    "only."
)

AUTHOR_USER = """\
We train a small model on questions about sensor / meter / fleet / HVAC / EV / wind time-series CSV files. Each CSV has
an asset-id column, a timestamp column, one or more numeric metric columns, and some distractor columns (firmware,
battery_pct, site_code, quality, seq, ...). Rows may be in any order, timestamps are UTC (space- or T-separated, some
files use integer Unix epoch seconds), some cells are blank (missing) and some numeric columns use sentinel values like
-999 / -1 / -999.9 to mean "no reading". Some items split the readings across 2-3 CSV files with identical columns.

Our benchmark already has these 40 question types (do NOT propose anything equivalent to them, even reworded):
{existing}

These 7 further type ids are reserved/forbidden for this exercise (do NOT propose anything equivalent to them):
{forbidden}

Propose about {n} NEW question kinds that differ from all of the above. Variety of the underlying computation matters
more than anything else: pick diverse operations (aggregations, order statistics, change detection, reshaping,
comparisons across assets or time windows, counting, ranking, first/last, quantiles, differences, ratios of aggregates,
correlations of derived quantities, per-asset or per-group breakdowns, calendar/time-of-day bucketing, etc.).

Each kind must be a JSON object with exactly these keys:
- "kind_id": snake_case, e.g. "stats.iqr_asset" (unique)
- "name": short human label
- "answer_type": one of "int", "float", "str", "timestamp", "list[str]"
- "unit": the unit string the answer must carry (e.g. "kW", "hours", "%"), or null
- "tol": for answer_type "float", the absolute tolerance for grading, or null for the default (max(1e-3, 1e-4*|value|))
- "tier": "easy", "medium" or "hard"
- "definition": 3-8 sentences spelling out the EXACT computation and every edge-case rule: inclusive vs exclusive
  bounds, tie-breaking, how blank cells and sentinel values are treated, how duplicate (asset, timestamp) rows are
  collapsed (and which row wins), whether rows are sorted first, units and any conversion, rounding, and the exact
  output format (for "timestamp": ISO-8601 ending in Z; for "str": the exact string; for "list[str]": the list).
  The question must be unambiguous: two careful analysts must get the same answer.
- "question_template": the question text with placeholders. ONLY these placeholders are allowed:
  {{file}} (main readings file, backticked), {{files}} (all readings files, backticked, comma-separated),
  {{asset_col}}, {{ts_col}}, {{metric_col}}, {{metric_col2}} (a second metric column), {{cols}} (full column list of
  the main file), {{ts_desc}} (one sentence describing the timestamp format), {{asset}} (one concrete asset id from
  the file), {{n_rows}} (number of rows of the concatenated readings). Everything else in the text must be concrete:
  any threshold/window/parameter must be defined IN THE QUESTION relative to the data itself (e.g. "the median of
  `{{metric_col}}` over the whole file", "the last 25% of the time range", "the asset with the most rows") or be an
  absolute constant. Never leave a placeholder other than the allowed ones.
- "example_question": the question_template rendered for a concrete imaginary file (readings.csv, asset TRK-1, column
  load_kw, 500 rows) - for illustration only.

Rules: the answer must be computable from the readings file(s) alone with pandas/numpy (no external data); it must be
deterministic given the file; avoid yes/no questions; avoid questions whose answer is a huge list; prefer answers that
are a single number, string, timestamp, or short list. Do not use the words "significant" without a numeric definition.

Reply with a single JSON array of {n} kind objects, no markdown fences, no commentary.
"""


def call_author(client, model: str, budget: C.Budget, n: int, max_tokens: int = 24000, retries: int = 3) -> tuple[list[dict], dict]:
    usage = {"prompt": 0, "completion": 0, "usd": 0.0, "reasoning": 0}
    user = AUTHOR_USER.format(existing=", ".join(EXISTING_IDS), forbidden=", ".join(FORBIDDEN_IDS), n=n)
    messages = [{"role": "system", "content": AUTHOR_SYSTEM}, {"role": "user", "content": user}]
    last = None
    for attempt in range(retries + 1):
        budget.take()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, temperature=0.7, top_p=0.9,
                                                  max_tokens=max_tokens, timeout=600)
            usd = budget.add(model, resp.usage)
            usage["prompt"] += int(resp.usage.prompt_tokens or 0)
            usage["completion"] += int(resp.usage.completion_tokens or 0)
            usage["usd"] += usd
            usage["reasoning"] += C.reasoning_tokens(resp.usage)
            text = resp.choices[0].message.content or ""
            return parse_kinds(text), usage
        except C.BudgetExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    raise last  # type: ignore[misc]


def parse_kinds(text: str) -> list[dict]:
    """Parse the JSON array of kinds; tolerate markdown fences and a trailing commentary."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\[.*\]", t, re.DOTALL)
    if not m:
        raise ValueError("no JSON array in the reply")
    return json.loads(m.group(0))


def validate_kind(k: dict, seen: set[str]) -> list[str]:
    """Structural validation of one kind; returns problems (empty = ok)."""
    bad = []
    kid = str(k.get("kind_id", ""))
    if not C.KIND_ID_RE.match(kid) or kid in seen or "." not in kid:
        bad.append(f"kind_id {kid!r}")
    if k.get("answer_type") not in C.ANSWER_TYPES:
        bad.append(f"answer_type {k.get('answer_type')!r}")
    for key in ("definition", "question_template", "example_question", "name"):
        if not isinstance(k.get(key), str) or not k[key].strip():
            bad.append(f"missing {key}")
    tpl = str(k.get("question_template", ""))
    phs = set(re.findall(r"\{([a-z_0-9]+)\}", tpl))
    extra = phs - set(C.ALLOWED_PLACEHOLDERS)
    if extra:
        bad.append(f"placeholders {sorted(extra)}")
    if k.get("answer_type") == "float" and k.get("tol") is not None and not isinstance(k["tol"], (int, float)):
        bad.append("tol not numeric")
    return bad


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.NEW_TYPES))
    ap.add_argument("--n", type=int, default=60, help="number of kinds to request")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--max-requests", type=int, default=8)
    ap.add_argument("--job-id", default="newtypes_author")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = f"runs/new_types/author_{args.job_id}.log"
    C.log_job(args.job_id, f"llm_variants author: {args.model} proposes {args.n} new question kinds",
              "new-types-variety", f"{args.provider} API ({args.model})", args.max_usd, log_path)
    timer = C.Timer()
    C.load_env()
    left = C.check_spend_guard(args.provider, args.max_usd)
    print(f"[author] spend guard ok: planned ${args.max_usd:.2f}, ${left:.2f} left before the 80% limit", flush=True)
    client = C.make_client(args.provider)
    budget = C.Budget(args.max_requests, args.max_usd)
    kinds, usage = call_author(client, args.model, budget, args.n)
    seen, kept, rejected = set(), [], []
    for k in kinds:
        problems = validate_kind(k, seen)
        kid = str(k.get("kind_id", ""))
        seen.add(kid)
        if problems:
            rejected.append({"kind_id": kid, "reason": "; ".join(problems)})
            continue
        kept.append(k)
    payload = {"model": args.model, "provider": args.provider, "requested": args.n, "raw_count": len(kinds),
               "kept": len(kept), "structurally_rejected": rejected, "usage": usage, "kinds": kept}
    dest = out / "kinds_raw.json"
    dest.write_text(json.dumps(payload, indent=1))
    usd = budget.usd
    C.log_spend("Nebius Token Factory" if args.provider == "nebius" else args.provider, usd,
                f"llm_variants author {args.model}: proposed {args.n} kinds, {len(kept)} structurally valid [new_types]")
    C.mark_job_done(args.job_id, usd, timer.ran_min())
    print(json.dumps({"out": str(dest), "raw": len(kinds), "kept": len(kept), "rejected": len(rejected),
                      "usd": round(usd, 5), "prompt_tok": usage["prompt"], "completion_tok": usage["completion"],
                      "reasoning_tok": usage["reasoning"]}))
    return payload


if __name__ == "__main__":
    main()
