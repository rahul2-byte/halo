"""Template expansion: LLMs PROPOSE, code VERIFIES. No answer is ever trusted from an LLM.

Stages (resumable; state lives in runs/template_expansion/):
  specs      Mistral-large (easy, medium) + DeepSeek on Nebius (hard) propose new question types per family
  schemas    Mistral-large proposes new domain schemas; validated by construction + smoke generation
  code       codestral / mistral-large write candidate template modules (build + pandas reference + stdlib alt)
  verify     static checks, determinism, non-degeneracy, leakage, second oracle, then an independent DeepSeek solver
  accept     copy accepted candidates into generator/templates/llm/
  paraphrase mistral-small writes style variants per prompt skeleton; programmatic fidelity checks
  build      v2 splits into data/sensorbench/v2/
  report     runs/template_expansion.md
Caps: --cap-mistral / --cap-nebius, default $4.5 each, counting all logged spend (conservative list prices), concurrency <= 4, every call is logged.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sensorbench.scripts.llm_models import PROVIDERS, cached_tokens, cost_usd, parse_model  # noqa: E402
WHITE = ROOT.parent
WORK = WHITE / "runs" / "template_expansion"
CAND = WORK / "candidates"
REJ = WORK / "rejected"
for d in (WORK, CAND, REJ):
    d.mkdir(parents=True, exist_ok=True)

DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MISTRAL_LARGE, CODESTRAL, MISTRAL_SMALL = "mistral-large-latest", "codestral-latest", "mistral-small-latest"
CAP = {"mistral": 4.5, "nebius": 4.5, "openrouter": 3.0}
TOKENS = {"code": 7000}  # base max_tokens for code-writing calls (code, repair); doubled once on a length stop
REASONING_EFFORT: list = []  # [low|medium|high] when --reasoning-effort is given
MODEL_OVERRIDE: dict = {}  # stage -> "provider:model" from the CLI; empty means the built-in defaults

FAMILIES = {
    "quality": "Data-quality diagnostics: duplicate timestamps/rows, gaps and longest outages, stuck (flat-lined) sensors, "
               "out-of-range or physically impossible values, sentinel codes, out-of-order timestamps.",
    "missing": "Missing-data handling: runs of missing values, forward-fill with a limit, time-based linear interpolation, "
               "effect of a fill strategy on a statistic, completeness percentage per window.",
    "events": "Event and threshold-crossing durations: time-weighted time above/below a limit, uptime/downtime fraction, "
              "number and longest duration of excursions, hysteresis crossings, time to first breach.",
    "peaks": "Peaks and rate of change: maximum ramp rate between consecutive readings, timestamp of the peak, local-peak "
             "counts with minimum spacing/prominence, largest rise within a time window.",
    "fleet": "Fleet-wide groupby rankings: top-k assets by a statistic, percentile of per-asset means, asset with the "
             "largest spread, rankings after joining the asset registry (region) with explicit tie-breaking.",
    "units": "Unit conversion and derived quantities: energy (kWh) from power, flow totals (m3) from flow rates, mixed-unit "
             "columns to normalise (W vs kW, F vs C, Pa vs kPa), load factor, apparent power / power factor from V and A.",
    "profiles": "Daily/weekly profiles and seasonality: mean by hour-of-day in a given local time zone, peak hour, "
                "weekday-vs-weekend difference, day with the highest total, night-to-day ratio.",
    "correlation": "Correlation and lag between two sensors of the same asset: Pearson correlation on a common grid, lag "
                   "that maximises cross-correlation, regression slope, aligned difference, co-occurring excursions.",
}
TIERS = ("easy", "medium", "hard")

# --------------------------------------------------------------------------------------------------------------
# LLM access + spend tracking
# --------------------------------------------------------------------------------------------------------------


class CapReached(Exception):
    pass


_lock = threading.Lock()


def load_env():
    p = ROOT / ".env"
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def logged_spend() -> dict:
    """USD recomputed from every call ever logged in calls.jsonl (survives a lost or reset spend.json)."""
    out = {p: 0.0 for p in PROVIDERS}
    f = WORK / "calls.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            out[c["provider"]] = out.get(c["provider"], 0.0) + cost_usd(c["provider"], c["model"], c["in"], c["out"], c.get("cached", 0))
    return out


def spend_state() -> dict:
    f = WORK / "spend.json"
    base = {p: {"calls": 0, "in": 0, "out": 0, "usd": 0.0} for p in PROVIDERS}
    if f.exists():
        base.update(json.loads(f.read_text()))
    for prov, usd in logged_spend().items():
        base[prov]["usd"] = max(base[prov]["usd"], round(usd, 5))
    return base


def add_spend(provider: str, model: str, tin: int, tout: int, tag: str = "", cached: int = 0):
    with _lock:
        s = spend_state()
        s[provider]["calls"] += 1
        s[provider]["in"] += tin
        s[provider]["out"] += tout
        s[provider]["usd"] = round(s[provider]["usd"] + cost_usd(provider, model, tin, tout, cached), 5)
        (WORK / "spend.json").write_text(json.dumps(s, indent=1))
        with open(WORK / "calls.jsonl", "a") as f:
            f.write(json.dumps({"t": int(time.time()), "provider": provider, "model": model, "in": tin, "out": tout,
                                "cached": cached, "tag": tag}) + "\n")


def over_cap(provider: str) -> bool:
    return spend_state()[provider]["usd"] >= CAP[provider]


_clients: dict = {}


def pick_model(default: str, stage: str | None = None) -> tuple[str, str]:
    """(provider, model) for a stage: the CLI override for `stage` if set, else `default` (bare or provider:model)."""
    return parse_model(MODEL_OVERRIDE.get(stage) or default)


def model_for(stage: str, default: str) -> str:
    return MODEL_OVERRIDE.get(stage) or default


def chat(model: str, messages: list, *, json_mode=False, max_tokens=6000, temperature=0.3, tag="") -> str:
    from openai import OpenAI
    provider, model = pick_model(model)
    if over_cap(provider):
        raise CapReached(provider)
    if provider not in _clients:
        load_env()
        _clients[provider] = OpenAI(base_url=PROVIDERS[provider]["url"], api_key=os.environ[PROVIDERS[provider]["key"]],
                                    max_retries=4)
    kw = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, timeout=240)
    if provider == "mistral" and model == MISTRAL_LARGE:  # reasoning model: keep thinking short, leave headroom for it
        kw["extra_body"] = {"reasoning_effort": "low"}
        kw["max_tokens"] = max_tokens + 3000
    elif provider == "mistral" and model == MISTRAL_SMALL:
        kw["extra_body"] = {"reasoning_effort": "none"}
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    if REASONING_EFFORT:
        eff = REASONING_EFFORT[0]
        kw["extra_body"] = {**kw.get("extra_body", {}), **({"reasoning": {"effort": eff}} if provider == "openrouter"
                                                           else {"reasoning_effort": eff})}
    last, grown = None, False
    for attempt in range(3):
        try:
            r = _clients[provider].chat.completions.create(**kw)
            u = r.usage
            add_spend(provider, model, u.prompt_tokens or 0, u.completion_tokens or 0, tag, cached_tokens(u))
            txt = r.choices[0].message.content or ""
            if isinstance(txt, list):  # Mistral may return content chunks
                txt = "".join(c.get("text", "") for c in txt if isinstance(c, dict) and c.get("type") == "text")
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            if (getattr(r.choices[0], "finish_reason", None) == "length" or not txt) and not grown:
                grown = True  # reasoning (or a long answer) used the whole budget: retry once with twice as much
                kw["max_tokens"] *= 2
                continue
            return txt
        except Exception as exc:  # noqa: BLE001
            last = exc
            if getattr(exc, "status_code", None) in (401, 403):
                raise
            if getattr(exc, "status_code", None) == 400 and "reasoning" in str(exc).lower() and "extra_body" in kw:
                kw.pop("extra_body")  # provider does not accept the reasoning option: go on without it
                continue
            time.sleep(3 * (attempt + 1))
    raise last  # type: ignore[misc]


def code_error(code: str) -> str | None:
    if not code.strip():
        return "empty reply"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"unparseable: {exc.msg}"
    return None


def write_code(path: Path, code: str) -> bool:
    """Write a candidate module only when it is non-empty and parses; otherwise leave any existing file alone."""
    err = code_error(code)
    if err:
        print("not writing", path.name, "-", err)
    else:
        path.write_text(code)
    return err is None


def code_block(txt: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", txt, flags=re.S)
    return max(m, key=len) if m else txt


def json_obj(txt: str):
    m = re.search(r"\{.*\}", txt, flags=re.S)
    return json.loads(m.group(0) if m else txt)


# --------------------------------------------------------------------------------------------------------------
# Stage: specs
# --------------------------------------------------------------------------------------------------------------
SPEC_SYS = ("You design question types for SensorBench, a benchmark where an analyst answers ONE precise question about "
            "sensor/meter/fleet CSV files by writing pandas code. Every answer must be a single verifiable value "
            "(int, float, str, ISO-8601 UTC timestamp, or list of strings). Questions must be unambiguous: state units, "
            "that timestamps are UTC, tie-breaking, inclusive/exclusive bounds and missing-value handling explicitly.")


def existing_template_lines(specs: dict) -> list:
    """`id: one-line description` for every v1 template and every v2 spec/candidate already known."""
    lines = {}
    try:
        from sensorbench.generator.templates import ALL_TEMPLATES
        for tid, t in ALL_TEMPLATES.items():
            doc = (inspect.getdoc(t.build) or "").splitlines()
            lines[tid] = doc[0] if doc else f"{t.family} {t.tier} ({t.atype})"
    except Exception:  # noqa: BLE001
        pass
    for s in specs.values():
        lines[f"{s.get('family')}.{s.get('name')}"] = str(s.get("title") or s.get("concept", ""))[:110]
    for path in sorted(CAND.glob("*.py")):
        fam, _, name = path.stem.partition("_")
        lines.setdefault(f"{fam}.{name}", "candidate module")
    return [f"{k}: {v}" for k, v in sorted(lines.items())]


def more_families_prompt(k: int, existing: list) -> str:
    return (f"Existing families (do not reuse their topics): {', '.join(FAMILIES)}.\n"
            f"ALL existing templates (id: description). Every new question type must be clearly DIFFERENT from all of them:\n"
            + "\n".join(existing) + f"\n\nPropose exactly {k} NEW question types, each in a NEW family (snake_case family name "
            f"not in the list above; several types may share a new family) and mixing tiers (easy, medium, hard). Return JSON "
            f"{{\"specs\": [{{\"family\": snake_case, \"family_description\": one line, \"tier\": easy|medium|hard, "
            f"\"name\": snake_case_identifier, \"title\": str, \"concept\": 2-4 sentences describing data (columns, noise to "
            f"inject, how many assets) and the exact computation, \"answer_type\": int|float|str|timestamp|list[str], "
            f"\"unit\": str or null, \"rules\": [explicit rules the question text must state], \"parameters\": [what the "
            f"sampler randomises]}}]}}")


def parse_new_specs(obj, existing_ids: set, proposer: str, rejected: list | None = None) -> dict:
    """Validated new specs keyed `family.tier.name`; invalid or duplicate-id entries are dropped (reason appended to `rejected`)."""
    out = {}
    snake = re.compile(r"^[a-z][a-z0-9_]*$")
    rejected = rejected if rejected is not None else []
    items = obj if isinstance(obj, list) else next((v for v in (obj or {}).values() if isinstance(v, list)), [])
    for s in items:
        if not isinstance(s, dict):
            rejected.append(f"not an object: {str(s)[:60]}")
            continue
        fam, name, tier = s.get("family"), s.get("name"), s.get("tier")
        who = f"{fam}.{name}"
        if not (isinstance(fam, str) and isinstance(name, str) and snake.match(fam) and snake.match(name)):
            rejected.append(f"{who}: family/name not snake_case")
            continue
        if tier not in TIERS or fam in FAMILIES or who in existing_ids:
            rejected.append(f"{who}: " + ("bad tier" if tier not in TIERS else "family already exists" if fam in FAMILIES else "id exists"))
            continue
        if not s.get("concept") or s.get("answer_type") not in ("int", "float", "str", "timestamp", "list[str]"):
            rejected.append(f"{who}: missing concept or bad answer_type {s.get('answer_type')!r}")
            continue
        existing_ids.add(f"{fam}.{name}")
        out[f"{fam}.{tier}.{name}"] = {**s, "proposer": proposer}
    return out


def stage_more_families(a, out: dict):
    """Ask for a.more_families NEW question types and append them to `out` (existing specs untouched)."""
    model = model_for("spec", MISTRAL_LARGE)
    existing = existing_template_lines(out)
    ids = {line.split(":", 1)[0] for line in existing}
    txt = chat(model, [{"role": "system", "content": SPEC_SYS},
                       {"role": "user", "content": more_families_prompt(a.more_families, existing)}],
               json_mode=True, max_tokens=900 * a.more_families, temperature=0.9, tag="specs:more")
    (WORK / "specs_more_raw.txt").write_text(txt)
    rejected: list = []
    try:
        new = parse_new_specs(json_obj(txt), ids, model, rejected)
    except json.JSONDecodeError as exc:
        rejected.append(f"reply is not JSON: {exc}")
        new = {}
    for why in rejected:
        print("rejected:", why)
    out.update({k: v for k, v in new.items() if k not in out})
    (WORK / "specs.json").write_text(json.dumps(out, indent=1))
    print(f"added {len(new)} new specs (asked {a.more_families}): {sorted(new)}")


def stage_specs(a):
    load_env()
    out = json.loads((WORK / "specs.json").read_text()) if (WORK / "specs.json").exists() else {}
    if a.more_families:
        stage_more_families(a, out)
        return
    for fam, desc in FAMILIES.items():
        for tier, model in (("easy", model_for("spec", MISTRAL_LARGE)), ("medium", model_for("spec", MISTRAL_LARGE)),
                            ("hard", model_for("spec", DEEPSEEK))):
            key = f"{fam}.{tier}"
            if key in out:
                continue
            existing = "rolling window mean/std/crossover, bucket mean, dedupe+ffill, trapezoid energy, sentinel threshold " \
                       "counts, episode counts, robust z-score, region median, maintenance-window anti-join, calibration " \
                       "asof join, local-date counts, DST elapsed time, mixed-offset nearest join"
            user = (f"Family: {fam}\nTopic: {desc}\nTier: {tier} (easy = one or two pandas steps; medium = several steps and "
                    f"one trap; hard = multi-step with a subtle trap such as time weighting, irregular sampling, ties, "
                    f"duplicates or sentinels).\nAlready covered elsewhere (do not repeat): {existing}.\n"
                    f"Propose ONE new question type. Return JSON: {{\"name\": snake_case_identifier, \"title\": str, "
                    f"\"concept\": 2-4 sentences describing data (columns, noise to inject, how many assets) and the "
                    f"exact computation, \"answer_type\": int|float|str|timestamp|list[str], \"unit\": str or null, "
                    f"\"rules\": [explicit tie-break/rounding/bounds/missing-data rules the question text must state], "
                    f"\"parameters\": [what the sampler randomises]}}")
            try:
                txt = chat(model, [{"role": "system", "content": SPEC_SYS}, {"role": "user", "content": user}],
                           json_mode=(pick_model(model)[1] != DEEPSEEK), max_tokens=(6000 if pick_model(model)[1] == DEEPSEEK else 1500), temperature=0.8, tag=f"spec:{key}")
                spec = json_obj(txt)
                spec.update(family=fam, tier=tier, proposer=model)
                out[key] = spec
            except CapReached:
                raise
            except Exception as exc:  # noqa: BLE001
                print("spec failed", key, repr(exc)[:200])
            (WORK / "specs.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} specs")


# --------------------------------------------------------------------------------------------------------------
# Stage: schemas
# --------------------------------------------------------------------------------------------------------------
def schema_prompt() -> str:
    from sensorbench.generator import schemas as S
    src = inspect.getsource(S.Schema)
    ex = "\n".join(l for l in inspect.getsource(S).splitlines() if "Schema(\"fleet_v2\"" in l or "Schema(\"cold_v5\"" in l)
    ex = inspect.getsource(S).split("SCHEMAS: dict")[1].split("# ---- held out")[0][:2600]
    return (f"Write 5 new SensorBench domain schemas as Python code. A schema is an instance of this dataclass (already "
            f"imported as `Schema`):\n\n{src}\nDISTRACTORS keys available: {sorted(S.DISTRACTORS)}\nTS formats: space, iso_z, iso, epoch.\n"
            f"Existing examples (style reference only):\n{ex}\n\n"
            "Domains (one each, in this order): wind turbines (id `wind_v6`), water treatment plant (`water_v7`), EV charging "
            "stations (`ev_v8`), cold-chain refrigerated trucks (`trucks_v9`), server racks / data centre (`rack_v10`).\n"
            "Rules: realistic column names and units for the domain (metrics: 3-4 (column, unit) pairs; each name ends with "
            "an obvious unit suffix like existing ones; units may be new, e.g. m/s, bar, NTU, pH, deg, L/min, Mbps); `power` = two "
            "columns for the same quantity with units kW and W; ts/asset/gain/maint name tuples must be distinct from each "
            "other and from metric names; 3-5 `regions` values; `files` must have exactly the roles readings, assets, "
            "maintenance, calibrations, events with distinct csv names; use 3 different ts_fmt values across the 5 schemas "
            "(incl. at least one iso_z and one epoch); distractors only from the list above.\n"
            "Also output `UNIT_RANGE_NEW`: a dict giving (low, high) typical base levels for every NEW unit you used (units not "
            "already in: C V kW kPa A % rpm m3/h mm/s).\n"
            "Return ONLY one python code block that defines `PROPOSED = [Schema(...), ...]` and `UNIT_RANGE_NEW = {...}`. "
            "No other imports.")


def validate_schema_code(code: str):
    from sensorbench.generator import schemas as S
    ns = {"Schema": S.Schema}
    exec(compile(code, "<schemas>", "exec"), ns)  # code is reviewed below via construction + attribute checks
    sch, ur = ns["PROPOSED"], ns["UNIT_RANGE_NEW"]
    problems = []
    for s in sch:
        if s.ts_fmt not in S.TS_FORMATS:
            problems.append(f"{s.id}: bad ts_fmt")
        if set(s.files) != {"readings", "assets", "maintenance", "calibrations", "events"}:
            problems.append(f"{s.id}: files roles")
        if len(s.metrics) < 3 or any(len(m) != 2 for m in s.metrics):
            problems.append(f"{s.id}: metrics")
        if {u for _, u in s.power} != {"kW", "W"}:
            problems.append(f"{s.id}: power units")
        if len(s.regions) < 3:
            problems.append(f"{s.id}: regions")
        if any(d not in S.DISTRACTORS for d in s.distractors):
            problems.append(f"{s.id}: distractor")
        names = list(s.ts) + list(s.asset) + list(s.gain) + list(s.maint) + [m[0] for m in s.metrics] + [p[0] for p in s.power]
        if len(set(names)) != len(names):
            problems.append(f"{s.id}: name collision")
        if len(set(s.files.values())) != 5:
            problems.append(f"{s.id}: file name collision")
        for _, u in s.metrics:
            if u not in S.UNIT_RANGE and u not in ur:
                problems.append(f"{s.id}: unit {u} lacks range")
    return sch, ur, problems


def stage_schemas(a):
    load_env()
    msg = [{"role": "system", "content": "You write precise, valid Python."}, {"role": "user", "content": schema_prompt()}]
    code = code_block(chat(model_for("schemas", MISTRAL_LARGE), msg, max_tokens=5000, temperature=0.4, tag="schemas"))
    sch, ur, problems = validate_schema_code(code)
    (WORK / "schemas_proposed.py").write_text(code)
    print("proposed", [s.id for s in sch], "problems:", problems)
    if problems:
        sys.exit("schema problems; fix schemas_proposed.py by hand or rerun")
    train = [s.id for s in sch if s.id != "rack_v10"]
    held = ["rack_v10"]
    body = ('"""v2 schemas, proposed by Mistral (expand_templates.py schemas), validated by construction and smoke generation.\n'
            'Held out (eval/fresh only): rack_v10."""\nfrom __future__ import annotations\n\n'
            'from .schemas import Schema\n\n' + code.replace("\r", "") +
            f'\n\nNEW_SCHEMAS = {{s.id: s for s in PROPOSED}}\nNEW_TRAIN_SCHEMA_IDS = {tuple(train)!r}\n'
            f'NEW_HELDOUT_SCHEMA_IDS = {tuple(held)!r}\n')
    (ROOT / "sensorbench" / "generator" / "schemas_v2.py").write_text(body)
    print("wrote schemas_v2.py")


# --------------------------------------------------------------------------------------------------------------
# Stage: code (candidate templates)
# --------------------------------------------------------------------------------------------------------------
def interface_text() -> str:
    from sensorbench.generator import noise, oracle, oracle_alt, schemas
    from sensorbench.generator.templates import _util, anomaly, rolling
    parts = ["### sensorbench/generator/schemas.py (Ctx, Schema, Task, Template)\n" + inspect.getsource(schemas),
             "### sensorbench/generator/noise.py\n" + inspect.getsource(noise),
             "### sensorbench/generator/templates/_util.py\n" + inspect.getsource(_util),
             "### oracle helpers\n" + "\n".join(inspect.getsource(f) for f in (oracle.tables_from, oracle.parse_ts,
                                                                              oracle.iso_z, oracle.readings, oracle._asset)),
             "### oracle_alt helpers\n" + "\n".join(inspect.getsource(f) for f in (oracle_alt._secs, oracle_alt._num,
                                                                                  oracle_alt._rows, oracle_alt._iso))]
    ex = []
    for title, b, o, al in (("rolling.window_max_mean (easy)", rolling.window_max_mean, oracle.window_max_mean, oracle_alt.window_max_mean),
                            ("anomaly.episode_count (medium)", anomaly.episode_count, oracle.episode_count, oracle_alt.episode_count)):
        ex.append(f"#### Example: {title}\n# build(ctx):\n{inspect.getsource(b)}\n# reference(tb, p):\n{inspect.getsource(o)}\n"
                  f"# alt(files, p):\n{inspect.getsource(al)}")
    return "\n\n".join(parts) + "\n\n### Two existing templates as examples\n" + "\n\n".join(ex)


MODULE_RULES = """Write ONE python module for the template below, in exactly this shape:

```python
from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings   # concat of rfiles with parsed UTC column `_ts`
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "<family>.<name>"; FAMILY = "<family>"; TIER = "<tier>"; ATYPE = "<int|float|str|timestamp|list[str]>"; NONZERO = <bool>

def build(ctx):            # sample parameters, generate noisy data, emit CSVs, write the question, return ctx.task(ID, prompt, p, ATYPE, unit)
    ...
def reference(tb, p):      # pandas oracle. tb = {filename: DataFrame read from the CSV text the solver sees}; p = params dict
    ...
def alt(files, p):         # independent second oracle: stdlib only (csv, math, statistics, datetime, collections), NO pandas/numpy.
    ...                    # files = {filename: csv text}
```
Hard requirements:
1. Randomness only through ctx.rng / ctx helpers (deterministic given the seed). Use ctx.choice(train_values, held_values), ctx.rint, ctx.runif for at least 3 parameters so eval uses different ranges. No time/uuid/global random, no set-order dependence.
2. Emit data with ctx.emit(...) exactly like the examples (role names: readings, assets, maintenance, calibrations, events); build p with ctx.base_params(names, col, ...) and put EVERY value the reference needs in p (JSON-serialisable: ints, floats, strs, lists). reference/alt may only use p and the CSV text. Keep each item to <= ~4000 total rows.
3. The question must be self-contained and unambiguous: name the files/columns via ctx.describe and backticks, say timestamps are UTC (ctx.ts_desc()), state units with unit_clause(unit) for float answers, explicit tie-breaking, inclusive/exclusive bounds, how missing/sentinel/duplicate rows are treated, and (for floats) nothing about rounding (grader tolerance is 1e-4 relative). For int answers the answer must be an integer count/index; timestamps answer as ISO-8601 UTC like 2025-03-04T17:05:09Z; list[str] answers are a list of asset ids/names (order irrelevant, must be non-empty).
4. Never put the answer (or a number derived from it) in the question. Avoid knife-edge cases: no reading may sit within floating-point noise of a threshold or tie unless the question states the rule; round thresholds sensibly.
5. The answer must vary across instances (not constant, not nearly always 0/1/yes), and be non-trivial to guess. Return None from build when a sampled instance is degenerate (resampling happens automatically).
6. Data realism: use the schema's metric names/units (ctx.metric()) and ctx.level(unit); inject noise with noise.py helpers or numpy (ctx.rng) as the topic needs (duplicates, gaps, sentinels -999, blanks, spikes, shuffled rows, stuck values, irregular sampling). Timestamps in files via frame()/ctx.fmt_ts only.
7. reference and alt must agree exactly (floats to ~1e-6) on every instance; alt must be a genuinely independent implementation.
Return ONLY the python code block."""


def spec_text(spec: dict) -> str:
    return (f"Template to write: ID = {spec['family']}.{spec['name']}, FAMILY = {spec['family']}, TIER = {spec['tier']}, "
            f"ATYPE = {spec.get('answer_type')}, unit = {spec.get('unit')}\nTitle: {spec.get('title')}\n"
            f"Concept: {spec.get('concept')}\nRules the question text must state: {json.dumps(spec.get('rules'))}\n"
            f"Randomised parameters: {json.dumps(spec.get('parameters'))}")


def stage_code(a):
    load_env()
    specs = json.loads((WORK / "specs.json").read_text())
    iface = interface_text()
    todo = [(k, s) for k, s in specs.items() if not (CAND / f"{s['family']}_{s['name']}.py").exists()
            and (not a.only or k in a.only)]

    def work(item):
        k, s = item
        model = model_for("code", MISTRAL_LARGE if s["tier"] == "hard" else CODESTRAL)
        msgs = [{"role": "system", "content": "You are an expert Python/pandas engineer writing verifiable benchmark templates."},
                {"role": "user", "content": f"{iface}\n\n=====\n{MODULE_RULES}\n\n{spec_text(s)}"}]
        try:
            code = code_block(chat(model, msgs, max_tokens=TOKENS["code"], temperature=0.2, tag=f"code:{k}"))
        except CapReached:
            return
        if write_code(CAND / f"{s['family']}_{s['name']}.py", code):
            print("wrote", k, model, len(code))

    with ThreadPoolExecutor(max_workers=min(a.concurrency, 4)) as ex:
        list(ex.map(work, todo))


# --------------------------------------------------------------------------------------------------------------
# Stage: verify
# --------------------------------------------------------------------------------------------------------------
ALLOWED_IMPORTS = {"numpy", "pandas", "math", "datetime", "zoneinfo", "itertools", "collections", "statistics", "csv", "io",
                   "re", "functools", "typing", "__future__", "sensorbench", "bisect", "operator", "heapq"}
BANNED_NAMES = {"open", "exec", "eval", "__import__", "compile", "input", "globals", "locals", "getattr", "setattr"}
VERIFY_SEED = 5_000_000


def static_check(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for x in n.names:
                if x.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"banned import {x.name}"
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in ALLOWED_IMPORTS:
            return f"banned import from {n.module}"
        if isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            return f"banned name {n.id}"
        if isinstance(n, ast.Attribute) and n.attr in ("system", "popen", "environ", "read_text", "write_text"):
            return f"banned attribute {n.attr}"
    names = {n.targets[0].id for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    miss = ({"ID", "FAMILY", "TIER", "ATYPE"} - names) | ({"build", "reference", "alt"} - fns)
    return f"missing {sorted(miss)}" if miss else None


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location(f"cand_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register(mod):
    from sensorbench.generator import v2
    from sensorbench.generator.schemas import Template
    v2.NEW_META[mod.ID] = (mod.FAMILY, mod.TIER)
    v2.NEW_ORACLE[mod.ID] = mod.reference
    v2.NEW_ALT[mod.ID] = mod.alt
    v2.ALL_V2[mod.ID] = Template(mod.ID, mod.FAMILY, mod.TIER, mod.ATYPE, mod.build, nonzero=getattr(mod, "NONZERO", False))
    v2.ABBR.setdefault(mod.FAMILY, mod.FAMILY[:2])
    return v2


class _Timeout(Exception):
    pass


def _alarm(sig, frm):
    raise _Timeout()


def with_timeout(fn, secs=90):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(secs)
    try:
        return fn()
    finally:
        signal.alarm(0)


def close(x, y):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(x, list) and isinstance(y, list):
        return sorted(map(str, x)) == sorted(map(str, y))
    return x == y


def leak_check(prompt: str, ans: dict) -> str | None:
    v, t = ans["value"], ans["type"]
    if re.search(r"\b(the answer is|expected answer|correct answer|answer:)", prompt, re.I):
        return "phrase"
    toks = set(re.findall(r"[\w.:+\-]+", prompt))
    if t == "float":
        cands = {f"{v:.3f}", f"{v:.2f}", f"{v:.1f}", f"{v:g}"}
        if abs(v) >= 10 and cands & toks:
            return "numeric"
    elif t == "int":
        if abs(v) >= 10 and str(v) in toks:
            return "numeric"
    elif t == "timestamp":
        if v in prompt:
            return "timestamp"
    elif t == "str":
        if v and v.lower() in prompt.lower() and len(v) > 2:
            return "string"
    elif t == "list[str]":
        if v and all(x in prompt for x in v):
            return "list"
    return None


def degeneracy(answers: list) -> str | None:
    vals = [json.dumps(a["value"], sort_keys=True) for a in answers]
    c = Counter(vals)
    typ = answers[0]["type"]
    top = c.most_common(1)[0][1] / len(vals)
    if typ in ("float", "timestamp"):
        return f"only {len(c)} distinct of {len(vals)}" if len(c) < 15 else None
    if typ == "int":
        return f"modal share {top:.2f}, {len(c)} distinct" if (len(c) < 5 or top > 0.35) else None
    return f"modal share {top:.2f}, {len(c)} distinct" if (len(c) < 4 or top > 0.4) else None


def local_checks(path: Path, n=20) -> dict:
    """static + (a) determinism + (c) degeneracy + (d) leakage + second oracle. Returns verdict dict (+ tasks)."""
    code = path.read_text()
    res = {"stage": "static", "ok": False, "notes": []}
    err = static_check(code)
    if err:
        res["notes"].append(err)
        return res
    try:
        mod = load_candidate(path)
        if mod.ATYPE not in ("int", "float", "str", "timestamp", "list[str]") or mod.TIER not in TIERS:
            res["notes"].append("bad ATYPE/TIER")
            return res
        v2 = register(mod)
    except Exception as exc:  # noqa: BLE001
        res["notes"].append(f"import error: {exc!r}"[:300])
        return res
    res.update(id=mod.ID, family=mod.FAMILY, tier=mod.TIER, atype=mod.ATYPE)
    pool = v2.V2_TRAIN_SCHEMA_IDS
    tasks, t0 = [], time.time()
    try:
        for i in range(n):
            sid = pool[i % len(pool)]
            tk = with_timeout(lambda: v2.generate_v2(mod.ID, VERIFY_SEED + i, "train", schema_id=sid, pool=pool))
            tasks.append((sid, tk))
        res["gen_secs"] = round(time.time() - t0, 1)
        for i in (0, 1, 2, 3):
            tk2 = v2.generate_v2(mod.ID, VERIFY_SEED + i, "train", schema_id=tasks[i][0], pool=pool)
            tk = tasks[i][1]
            if (tk.files, tk.prompt, tk.answer()) != (tk2.files, tk2.prompt, tk2.answer()):
                res["notes"].append(f"(a) not deterministic at seed {VERIFY_SEED + i}")
                res["stage"] = "determinism"
                return res
        for i in range(3):  # held-out parameter ranges + held-out schemas must also work
            hs = v2.V2_HELDOUT_SCHEMA_IDS[i % len(v2.V2_HELDOUT_SCHEMA_IDS)]
            with_timeout(lambda: v2.generate_v2(mod.ID, VERIFY_SEED + 700 + i, "eval", schema_id=hs))
    except _Timeout:
        res["notes"].append("(a) generation timeout")
        res["stage"] = "determinism"
        return res
    except Exception as exc:  # noqa: BLE001
        res["notes"].append(f"(a) build failed: {exc!r}"[:300])
        res["stage"] = "determinism"
        return res
    ans = [tk.answer() for _, tk in tasks]
    if any(len(json.dumps(tk.files)) > 900_000 for _, tk in tasks):
        res["notes"].append("files too large")
        return res
    bad = 0
    for _, tk in tasks:
        try:
            alt = mod.alt(tk.files, tk.params)
        except Exception as exc:  # noqa: BLE001
            res["notes"].append(f"alt crashed: {exc!r}"[:200])
            res["stage"] = "alt"
            return res
        if not close(alt, tk.value if tk.type != "float" else float(tk.value)):
            bad += 1
            if bad == 1:
                res["notes"].append(f"alt mismatch e.g. seed {tk.seed}: alt={str(alt)[:60]} ref={str(tk.value)[:60]}")
    res["alt_agree"] = f"{n - bad}/{n}"
    if bad:
        res["stage"] = "alt"
        return res
    d = degeneracy(ans)
    if d:
        res["notes"].append(f"(c) degenerate: {d}")
        res["stage"] = "degenerate"
        return res
    leaks = [leak_check(tk.prompt, a) for (_, tk), a in zip(tasks, ans)]
    nleak = sum(1 for x in leaks if x)
    if nleak > (0 if any(x == "phrase" for x in leaks) else 2):
        res["notes"].append(f"(d) leakage x{nleak}: {sorted(set(x for x in leaks if x))}")
        res["stage"] = "leakage"
        return res
    res.update(stage="local_ok", ok=True, distinct=len({json.dumps(x["value"]) for x in ans}),
               prompt_chars=int(sum(len(tk.prompt) for _, tk in tasks) / n),
               rows=int(sum(sum(t.count("\n") for t in tk.files.values()) for _, tk in tasks) / n))
    res["_tasks"] = tasks
    return res


def solver_check(tasks, model=DEEPSEEK, conc=4, max_fail=2, req_cap=400) -> dict:
    """Independent solver (DeepSeek on Nebius) through the same tool loop/sandbox/grader as the student."""
    import argparse as ap
    from sensorbench import prompts
    from sensorbench.env import run_episode
    from sensorbench.sandbox import make_sandbox
    from sensorbench.scripts import teacher_traces as tt
    load_env()
    from openai import OpenAI
    provider, model = pick_model(model, "solver")
    client = OpenAI(base_url=PROVIDERS[provider]["url"], api_key=os.environ[PROVIDERS[provider]["key"]], max_retries=4)
    root = Path(os.environ.get("EXPAND_SCRATCH", "/tmp/expand_verify"))
    args = ap.Namespace(model=model, retries=2, pace=0.1, temperature=0.3, top_p=0.95, max_tokens=4096, request_timeout=180, data_root=str(root), max_turns=8)
    budget = tt.Budget(req_cap)
    sandbox = make_sandbox("auto")
    items = []
    for sid, tk in tasks:
        iid = f"{tk.template}-{tk.seed}".replace(".", "_")
        d = root / "files" / "verify" / iid
        d.mkdir(parents=True, exist_ok=True)
        for nm, txt in tk.files.items():
            (d / nm).write_text(txt, newline="\n")
        items.append({"id": iid, "prompt": tk.prompt, "answer": tk.answer(), "files": {nm: f"verify/{iid}/{nm}" for nm in tk.files},
                      "template": tk.template, "family": tk.family, "tier": tk.tier})
    ok, fail, details, toks = 0, 0, [], [0, 0]

    def one(i_it):
        i, it = i_it
        for _ in range(3):
            usage_probe = {"prompt": 0, "completion": 0}
            rec = tt.run_item(it, client, args, budget, sandbox, i)
            if rec["status"] in ("accepted", "wrong", "incomplete"):
                break
        return it, rec

    try:
        pos = 0
        while pos < len(items):
            if over_cap(provider):
                details.append(f"{provider} cap reached")
                break
            wave = list(enumerate(items))[pos:pos + conc]
            pos += conc
            with ThreadPoolExecutor(max_workers=conc) as ex:
                for it, rec in ex.map(one, wave):
                    toks[0] += rec["prompt_tokens"]
                    toks[1] += rec["completion_tokens"]
                    if rec["status"] == "accepted" or (rec["status"] == "wrong" and False):
                        ok += 1
                    elif rec["objective"] >= 1.0 and rec.get("completed"):
                        ok += 1
                    else:
                        fail += 1
                        last = (rec["messages"] or [{}])[-1].get("content", "")[-160:] if rec["messages"] else rec.get("error")
                        details.append({"id": it["id"], "status": rec["status"], "ref": it["answer"]["value"], "solver_tail": last,
                                        "prompt": it["prompt"][:1500]})
            if fail > max_fail:
                break
    finally:
        sandbox.close()
        add_spend(provider, model, toks[0], toks[1], "solver")
    return {"ok": ok, "fail": fail, "n_run": ok + fail, "n": len(items), "details": details, "tokens": toks}


def stage_verify(a):
    load_env()
    verdicts = json.loads((WORK / "verdicts.json").read_text()) if (WORK / "verdicts.json").exists() else {}
    paths = sorted(CAND.glob("*.py"))
    for path in paths:
        key = path.stem
        if a.only and key not in a.only:
            continue
        if key in verdicts and verdicts[key].get("final") and not a.redo:
            continue
        res = local_checks(path, a.n)
        tasks = res.pop("_tasks", None)
        v = {k: x for k, x in res.items()}
        if res["ok"] and not a.no_solver:
            if over_cap(pick_model(DEEPSEEK, "solver")[0]):
                v["notes"].append("skipped solver: provider cap")
            else:
                s = solver_check(tasks, conc=min(a.concurrency, 4), max_fail=max(0, a.n - a.min_agree), req_cap=a.req_cap)
                v["solver"] = f"{s['ok']}/{s['n_run']}" + ("" if s["n_run"] == s["n"] else f" (stopped early, n={s['n']})")
                v["solver_details"] = s["details"][:3]
                v["ok"] = s["ok"] >= a.min_agree and s["n_run"] == s["n"]
                v["stage"] = "accepted" if v["ok"] else "solver_disagree"
        elif res["ok"]:
            v["stage"] = "local_ok(no solver)"
        v["final"] = v["stage"] in ("accepted", "static", "determinism", "alt", "degenerate", "leakage", "solver_disagree")
        verdicts[key] = v
        (WORK / "verdicts.json").write_text(json.dumps(verdicts, indent=1))
        print(key, v["stage"], v.get("solver", ""), v.get("notes", ""), flush=True)


# --------------------------------------------------------------------------------------------------------------
# Stage: repair (one pass: feed concrete failures back to mistral-large)
# --------------------------------------------------------------------------------------------------------------
def stage_repair(a):
    load_env()
    verdicts = json.loads((WORK / "verdicts.json").read_text())
    iface = interface_text()
    vlock = threading.Lock()

    def work(key):
        v = verdicts[key]
        path = CAND / f"{key}.py"
        fb = "; ".join(v.get("notes", []))
        if v["stage"] == "solver_disagree":
            fb = ("An independent analyst model (given only the question and files) disagreed with the reference on too many "
                  "instances, so the question is probably ambiguous or the reference departs from the question text. "
                  "Examples (question, reference answer, analyst's last words): "
                  + json.dumps(v.get("solver_details", [])[:2])[:3500]
                  + "\nMake the question text explicit about whatever was ambiguous (or fix the reference/alt if they deviate from "
                    "the question text). Keep ID/FAMILY/TIER/ATYPE.")
        extra = ("\nCommon pitfalls: the schema's metric names differ per item (use ctx.metric() / the column names you put in p, "
                 "never hard-coded names like 'pressure_kpa'); the value column in frame() is named by the col argument and the "
                 "asset/ts columns come from ctx.asset_col()/ctx.ts_col(); timestamps are written by ctx.fmt_ts and may be epoch ints "
                 "(alt must parse them with the _secs helper from oracle_alt, reading column names from p['ts'], p['asset'], p['val']); "
                 "never call a function or use a variable named `open`; use rng methods exactly as in the examples (rng.uniform, "
                 "rng.integers, rng.normal, rng.choice).")
        msgs = [{"role": "system", "content": "You are an expert Python/pandas engineer fixing a benchmark template."},
                {"role": "user", "content": f"{iface}\n\n=====\n{MODULE_RULES}\n\nHere is your previous module:\n```python\n{path.read_text()}\n```\n"
                                              f"It failed verification at stage '{v['stage']}': {fb}{extra}\nReturn the corrected full module."}]
        try:
            code = code_block(chat(model_for("repair", MISTRAL_LARGE), msgs, max_tokens=TOKENS["code"], temperature=0.2, tag=f"repair:{key}"))
        except CapReached:
            return
        if code_error(code):  # never replace a candidate with junk
            print("repair discarded", key, "-", code_error(code), flush=True)
            return
        with vlock:
            (REJ / f"{key}.attempt{v.get('repaired', 0)}.py").write_text(path.read_text())
            v.setdefault("history", []).append({"stage": v["stage"], "solver": v.get("solver"), "notes": v.get("notes")})
            path.write_text(code)
            v["repaired"] = v.get("repaired", 0) + 1
            v["final"] = False
            (WORK / "verdicts.json").write_text(json.dumps(verdicts, indent=1))
        print("repaired", key, flush=True)

    todo = [k for k, v in verdicts.items()
            if v.get("stage") not in ("accepted", "local_ok(no solver)") and v.get("repaired", 0) < a.max_repairs
            and (not a.only or k in a.only) and (v["stage"] != "solver_disagree" or a.solver_repair)]
    with ThreadPoolExecutor(max_workers=min(a.concurrency, 4)) as ex:
        list(ex.map(work, todo))


# --------------------------------------------------------------------------------------------------------------
# Stage: accept
# --------------------------------------------------------------------------------------------------------------
def stage_accept(a):
    verdicts = json.loads((WORK / "verdicts.json").read_text())
    from sensorbench.generator.templates import ALL_TEMPLATES
    dest = ROOT / "sensorbench" / "generator" / "templates" / "llm"
    seen: dict = {}
    for key, v in sorted(verdicts.items()):
        # a repair round can make the model copy a v1 template (e.g. ID "resample.bucket_mean" under a fleet spec):
        # reject IDs that collide with v1 or another candidate, or whose family does not match the spec key.
        if v.get("stage") == "accepted":
            tid, fam = v.get("id", ""), v.get("family", "")
            why = ("id collides with v1" if tid in ALL_TEMPLATES else f"id duplicates {seen[tid]}" if tid in seen
                   else "family does not match spec" if not (key.startswith(f"{fam}_") and tid.startswith(f"{fam}."))
                   else None)
            if why:
                v["stage"], v["ok"] = "id_collision", False
                v.setdefault("notes", []).append(why)
                print("rejected", key, tid, why)
            else:
                seen[tid] = key
    (WORK / "verdicts.json").write_text(json.dumps(verdicts, indent=1))
    for key, v in verdicts.items():
        f = dest / f"{key}.py"
        if v.get("stage") == "accepted":
            f.write_text((CAND / f"{key}.py").read_text())
        else:
            f.unlink(missing_ok=True)
            if (CAND / f"{key}.py").exists():
                (REJ / f"{key}.final.py").write_text((CAND / f"{key}.py").read_text())
    print("accepted:", sorted(k for k, v in verdicts.items() if v.get("stage") == "accepted"))


# --------------------------------------------------------------------------------------------------------------
# Stage: paraphrase
# --------------------------------------------------------------------------------------------------------------
PARA_SYS = ("You rewrite benchmark question statements. The text contains opaque placeholders like <<3>> standing for file "
            "names, columns, ids, numbers, timestamps, units and time zones. Keep EVERY placeholder (each at least once, "
            "exactly as written), never invent or write any digit or backtick yourself, and keep every rule of the original "
            "(inclusive/exclusive bounds, tie-breaking, missing-value handling, ordering, units, time zone, what is returned) "
            "using the same key words (e.g. 'strictly', 'at least', 'earliest', 'median', 'sorted').")
STYLE_HELP = {"terse": "terse and compact, as few words as possible, same rules",
              "verbose": "verbose and careful, spelling every rule out in full sentences",
              "stakeholder": "written by an operations manager asking an analyst: natural business wording, polite, same rules",
              "checklist": "a short context sentence followed by a checklist of bullet lines (one rule per line, use '- '), ending with the exact question"}


def stage_paraphrase(a):
    from sensorbench.generator import paraphrase as P, v2
    load_env()
    for m in sorted((ROOT / "sensorbench/generator/templates/llm").glob("*.py")):
        pass
    outp = P.VARIANTS_PATH
    store = json.loads(outp.read_text()) if outp.exists() else {}
    log = []
    templates = sorted(v2.ALL_V2)
    pending = []
    for tid in templates:
        skels = Counter()
        sample = {}
        for i in range(a.sample):
            sid = v2.V2_TRAIN_SCHEMA_IDS[i % len(v2.V2_TRAIN_SCHEMA_IDS)] if tid not in v2.HELDOUT_V2 else v2.V2_HELDOUT_SCHEMA_IDS[i % len(v2.V2_HELDOUT_SCHEMA_IDS)]
            split = "eval" if tid in v2.HELDOUT_V2 else "train"
            try:
                tk = v2.generate_v2(tid, 7_000_000 + i, split, schema_id=sid)
            except Exception:  # noqa: BLE001
                continue
            sk, sl = P.slotify(tk.prompt)
            skels[sk] += 1
            sample.setdefault(sk, sl)
        total = sum(skels.values())
        covered = 0
        for sk, c in skels.most_common(a.max_skel):
            covered += c
            if sk in store.get(tid, {}):
                continue
            pending.append((tid, sk, sample[sk]))
        log.append((tid, len(skels), covered / max(1, total)))
    print("skeleton coverage (templates, #skeletons, covered share):", [(t, n, round(c, 2)) for t, n, c in log])
    (WORK / "paraphrase_coverage.json").write_text(json.dumps(log))

    def work(item):
        tid, sk, slots = item
        rules = P.rule_words(sk)
        user = (f"Template statement with placeholders:\n{sk}\n\nKeep these key phrases verbatim wherever they appear: {rules}.\n"
                f"Write 4 rewrites in these styles: " + "; ".join(f"{k}: {v}" for k, v in STYLE_HELP.items()) +
                ". Return JSON {\"terse\": str, \"verbose\": str, \"stakeholder\": str, \"checklist\": str}. Each rewrite "
                "must be a complete question statement a reader could answer with no other text.")
        good, rejected = [], []
        for attempt in range(2):
            try:
                obj = json_obj(chat(model_for("paraphrase", MISTRAL_SMALL), [{"role": "system", "content": PARA_SYS}, {"role": "user", "content": user}],
                                    json_mode=True, max_tokens=2500, temperature=0.7, tag=f"para:{tid}"))
            except CapReached:
                return tid, sk, [], ["cap"]
            except Exception as exc:  # noqa: BLE001
                rejected.append(repr(exc)[:80])
                continue
            for style in P.STYLES:
                txt = obj.get(style)
                why = P.check_variant(sk, slots, txt)
                if why:
                    rejected.append(f"{style}: {why}")
                elif txt not in good and not any(g[0] == style for g in good):
                    good.append((style, txt))
            if len(good) >= 3:
                break
        return tid, sk, good, rejected

    stats = Counter()
    with ThreadPoolExecutor(max_workers=min(a.concurrency, 4)) as ex:
        for tid, sk, good, rejected in ex.map(work, pending):
            stats["skeletons"] += 1
            stats["variants_ok"] += len(good)
            stats["variants_rejected"] += len(rejected)
            if len(good) >= 2:
                store.setdefault(tid, {})[sk] = [t for _, t in good]
                stats["skeletons_kept"] += 1
            outp.write_text(json.dumps(store, indent=1, sort_keys=True))
    (WORK / "paraphrase_stats.json").write_text(json.dumps(dict(stats)))
    print(dict(stats))


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["specs", "schemas", "code", "verify", "repair", "accept", "paraphrase"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--min-agree", type=int, default=18)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--req-cap", type=int, default=400)
    ap.add_argument("--max-repairs", type=int, default=2)
    ap.add_argument("--solver-repair", action="store_true")
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--max-skel", type=int, default=10)
    ap.add_argument("--max-tokens-code", type=int, default=TOKENS["code"],
                    help="base max_tokens for code and repair calls (doubled once if the reply is cut off or empty)")
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None,
                    help="passed as reasoning_effort when the provider accepts it")
    ap.add_argument("--cap-mistral", type=float, default=CAP["mistral"], help="USD cap incl. all previously logged spend")
    ap.add_argument("--cap-nebius", type=float, default=CAP["nebius"], help="USD cap incl. all previously logged spend")
    ap.add_argument("--cap-openrouter", type=float, default=CAP["openrouter"], help="USD cap incl. all previously logged spend")
    for stage in ("spec", "schemas", "code", "repair", "solver", "paraphrase"):
        ap.add_argument(f"--{stage}-model", default=None, metavar="[PROVIDER:]MODEL",
                        help=f"model for the {stage} stage, e.g. nebius:zai-org/GLM-5.4 or openrouter:openai/gpt-6.2-sol (default: built-in)")
    ap.add_argument("--more-families", type=int, default=0, metavar="K",
                    help="specs stage: propose K NEW families/types distinct from all existing ones, appended to specs.json")
    a = ap.parse_args(argv)
    CAP.update(mistral=a.cap_mistral, nebius=a.cap_nebius, openrouter=a.cap_openrouter)
    MODEL_OVERRIDE.clear()
    TOKENS["code"] = a.max_tokens_code
    REASONING_EFFORT[:] = [a.reasoning_effort] if a.reasoning_effort else []
    for stage in ("spec", "schemas", "code", "repair", "solver", "paraphrase"):
        if getattr(a, f"{stage}_model"):
            parse_model(getattr(a, f"{stage}_model"))  # fail before any call on a bad name
            MODEL_OVERRIDE[stage] = getattr(a, f"{stage}_model")
    {"specs": stage_specs, "schemas": stage_schemas, "code": stage_code, "verify": stage_verify, "repair": stage_repair,
     "accept": stage_accept, "paraphrase": stage_paraphrase}[a.stage](a)
    print(json.dumps({k: round(v["usd"], 3) for k, v in spend_state().items()}))


if __name__ == "__main__":
    main()
