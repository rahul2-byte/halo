"""Build the SFT datasets for the next batch, all in t12all form.

t12all = 12 max tool turns, stateful sandbox tool description, `efficient` system prompt, `[tool calls left: N]`
line on every tool result, forced final answer at the limit.

  convert  old teacher traces (default prompt, stateless tool, no reminders) -> t12all rows
  mix      write T1 / T2 / T3 (+ manifests) under --out
  final    build the final SFT set (all trace sources, one env setting, real-fraction balance, replay, item-level val)

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai python \
        sensorbench/scripts/build_sft_mix.py mix --old data/sensorbench/sft_traces.jsonl \
        --new data/sensorbench_v2/teacher_out/sft_traces.jsonl \
        --selfdistill data/sensorbench_v2/selfdistill/sft_selfdistill.jsonl --out data/sensorbench_v2/sft
    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,tokenizers python \
        sensorbench/scripts/build_sft_mix.py --max-turns 16 final --out data/final_mix

T1 = converted old + new teacher; T2 = converted old + self-distilled; T3 = T1 + self-distilled (teacher wins on
id collision). Held-out templates and any id in an eval/unseen split are refused. No network, no paid calls.

`final` normalises every non-replay trace to one env setting (stateful sandbox, `efficient_libs` prompt + sci-libs
tool description by default, reminder lines recomputed for --max-turns), refuses eval/fresh/unseen/eval_real/
heldout_real ids, held-out question types and OPSD-sourced rows as a HARD ERROR, drops forced-final / duplicate /
over-long traces, balances the real share to --real-frac, adds --replay-frac of replay (replay rows are rewritten
to ROW_KEYS: family "replay", tier = category, generated_with = source; their license/source counts go in the
manifest), and splits validation by item id. Writes sft_final_t{N}.jsonl, val_final_t{N}.jsonl and
manifest_t{N}.json under --out. Ablation flags: --sample-rows N keeps ~N non-replay rows (whole items, real and
other sampled separately, val split after sampling), --drop-source NAME / --no-real skip sources, --drop-rows FILE
(repeatable; 'id<TAB>row_sha' or bare 'id' lines from check_answer_grounding.py, matched on the normalised prompt
after normalisation and before the path cap/dedupe, counted as dropped_listed, not a leakage error), --tag NAME
suffixes the output files (sft_final_t{N}_{tag}.jsonl etc.).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench import prompts  # noqa: E402
from sensorbench.env import calls_left, reminder_line, tool_schema, with_reminder  # noqa: E402

MAX_TURNS = 12
REMINDER_RE = re.compile(r"\n\[tool calls left: \d+\](?: [^\n]*)?$")
SYSTEM = prompts.PROMPT_VARIANTS["efficient"]
ROW_KEYS = ["prompt", "tools", "id", "template", "family", "tier", "generated_with"]


def n_tool_calls(row: dict) -> int:
    return sum(len(m.get("tool_calls") or []) for m in row["prompt"] if m.get("role") == "assistant")


def convert(row: dict, max_turns: int = MAX_TURNS, variant: str = "efficient", sci_libs: bool = False) -> dict | None:
    """Trace -> t<max_turns>all row; idempotent (an existing trailing reminder line is replaced) (system prompt = PROMPT_VARIANTS[variant], tool description stateful, or the
    sci-libs V2 one with ``sci_libs``, reminder lines recomputed for max_turns); None if it used more than max_turns
    tool calls (or has no system message)."""
    msgs = copy.deepcopy(row["prompt"])
    if n_tool_calls(row) > max_turns or not msgs or msgs[0].get("role") != "system":
        return None
    msgs[0]["content"] = prompts.PROMPT_VARIANTS[variant]
    replies = 0
    for m in msgs:
        if m["role"] == "assistant":
            replies += 1
        elif m["role"] == "tool" and isinstance(m.get("content"), str):
            m["content"] = with_reminder(REMINDER_RE.sub("", m["content"]), calls_left(replies, max_turns, True))
    out = dict(row)
    out["prompt"] = msgs
    out["tools"] = tool_schema(True, sci_libs)
    return out


def check_t12all(row: dict, max_turns: int = MAX_TURNS, variant: str = "efficient", sci_libs: bool = False) -> list[str]:
    """Structural problems of a row against the t12all format (empty list = ok)."""
    bad = []
    if list(row.keys()) != ROW_KEYS:
        bad.append(f"keys {list(row.keys())}")
    p = row.get("prompt") or []
    if not p or p[0].get("role") != "system" or p[0].get("content") != prompts.PROMPT_VARIANTS[variant]:
        bad.append("system prompt")
    if row.get("tools") != tool_schema(True, sci_libs):
        bad.append("tool schema")
    replies = 0
    for m in p:
        if m["role"] == "assistant":
            replies += 1
        elif m["role"] == "tool":
            if not isinstance(m["content"], str) or not m["content"].endswith("\n" + reminder_line(calls_left(replies, max_turns, True))):
                bad.append("reminder text/count")
                break
    return bad


def banned_templates() -> set[str]:
    from sensorbench.eval.run_eval import forbidden_train_templates
    return forbidden_train_templates()


def eval_ids(paths: list[Path]) -> set[str]:
    """Ids with a non-train split in the given jsonl files (bare id strings are always excluded)."""
    ids = set()
    for p in paths:
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if isinstance(r, str):
                    ids.add(r)
                elif r.get("split", "train") != "train" and "id" in r:
                    ids.add(r["id"])
    return ids


def decode_tools(row: dict) -> dict:
    """`tools` as a list (None stays None); rows store it as a JSON string, so decode for validation."""
    if isinstance(row.get("tools"), str):
        row = {**row, "tools": json.loads(row["tools"])}
    return row


def encode_tools(row: dict) -> dict:
    """Output form of every row: `tools` is a JSON string or null (Arrow would type a list column per schema)."""
    t = row.get("tools")
    return {**row, "tools": t if t is None or isinstance(t, str) else json.dumps(t)}


STUDENTS = ("qwen3.5",)


def to_student(row: dict, student: str | None) -> dict:
    """Rows in a student's chat-template form. None keeps the rows as they are.

    qwen3.5 (Qwen3.5-4B's hub template, identical to jinja-templates/qwen3/qwen3.5-native.jinja) reads an assistant
    turn's reasoning from `reasoning_content` and renders `<think>\\n{reasoning}\\n</think>\\n\\n{content}` for every
    assistant turn after the last user turn. So `reasoning` is renamed, and a turn without reasoning gets no key:
    the template then writes the empty think block that generation starts with. The input row is not mutated.
    """
    if student is None:
        return row
    if student != "qwen3.5":
        raise ValueError(f"unknown student {student!r}; choose from {STUDENTS}")
    messages = []
    for m in row["prompt"]:
        if m.get("role") == "assistant" and "reasoning" in m:
            reasoning = m["reasoning"]
            m = {k: v for k, v in m.items() if k != "reasoning"}
            if reasoning:
                m["reasoning_content"] = reasoning
        messages.append(m)
    return {**row, "prompt": messages}


def read_jsonl(p: Path) -> list[dict]:
    return [decode_tools(json.loads(l)) for l in p.read_text().splitlines() if l.strip()]


def pick_replay(replay: list[dict], n_main: int, frac: float, seed: int = 0) -> list[dict]:
    """Deterministic replay sample so replay is `frac` of the final set: k = n_main * frac / (1 - frac), capped by supply."""
    if not 0 <= frac < 1:
        raise SystemExit(f"--replay-frac must be in [0, 1), got {frac}")
    k = round(n_main * frac / (1 - frac)) if frac else 0
    pool = sorted(dedup(replay), key=lambda r: r["id"])
    random.Random(seed).shuffle(pool)
    return pool[:k]


def replay_row(r: dict) -> dict:
    """A replay row in exactly ROW_KEYS order: template None, family "replay", tier = its category, generated_with =
    its source (license/source stay out of the row and are counted in the manifest instead)."""
    return {"prompt": r["prompt"], "tools": r.get("tools"), "id": r["id"], "template": None, "family": "replay",
            "tier": r.get("category"), "generated_with": r.get("source")}


def screen(rows: list[dict], banned: set[str], excl: set[str], stats: Counter, src: str) -> list[dict]:
    out = []
    for r in rows:
        if r.get("template") in banned:
            stats[f"{src}_refused_heldout"] += 1
        elif r.get("id") in excl:
            stats[f"{src}_refused_eval_id"] += 1
        else:
            out.append(r)
    return out


def dedup(rows: list[dict]) -> list[dict]:
    """Keep the first row per id (callers put preferred rows first)."""
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def row_sha(prompt) -> str:
    """First 16 hex chars of sha256 over json.dumps(prompt, sort_keys=True) - the row identity used by --drop-rows.
    Computed on the NORMALISED prompt (the one written to sft_final_t{N}.jsonl), so drop files must come from a file
    built by the same build (see sensorbench/scripts/check_answer_grounding.py)."""
    return hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()[:16]


def load_drop_rows(paths: list[Path]) -> tuple[dict[str, set[str]], set[str]]:
    """(id -> set of row_shas, bare ids) from --drop-rows files: each non-empty line is ``id<TAB>row_sha`` (drop that
    one path) or a bare ``id`` (drop every path of the item)."""
    shas: dict[str, set[str]] = {}
    bare: set[str] = set()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                i, s = line.split("\t", 1)
                if i.strip() and s.strip():
                    shas.setdefault(i.strip(), set()).add(s.strip())
            else:
                bare.add(line)
    return shas, bare


def write(out: Path, name: str, parts: list[tuple[str, list[dict]]], notes: dict, replay: list[dict] | None = None,
          replay_frac: float = 0.0) -> dict:
    if replay and replay_frac:
        n_main = sum(len(rs) for _, rs in parts)
        picked = pick_replay(replay, n_main, replay_frac)
        parts = parts + [("replay", picked)]
        notes = {**notes, "replay_frac_requested": replay_frac, "replay_shortfall": round(n_main * replay_frac / (1 - replay_frac)) - len(picked)}
    rows = [r for _, rs in parts for r in rs]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(encode_tools(r)) + "\n" for r in rows))
    man = {"name": name, "rows": len(rows), "by_source": {s: len(rs) for s, rs in parts},
           "by_template": dict(sorted(Counter(r.get("template", "replay") for r in rows).items())),
           "by_template_source": {s: dict(sorted(Counter(r.get("template", "replay") for r in rs).items())) for s, rs in parts},
           **notes}
    (out / f"{name}_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def mix(old: Path, new: Path | None, selfdistill: Path | None, out: Path, exclude: list[Path] | None = None,
        max_turns: int = MAX_TURNS, variant: str = "efficient", sci_libs: bool = False,
        replay: Path | None = None, replay_frac: float = 0.0) -> dict:
    fmt = dict(max_turns=max_turns, variant=variant, sci_libs=sci_libs)
    banned, excl, stats = banned_templates(), eval_ids(exclude or []), Counter()
    rp = dict(replay=read_jsonl(replay) if replay and replay_frac else None, replay_frac=replay_frac)
    old_raw = read_jsonl(old)
    conv = [c for c in (convert(r, **fmt) for r in old_raw) if c is not None]
    stats["old_in"], stats["old_dropped_over_12_calls"] = len(old_raw), len(old_raw) - len(conv)
    old_rows = screen(conv, banned, excl, stats, "old")
    new_rows = screen(read_jsonl(new), banned, excl, stats, "new") if new and new.exists() else []
    bad = [r["id"] for r in old_rows + new_rows if check_t12all(r, **fmt)]
    if bad:
        raise SystemExit(f"{len(bad)} rows not in t12all form, e.g. {bad[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    manifests = {}
    # a new t12all trace wins over a converted old one for the same id
    new_ids = {r["id"] for r in new_rows}
    t1_parts = [("new_teacher", dedup(new_rows)), ("old_teacher_converted", [r for r in dedup(old_rows) if r["id"] not in new_ids])]
    manifests["T1"] = write(out, "T1", t1_parts, {"stats": dict(stats)}, **rp)
    if selfdistill is None or not selfdistill.exists():
        print(f"self-distilled file missing ({selfdistill}); skipping T2 and T3")
        return manifests
    sd_stats = Counter()
    sd = dedup(screen(read_jsonl(selfdistill), banned, excl, sd_stats, "selfdistill"))
    bad = [r["id"] for r in sd if check_t12all(r, **fmt)]
    if bad:
        raise SystemExit(f"{len(bad)} self-distilled rows not in t12all form, e.g. {bad[:3]}")
    old_d = dedup(old_rows)
    t1_ids = {r["id"] for _, rs in t1_parts for r in rs}
    manifests["T2"] = write(out, "T2", [("old_teacher_converted", old_d), ("selfdistill", [r for r in sd if r["id"] not in {o["id"] for o in old_d}])],
                            {"stats": {**stats, **sd_stats}}, **rp)
    manifests["T3"] = write(out, "T3", t1_parts + [("selfdistill", [r for r in sd if r["id"] not in t1_ids])],
                            {"stats": {**stats, **sd_stats}, "selfdistill_dropped_id_collision": sum(r["id"] in t1_ids for r in sd)}, **rp)
    return manifests


# ---------------------------------------------------------------- final

FINAL_SOURCES = {  # name -> (default path, is_real); order = per-item priority when an item has traces in several sources
    "glm": ("data/glm_traces/sft_traces.jsonl", False),
    "new_types": ("data/new_types/sft_traces.jsonl", False),
    "teacher_v3": ("data/sensorbench_v3/teacher_out/sft_traces.jsonl", False),
    "teacher_batch2": ("data/sensorbench_v2/teacher_out/sft_traces.jsonl", False),
    "teacher_old": ("data/sensorbench_v2/sft/old_converted.jsonl", False),
    "selfdistill": ("data/sensorbench_v2/selfdistill/sft_selfdistill.jsonl", False),
    "real": ("data/real_items/teacher_out/sft_traces.jsonl", True),
}
REAL_TRAIN_ITEMS = "data/real_items/train_real/train_real.jsonl"
DEFAULT_EXCLUDE_ALL = ["data/real/built/eval_real.jsonl", "data/real/built/heldout_real.jsonl"]
TOKENS_PER_MESSAGE = 4


def eval_seed_floor() -> tuple[int, list[str]]:
    """(Smallest seed base of any non-train split in the generator registry (eval/fresh/unseen, eval_real/
    heldout_real), the registry modules that imported). HARD ERROR when neither module imports: the floor must not
    be guessed."""
    bases, used = [], []
    for mod in ("sensorbench.generator.schemas", "sensorbench.generator.real.build"):
        try:
            m = importlib.import_module(mod)
        except Exception:  # generator deps missing
            continue
        used.append(mod)
        bases += [b for s, b in m.SPLIT_SEED_BASE.items() if s not in ("train", "train_real")]
    if not used:
        raise SystemExit("neither generator registry module imports (sensorbench.generator.schemas, "
                         "sensorbench.generator.real.build); refusing to guess the eval seed floor")
    return (min(bases) if bases else 1_000_000), used


def all_ids(paths: list[Path]) -> set[str]:
    """Every id in the given jsonl files (rows with an ``id`` key, or bare id strings), whatever their split."""
    ids = set()
    for p in paths:
        for l in Path(p).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                i = r if isinstance(r, str) else r.get("id")
                if i:
                    ids.add(i)
    return ids


def is_forced_final(row: dict) -> bool:
    return any(m.get("role") == "user" and m.get("content") == prompts.FORCE_FINAL_MESSAGE for m in row["prompt"][1:])


def is_complete(row: dict) -> bool:
    last = row["prompt"][-1] if row["prompt"] else {}
    return last.get("role") == "assistant" and not last.get("tool_calls") and "FINAL_ANSWER" in (last.get("content") or "")


def id_seed(item_id: str) -> int | None:
    """Generator seed encoded in an item id (``xx-tier-<seed>[-n]``), None if it has no numeric third part."""
    parts = str(item_id).split("-")
    return int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None


def guard_leakage(rows: list[dict], src: str, banned: set[str], excl: set[str], real_ids: set[str] | None = None,
                  seed_ids: bool = True, floor: int | None = None) -> None:
    """HARD ERROR on any row whose item id is in an eval/fresh/unseen/eval_real/heldout_real split (non-train split
    seed base, or an excluded id), that belongs to a held-out question type, has OPSD as its real source, or (real
    source with a known train_real item list) is an item outside train_real."""
    floor = eval_seed_floor()[0] if floor is None else floor
    bad: dict[str, list[str]] = {}
    for r in rows:
        i, t = r.get("id"), str(r.get("template") or "")
        seed = id_seed(i) if seed_ids else None
        why = ("heldout_template" if t in banned
               else "opsd_source" if t.startswith("opsd.") or str(i).startswith("op-")
               or r.get("family") == "real_grid" or r.get("schema_id") == "real_opsd"
               else "eval_id" if i in excl
               else "eval_seed_range" if seed is not None and seed >= floor
               else "not_in_train_real" if real_ids is not None and i not in real_ids else None)
        if why:
            bad.setdefault(why, []).append(i)
    if bad:
        raise SystemExit(f"LEAKAGE in source {src}: " + "; ".join(f"{k}: {len(v)} rows, e.g. {sorted(set(v))[:3]}" for k, v in sorted(bad.items())))


# General-skills replay sources (fixed rows, not SensorBench items; see build_replay.py).
GENERAL_SKILL_SOURCES = ("argilla/apigen-function-calling", "smoltalk/", "openai/gsm8k", "meta-math/MetaMathQA")
FROZEN_DEFAULT = ROOT / "data/frozen_questions/v1"


def _user_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    return next((m.get("content", "") for m in (prompt or []) if m.get("role") == "user"), "")


def guard_frozen(rows: list[dict], src: str, frozen_dir: Path) -> None:
    """HARD ERROR unless every SensorBench row is a frozen SFT item whose user prompt is the frozen prompt.

    Refused: an id in the frozen RL pool; an id outside the frozen SFT pool; a prompt whose sha256 differs from
    the frozen item's prompt_sha (a trace on replaced wording); a row with no template that is not a general-skills
    replay row. Reads frozen_dir/manifest.json (written by freeze_questions.py).
    """
    man = json.loads((frozen_dir / "manifest.json").read_text())
    sft, rl, prompt_sha = set(man["sft_ids"]), set(man["rl_ids"]), man["prompt_sha"]
    bad_rl, unknown, stale, untemplated = [], [], [], []
    for r in rows:
        if r.get("family") == "replay" or str(r.get("generated_with", "")).startswith(GENERAL_SKILL_SOURCES):
            continue
        i = r.get("id")
        if not r.get("template"):
            untemplated.append(i)
        elif i in rl:
            bad_rl.append(i)
        elif i not in sft:
            unknown.append(i)
        elif hashlib.sha256(_user_text(r.get("prompt")).encode("utf-8")).hexdigest() != prompt_sha[i]:
            stale.append(i)
    problems = [(bad_rl, "frozen RL-pool items"), (unknown, "rows not in the frozen SFT pool"),
                (stale, "rows whose prompt differs from the frozen wording (stale trace)"),
                (untemplated, "non-replay rows with no template")]
    if any(ids for ids, _ in problems):
        parts = "; ".join(f"{len(ids)} {what} (e.g. {sorted(set(map(str, ids)))[:3]})" for ids, what in problems if ids)
        raise SystemExit(f"FROZEN GUARD in source {src}: {parts}; rebuild the mix from {frozen_dir} or drop them")


def frozen_guard_dir(frozen: Path | None, no_frozen: bool, default: Path = FROZEN_DEFAULT) -> Path | None:
    """The frozen set `final` is checked against: --frozen DIR, else `default` when it exists, else None.
    --no-frozen turns the guard off."""
    if no_frozen:
        return None
    if frozen is not None:
        return frozen
    return default if (default / "manifest.json").exists() else None


def find_tokenizer(spec: str | None) -> tuple:
    """(tokenizer, label): a tokenizer.json path, 'chars', or any Qwen tokenizer cached in ~/.cache/huggingface;
    (None, chars/3.5 label) when no cached tokenizer or no tokenizers lib is available."""
    if spec == "chars":
        return None, "chars/3.5 estimate (--tokenizer chars)"
    cands = [Path(spec)] if spec else sorted(Path.home().glob(".cache/huggingface/hub/models--Qwen--*/snapshots/*/tokenizer.json"))
    if spec and not cands[0].exists():
        raise SystemExit(f"--tokenizer {spec} not found")
    if not cands:
        return None, "chars/3.5 estimate (no Qwen tokenizer.json in ~/.cache/huggingface)"
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None, f"chars/3.5 estimate (tokenizers lib not installed; found {cands[0]})"
    return Tokenizer.from_file(str(cands[0])), f"qwen tokenizer {cands[0].parent.name} (+{TOKENS_PER_MESSAGE}/message, tools json included)"


def row_text(row: dict) -> str:
    parts = [row["tools"] if isinstance(row.get("tools"), str) else json.dumps(row.get("tools") or [])]
    for m in row["prompt"]:
        parts.append(f"{m.get('role')}\n{m.get('content') or ''}")
        for c in m.get("tool_calls") or []:
            parts.append(json.dumps(c.get("function", c)))
    return "\n".join(parts)


def estimate_tokens(rows: list[dict], tok) -> list[int]:
    texts = [row_text(r) for r in rows]
    if tok is None:
        return [round(len(t) / 3.5) for t in texts]
    tok.no_truncation()
    return [len(e.ids) + TOKENS_PER_MESSAGE * len(r["prompt"]) for e, r in zip(tok.encode_batch(texts), rows)]


def downsample(rows: list[dict], target: int, seed: int) -> list[dict]:
    """Keep whole items, ~``target`` rows: items shuffled within each template, taken round-robin across templates."""
    if target >= len(rows):
        return rows
    by_t: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        by_t.setdefault(str(r.get("template")), {}).setdefault(r["id"], []).append(r)
    rng = random.Random(seed)
    queues = []
    for t in sorted(by_t):
        ids = sorted(by_t[t])
        rng.shuffle(ids)
        queues.append([by_t[t][i] for i in ids])
    kept, n = [], 0
    while n < target and any(queues):
        for q in queues:
            if q and n < target:
                item = q.pop(0)
                kept += item
                n += len(item)
    return kept


def balance_real(real: list[dict], other: list[dict], real_frac: float, real_min: float, real_max: float, seed: int):
    """Real share = real / (real + other). Outside [real_min, real_max], downsample the larger side to reach real_frac."""
    n_r, n_o = len(real), len(other)
    share = n_r / (n_r + n_o) if n_r + n_o else 0.0
    action = "in_range"
    if share > real_max and n_o:
        real = downsample(real, round(n_o * real_frac / (1 - real_frac)), seed)
        action = "downsampled_real"
    elif share < real_min and n_r:
        other = downsample(other, round(n_r * (1 - real_frac) / real_frac), seed)
        action = "downsampled_other"
    elif share > real_max or share < real_min:
        action = "unbalanceable_one_side_empty"
    info = {"action": action, "share_before": round(share, 4), "target": real_frac, "range": [real_min, real_max],
            "real_after": len(real), "other_after": len(other)}
    return real, other, info


def split_val(rows: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Validation split by item id: every row (path) of an item lands on one side."""
    ids = sorted({r["id"] for r in rows})
    random.Random(seed).shuffle(ids)
    k = round(len(ids) * val_frac)
    if val_frac > 0 and len(ids) > 1:
        k = max(k, 1)
    val_ids = set(ids[:k])
    return [r for r in rows if r["id"] not in val_ids], [r for r in rows if r["id"] in val_ids]


def pick_paths(rows: list[dict], cap: int, counts: dict) -> list[dict]:
    """rows in preference order (tagged ``_src``): drop exact duplicate traces, then keep at most ``cap`` paths per item id."""
    seen, per_item, out = set(), Counter(), []
    for r in rows:
        key = (r["id"], json.dumps(r["prompt"], sort_keys=True))
        if key in seen:
            counts[r["_src"]]["dropped_duplicate_messages"] += 1
        elif per_item[r["id"]] >= cap:
            counts[r["_src"]]["dropped_path_cap"] += 1
        else:
            seen.add(key)
            per_item[r["id"]] += 1
            out.append(r)
    return out


def percentiles(vals: list[int]) -> dict:
    v = sorted(vals)
    q = lambda p: v[min(len(v) - 1, round(p * (len(v) - 1)))] if v else 0
    return {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": v[-1] if v else 0}


def final(paths: dict[str, Path], out: Path, *, max_turns: int, sci_libs: bool = False, variant: str | None = None,
          real_frac: float = 0.35, real_min: float = 0.30, real_max: float = 0.40, replay: Path | None = None,
          replay_frac: float = 0.15, max_paths: int = 3, max_tokens: int = 32768, val_frac: float = 0.03, seed: int = 0,
          exclude_ids: list[Path] | None = None, exclude_all_ids: list[Path] | None = None,
          real_items: Path | None = None, tokenizer: str | None = None,
          sample_rows: int | None = None, drop_sources: list[str] | None = None, no_real: bool = False,
          tag: str | None = None, drop_rows: list[Path] | None = None, frozen: Path | None = None,
          student: str | None = None) -> dict:
    """Build the final SFT set: all trace sources normalised to one env setting, real share balanced to
    --real-frac, replay mixed in at --replay-frac, validation split by item id. Writes sft_final_t{N}.jsonl,
    val_final_t{N}.jsonl and manifest_t{N}.json under ``out`` (with ``_{tag}`` before the extension when
    ``tag`` is given); returns the manifest. ``drop_sources``/``no_real`` skip trace sources entirely
    (--no-real also bypasses the real-fraction balancing and its range check), ``sample_rows`` keeps ~N
    non-replay rows (whole items, round-robin across templates, real and other rows sampled separately so
    the real fraction survives) before the train/val split. ``drop_rows`` are files with ``id<TAB>row_sha``
    or bare ``id`` lines (as written by sensorbench/scripts/check_answer_grounding.py): matching rows are
    removed after normalisation and before the path cap/dedupe, counted per source as ``dropped_listed``
    and recorded in the manifest (NOT a leakage error). row_sha is computed on the normalised prompt that
    gets written, so the ids/shas must come from a file built by the same build (e.g.
    data/final_mix/sft_final_t16.jsonl). Without ``drop_rows`` the behaviour is unchanged."""
    variant = variant or ("efficient_libs" if sci_libs else "efficient")
    fmt = dict(max_turns=max_turns, variant=variant, sci_libs=sci_libs)
    drop = set(drop_sources or [])
    if no_real:
        drop.add("real")
    drop_files = [Path(p) for p in (drop_rows or [])]
    sha_map, bare_ids = load_drop_rows(drop_files) if drop_files else ({}, set())
    unknown = sorted(drop - set(FINAL_SOURCES))
    if unknown:
        raise SystemExit(f"--drop-source must be one of {sorted(FINAL_SOURCES)}, got {unknown}")
    if not no_real and not 0 < real_min <= real_frac <= real_max < 1:
        raise SystemExit(f"need 0 < real_min <= real_frac <= real_max < 1, got [{real_min}, {real_frac}, {real_max}]")
    if sample_rows is not None and sample_rows <= 0:
        raise SystemExit(f"--sample-rows must be > 0, got {sample_rows}")
    if not 0 <= val_frac < 1:
        raise SystemExit(f"--val-frac must be in [0, 1), got {val_frac}")
    banned = banned_templates()
    excl = eval_ids(exclude_ids or []) | all_ids(exclude_all_ids or [])
    real_ids = all_ids([real_items]) if real_items and Path(real_items).exists() else None
    floor, floor_mods = eval_seed_floor()
    tok, tok_label = find_tokenizer(tokenizer)
    counts: dict[str, Counter] = {}
    cand: dict[bool, list[dict]] = {False: [], True: []}
    for name, (_, is_real) in FINAL_SOURCES.items():
        if name in drop:
            continue
        p = paths.get(name)
        if p is None or not Path(p).exists():
            continue
        raw = read_jsonl(Path(p))
        guard_leakage(raw, name, banned, excl, real_ids if is_real else None, floor=floor)
        if frozen is not None:
            guard_frozen(raw, name, frozen)
        c = counts[name] = Counter(raw=len(raw), dropped_forced_final=0, dropped_incomplete=0, dropped_over_max_calls=0,
                                   dropped_over_max_tokens=0, dropped_duplicate_messages=0, dropped_path_cap=0)
        rows = [r for r in raw if not is_forced_final(r)]
        c["dropped_forced_final"] = len(raw) - len(rows)
        rows = [r for r in rows if is_complete(r)]
        c["dropped_incomplete"] = len(raw) - c["dropped_forced_final"] - len(rows)
        slim = []
        for r in rows:
            cv = convert(r, **fmt)
            if cv is None:
                c["dropped_over_max_calls"] += 1
                continue
            slim.append({k: cv.get(k) for k in ROW_KEYS} | {"_src": name, "_path": str(cv.get("path_index", 0))})
        bad = [r["id"] for r in slim if check_t12all({k: r[k] for k in ROW_KEYS}, **fmt)]
        if bad:
            raise SystemExit(f"{len(bad)} {name} rows not in t{max_turns} form, e.g. {bad[:3]}")
        toks = estimate_tokens(slim, tok)
        kept = [(r, t) for r, t in zip(slim, toks) if t <= max_tokens]
        c["dropped_over_max_tokens"] = len(slim) - len(kept)
        if sha_map or bare_ids:
            kept2 = []
            for r, t in kept:
                if r["id"] in bare_ids or row_sha(r["prompt"]) in sha_map.get(r["id"], ()):
                    c["dropped_listed"] += 1
                else:
                    kept2.append((r, t))
            kept = kept2
        for r, t in kept:
            r["_tok"] = t
        cand[is_real] += [r for r, _ in kept]
    order = {n: i for i, n in enumerate(FINAL_SOURCES)}
    pools = {is_real: pick_paths(sorted(rows, key=lambda r: (r["id"], order[r["_src"]], r["_path"])), max_paths, counts)
             for is_real, rows in cand.items()}
    for name, c in counts.items():
        c["after_filters"] = sum(r["_src"] == name for r in pools[False] + pools[True])
    n_real_pre, n_other_pre = len(pools[True]), len(pools[False])
    if no_real or "real" in drop:
        real_rows, other_rows = [], pools[False]
        bal = {"action": "skipped_dropped_real", "share_before": 0.0, "target": real_frac, "range": [real_min, real_max],
               "real_after": 0, "other_after": len(other_rows)}
    else:
        real_rows, other_rows, bal = balance_real(pools[True], pools[False], real_frac, real_min, real_max, seed)
    samp = None
    if sample_rows is not None:
        n_bal = len(real_rows) + len(other_rows)
        share = len(real_rows) / n_bal if n_bal else 0.0
        t_real = round(sample_rows * share)
        real_rows = downsample(real_rows, t_real, seed) if t_real else []
        other_rows = downsample(other_rows, sample_rows - t_real, seed)
        samp = {"requested": sample_rows, "real_target": t_real, "other_target": sample_rows - t_real,
                "real_after": len(real_rows), "other_after": len(other_rows)}
    main_rows = sorted(real_rows + other_rows, key=lambda r: (r["id"], order[r["_src"]], r["_path"]))
    for name, c in counts.items():
        c["after_balance"] = sum(r["_src"] == name for r in real_rows + other_rows)
        if samp:
            c["after_sample"] = sum(r["_src"] == name for r in main_rows)
    train, val = split_val(main_rows, val_frac, seed)
    for name, c in counts.items():
        c["train"], c["val"] = sum(r["_src"] == name for r in train), sum(r["_src"] == name for r in val)
    replay_rows, rp = [], {"available": 0, "rows": 0, "dropped_over_max_tokens": 0, "shortfall": 0}
    if replay and replay_frac and Path(replay).exists():
        rr = read_jsonl(Path(replay))
        guard_leakage(rr, "replay", banned, excl, seed_ids=False, floor=floor)
        rp["available"] = len(rr)
        rr = [r for r, t in zip(rr, estimate_tokens(rr, tok)) if t <= max_tokens]
        rp["dropped_over_max_tokens"] = rp["available"] - len(rr)
        replay_rows = pick_replay(rr, len(train), replay_frac, seed)
        rp["rows"] = len(replay_rows)
        rp["shortfall"] = max(0, round(len(train) * replay_frac / (1 - replay_frac)) - len(replay_rows))
        rp["by_category"] = dict(sorted(Counter(r.get("category") for r in replay_rows).items()))
        rp["by_source"] = dict(sorted(Counter(r.get("source") for r in replay_rows).items()))
        rp["by_license"] = dict(sorted(Counter(r.get("license") for r in replay_rows).items()))
        replay_rows = [replay_row(r) for r in replay_rows]
    clean = lambda rs: [to_student({k: r[k] for k in ROW_KEYS}, student) for r in rs]
    train_rows = clean(train) + clean(replay_rows)
    random.Random(seed).shuffle(train_rows)
    val_rows = clean(val)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    dump = lambda fn, rs: (out / fn).write_text("".join(json.dumps(encode_tools(r)) + "\n" for r in rs))
    dump(f"sft_final_t{max_turns}{sfx}.jsonl", train_rows)
    dump(f"val_final_t{max_turns}{sfx}.jsonl", val_rows)
    n_real_main = sum(r["_src"] == "real" for r in main_rows)
    man = {
        "max_turns": max_turns, "sci_libs": sci_libs, "variant": variant, "seed": seed, "max_tokens": max_tokens, "student": student,
        "max_paths_per_item": max_paths, "val_frac": val_frac, "token_counter": tok_label,
        "tag": tag, "dropped_sources": sorted(drop), "sample_rows": samp,
        "eval_seed_floor": floor, "eval_seed_floor_modules": floor_mods,
        "per_source": {n: dict(c) for n, c in counts.items()},
        "real_balance": {**bal, "real_before": n_real_pre, "other_before": n_other_pre},
        "real_fraction_nonreplay": 0.0 if no_real or "real" in drop else round(n_real_main / max(1, len(main_rows)), 4),
        "replay": {**rp, "requested_frac": replay_frac, "fraction_of_train": round(len(replay_rows) / max(1, len(train_rows)), 4)},
        "rows": {"train": len(train_rows), "val": len(val_rows), "train_nonreplay": len(train), "val_nonreplay": len(val),
                 "total": len(train_rows) + len(val_rows)},
        "items": {"train": len({r["id"] for r in train}), "val": len({r["id"] for r in val}),
                  "total_nonreplay": len({r["id"] for r in main_rows})},
        "rows_per_item": round(len(main_rows) / max(1, len({r["id"] for r in main_rows})), 3),
        "val_item_overlap_with_train": len({r["id"] for r in train} & {r["id"] for r in val}),
        "tokens_train": percentiles([r["_tok"] for r in train] + estimate_tokens(replay_rows, tok)),
        "tokens_val": percentiles([r["_tok"] for r in val]),
        "by_source_final": dict(Counter(r["_src"] for r in main_rows)) | ({"replay": len(replay_rows)} if replay_rows else {}),
        "by_template": dict(sorted(Counter(r.get("template") or "replay" for r in train_rows).items())),
    }
    if drop_files:
        man["drop_rows"] = {"files": [str(p) for p in drop_files],
                            "id_sha_entries": sum(len(v) for v in sha_map.values()), "bare_id_entries": len(bare_ids),
                            "dropped_total": sum(c.get("dropped_listed", 0) for c in counts.values()),
                            "per_source": {n: c.get("dropped_listed", 0) for n, c in counts.items()}}
    (out / f"manifest_t{max_turns}{sfx}.json").write_text(json.dumps(man, indent=1))
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-turns", type=int, default=None, help="tool-call limit the reminder lines are computed for (convert/mix default 12, final default 16)")
    ap.add_argument("--sci-libs", action="store_true", default=None, help="rewrite the tool description to TOOL_DESCRIPTION_STATEFUL_V2 (scipy/statsmodels/sklearn); "
                    "the system prompt becomes efficient_libs unless --variant is given")
    ap.add_argument("--variant", choices=sorted(prompts.PROMPT_VARIANTS), default=None, help="system prompt variant (default efficient; efficient_libs with --sci-libs)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--old", required=True)
    c.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--old", required=True)
    m.add_argument("--new")
    m.add_argument("--selfdistill")
    m.add_argument("--out", required=True)
    m.add_argument("--exclude-ids", nargs="*", default=[], help="jsonl files; rows with split != train (or bare id strings) are refused")
    m.add_argument("--replay", help="replay jsonl (build_replay.py output); mixed into T1/T2/T3")
    m.add_argument("--replay-frac", type=float, default=0.15, help="replay share of the final set (with --replay)")
    f = sub.add_parser("final")
    f.add_argument("--max-turns", type=int, default=argparse.SUPPRESS, help="tool-call limit the reminder lines are computed for (16 or 20; default 16)")
    g = f.add_mutually_exclusive_group()
    g.add_argument("--sci-libs", dest="sci_libs", action="store_true", default=argparse.SUPPRESS,
                   help="stateful sci-libs tool description + efficient_libs prompt (the default for final)")
    g.add_argument("--no-sci-libs", dest="sci_libs", action="store_false", default=argparse.SUPPRESS)
    f.add_argument("--variant", choices=sorted(prompts.PROMPT_VARIANTS), default=argparse.SUPPRESS, help="system prompt variant (default efficient_libs)")
    for n, (d, _) in FINAL_SOURCES.items():
        f.add_argument(f"--{n.replace('_', '-')}", default=d, help=f"{n} traces jsonl (read only)")
    f.add_argument("--real-frac", type=float, default=0.35)
    f.add_argument("--real-min", type=float, default=0.30)
    f.add_argument("--real-max", type=float, default=0.40)
    f.add_argument("--replay", default="data/replay/replay.jsonl")
    f.add_argument("--replay-frac", type=float, default=0.15)
    f.add_argument("--max-paths-per-item", type=int, default=3)
    f.add_argument("--max-tokens", type=int, default=32768)
    f.add_argument("--val-frac", type=float, default=0.03)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--sample-rows", type=int, default=None, help="keep ~N non-replay rows (whole items, round-robin across templates; real and other rows sampled separately) after all filters and the real balance; train/val split after sampling")
    f.add_argument("--drop-source", action="append", default=[], metavar="NAME", help=f"skip this trace source entirely, one of {sorted(FINAL_SOURCES)} (repeatable)")
    f.add_argument("--drop-rows", action="append", default=[], metavar="FILE",
                   help="repeatable file with 'id<TAB>row_sha' lines (drop that one path only) or bare 'id' lines (drop every path of the item); matching rows are removed after normalisation and before the path cap/dedupe, counted per source as dropped_listed and recorded in the manifest (not a leakage error). row_sha is sha256(json.dumps(prompt, sort_keys=True))[:16] of the NORMALISED prompt written to the output jsonl, so the ids/shas must come from a file built by the same build (e.g. data/final_mix/sft_final_t16.jsonl, as written by sensorbench/scripts/check_answer_grounding.py)")
    f.add_argument("--no-real", action="store_true", help="same as --drop-source real; bypasses the real-fraction balancing and the real_min > 0 check")
    f.add_argument("--tag", default=None, help="output suffix: sft_final_t{N}_{tag}.jsonl, val_final_t{N}_{tag}.jsonl, manifest_t{N}_{tag}.json")
    f.add_argument("--out", required=True)
    f.add_argument("--student", choices=STUDENTS, default=None,
                   help="write rows in this student's chat-template form: qwen3.5 renames each assistant turn's reasoning to reasoning_content (turns without reasoning get an empty think block)")
    fz = f.add_mutually_exclusive_group()
    fz.add_argument("--frozen", default=None, metavar="DIR", help="frozen question set dir (default data/frozen_questions/v1 when it exists): refuse SensorBench rows that are not frozen SFT items with the frozen prompt")
    fz.add_argument("--no-frozen", action="store_true", help="turn the frozen-set guard off")
    f.add_argument("--exclude-ids", nargs="*", default=[], help="jsonl files; rows with split != train (or bare id strings) are refused")
    f.add_argument("--exclude-all-ids", nargs="*", default=DEFAULT_EXCLUDE_ALL, help="jsonl files whose every id is refused (default: eval_real, heldout_real)")
    f.add_argument("--real-items", default=REAL_TRAIN_ITEMS, help="train_real items jsonl; real traces must belong to it ('' to skip)")
    f.add_argument("--tokenizer", default=None, help="tokenizer.json path, 'chars' for chars/3.5; default: a cached Qwen tokenizer")
    a = ap.parse_args(argv)
    if a.cmd == "final":
        rel = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
        frozen = frozen_guard_dir(rel(a.frozen) if a.frozen else None, a.no_frozen)
        print(f"frozen guard: {'ON, ' + str(frozen) if frozen else 'OFF (--no-frozen or no frozen set found)'}", flush=True)
        mt = a.max_turns if a.max_turns is not None else 16
        sci = True if a.sci_libs is None else a.sci_libs
        res = final({n: rel(getattr(a, n)) for n in FINAL_SOURCES}, rel(a.out), max_turns=mt, sci_libs=sci,
                    variant=getattr(a, "variant", None),
                    real_frac=a.real_frac, real_min=a.real_min, real_max=a.real_max,
                    replay=rel(a.replay) if a.replay else None, replay_frac=a.replay_frac, max_paths=a.max_paths_per_item,
                    max_tokens=a.max_tokens, val_frac=a.val_frac, seed=a.seed, exclude_ids=[rel(p) for p in a.exclude_ids],
                    exclude_all_ids=[rel(p) for p in a.exclude_all_ids if rel(p).exists()],
                    real_items=rel(a.real_items) if a.real_items and rel(a.real_items).exists() else None, tokenizer=a.tokenizer,
                    sample_rows=a.sample_rows, drop_sources=a.drop_source, no_real=a.no_real, tag=a.tag,
                    drop_rows=[rel(p) for p in a.drop_rows], frozen=frozen, student=a.student)
        res = {"out": str(rel(a.out)), "max_turns": mt, "sci_libs": sci, "rows": res["rows"], "items": res["items"],
               "real_fraction_nonreplay": res["real_fraction_nonreplay"], "replay": res["replay"], "token_counter": res["token_counter"],
               "tokens_train": res["tokens_train"], "val_item_overlap_with_train": res["val_item_overlap_with_train"]}
    else:
        fmt = dict(max_turns=a.max_turns or MAX_TURNS, variant=a.variant or ("efficient_libs" if a.sci_libs else "efficient"),
                   sci_libs=bool(a.sci_libs))
        if a.cmd == "convert":
            rows = read_jsonl(Path(a.old))
            conv = [c for c in (convert(r, **fmt) for r in rows) if c is not None]
            bad = [r["id"] for r in conv if check_t12all(r, **fmt)]
            if bad:
                raise SystemExit(f"{len(bad)} converted rows fail validation, e.g. {bad[:3]}")
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text("".join(json.dumps(encode_tools(r)) + "\n" for r in conv))
            res = {"in": len(rows), "converted": len(conv), "dropped_over_max_calls": len(rows) - len(conv), **fmt}
        else:
            res = {k: {"rows": v["rows"], "by_source": v["by_source"]} for k, v in mix(
                Path(a.old), Path(a.new) if a.new else None, Path(a.selfdistill) if a.selfdistill else None,
                Path(a.out), [Path(p) for p in a.exclude_ids],
                replay=Path(a.replay) if a.replay else None, replay_frac=a.replay_frac, **fmt).items()}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
