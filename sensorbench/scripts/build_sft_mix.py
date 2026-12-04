"""Build the SFT datasets for the next batch, all in t12all form.

t12all = 12 max tool turns, stateful sandbox tool description, `efficient` system prompt, `[tool calls left: N]`
line on every tool result, forced final answer at the limit.

  convert  old teacher traces (default prompt, stateless tool, no reminders) -> t12all rows
  mix      write T1 / T2 / T3 (+ manifests) under --out

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai python \
        sensorbench/scripts/build_sft_mix.py mix --old data/sensorbench/sft_traces.jsonl \
        --new data/sensorbench_v2/teacher_out/sft_traces.jsonl \
        --selfdistill data/sensorbench_v2/selfdistill/sft_selfdistill.jsonl --out data/sensorbench_v2/sft

T1 = converted old + new teacher; T2 = converted old + self-distilled; T3 = T1 + self-distilled (teacher wins on
id collision). Held-out templates and any id in an eval/unseen split are refused. No network, no paid calls.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench import prompts  # noqa: E402
from sensorbench.env import calls_left, reminder_line, tool_schema, with_reminder  # noqa: E402

MAX_TURNS = 12
SYSTEM = prompts.PROMPT_VARIANTS["efficient"]
ROW_KEYS = ["prompt", "tools", "id", "template", "family", "tier", "generated_with"]


def n_tool_calls(row: dict) -> int:
    return sum(len(m.get("tool_calls") or []) for m in row["prompt"] if m.get("role") == "assistant")


def convert(row: dict, max_turns: int = MAX_TURNS, variant: str = "efficient", sci_libs: bool = False) -> dict | None:
    """Old trace -> t<max_turns>all row (system prompt = PROMPT_VARIANTS[variant], tool description stateful, or the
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
            m["content"] = with_reminder(m["content"], calls_left(replies, max_turns, True))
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS, help="tool-call limit the reminder lines are computed for (12/16/20)")
    ap.add_argument("--sci-libs", action="store_true", help="rewrite the tool description to TOOL_DESCRIPTION_STATEFUL_V2 (scipy/statsmodels/sklearn); "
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
    a = ap.parse_args(argv)
    fmt = dict(max_turns=a.max_turns, variant=a.variant or ("efficient_libs" if a.sci_libs else "efficient"), sci_libs=a.sci_libs)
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
