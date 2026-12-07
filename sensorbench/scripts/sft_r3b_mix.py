"""SFT r3b training mix: the r3 mix plus error-recovery episodes, with replay kept at REPLAY_SHARE of the rows.

    python -m sensorbench.scripts.sft_r3b_mix build

Recovered episodes are Qwen3.8 teacher episodes that the r3 filter dropped for errors_gt1, no_approach_change or
no_verification but that still end correct, with at most MAX_RECOVERED_ERRORS tool errors and no loop-like turn
(loop_reason). An episode is dropped as a whole, never one turn. Recovered rows are taken from the full 1,679 sampled
episodes (runs/sft_r3/api and api_w1); the r3 rows are kept unchanged. Replay rows come from the r3 replay pool and
habit filter (sft_r3_mix.habit_reason). No template may exceed TEMPLATE_CAP of the rows.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private
WHITE = ROOT.parent  # runs/ sits beside halo-private
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.eval.run_eval import heldout_set, is_heldout  # noqa: E402
from sensorbench.grader import episode_stats  # noqa: E402
from sensorbench.scripts import compare_models, sft_r3_traces as T  # noqa: E402
from sensorbench.scripts import sft_r3_mix as R3  # noqa: E402
from sensorbench.scripts.check_train_dataset import check_file, check_rows  # noqa: E402
from sensorbench.scripts import teacher_traces  # noqa: E402

R3_TRACES = T.TRACES
R3_MIX = ROOT / "data" / "sft_r3" / "train" / "sft_r3_mix.jsonl"
SOURCE_EPISODES = [T.OUT_ROOT / T.MODEL / "trajectories.jsonl", T.OUT_W1 / T.MODEL / "trajectories.jsonl"]
OUT_DIR = ROOT / "data" / "sft_r3b"
OUT = OUT_DIR / "sft_r3b_mix.jsonl"
REPORT = OUT_DIR / "build_report.json"
STATS = OUT_DIR / "stats.json"
EVAL_REASONING = T.RL_C1
RECOVERY_VERDICTS = ("errors_gt1", "no_approach_change", "no_verification")
MAX_RECOVERED_ERRORS = 4
LINE_UNIQUE_MIN = 0.5
PARAGRAPH_SIMILAR = 0.9
REPLAY_SHARE = R3.REPLAY_SHARE
REPLAY_SEED = R3.REPLAY_SEED
TEMPLATE_CAP = 0.06
TARGET_ERROR_SHARE = 0.20


def unique_line_ratio(text: str) -> float:
    lines = [ln.strip().casefold() for ln in text.splitlines() if ln.strip()]
    return len(set(lines)) / len(lines) if lines else 1.0


def paragraphs(text: str) -> list[str]:
    norm = (" ".join(p.split()).casefold() for p in re.split(r"\n\s*\n", text))
    return [p for p in norm if p]


def is_similar(a: str, b: str) -> bool:
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return (matcher.real_quick_ratio() >= PARAGRAPH_SIMILAR and matcher.quick_ratio() >= PARAGRAPH_SIMILAR
            and matcher.ratio() >= PARAGRAPH_SIMILAR)


def loop_reason(view: dict) -> str | None:
    """The loop-like test on one episode (its turns' reasoning and its code cells). None when the episode is clean.

    Three rules, first match wins: a turn's reasoning whose unique-line ratio is below LINE_UNIQUE_MIN; a reasoning
    paragraph similar (SequenceMatcher ratio >= PARAGRAPH_SIMILAR) to an earlier paragraph of the same episode, after
    whitespace and case normalization; a code cell identical (after whitespace normalization) to an earlier cell.
    """
    turns = view["reasoning"]
    if any(unique_line_ratio(t) < LINE_UNIQUE_MIN for t in turns):
        return "line_repeat"
    seen: list[str] = []
    for text in turns:
        for para in paragraphs(text):
            if any(is_similar(para, prev) for prev in seen):
                return "paragraph_repeat"
            seen.append(para)
    codes = [T.norm_code(c["code"]) for c in view["calls"] if c["code"]]
    if len(set(codes)) < len(codes):
        return "code_repeat"
    return None


def recovery_candidate(rec: dict) -> tuple[str | None, dict]:
    """(None, view) when a dropped episode qualifies for recovery; else (reason, view)."""
    reason, view = T.episode_verdict(rec)
    if reason not in RECOVERY_VERDICTS:
        return f"not_recoverable:{reason or 'kept'}", view
    if not T.is_correct(rec):  # unreachable through episode_verdict (it returns "incorrect" first); kept as a guard
        return "incorrect", view
    errors = sum(c["error"] for c in view["calls"])
    if errors > MAX_RECOVERED_ERRORS:
        return "errors_gt4", view
    loop = loop_reason(view)
    if loop:
        return f"loop:{loop}", view
    return None, view


def collect_candidates(episodes: list[dict], items: dict[str, dict], heldout: set[str]) -> tuple[dict, Counter]:
    """Best candidate episode per item (T.episode_key order) and the reason counts over all dropped episodes."""
    reasons: Counter = Counter()
    best: dict[str, tuple] = {}
    for rec in episodes:
        if rec.get("id") not in items:
            reasons["outside_items"] += 1
            continue
        if is_heldout(rec.get("template"), heldout):
            raise SystemExit(f"held-out template in eval episodes: {rec.get('id')} {rec.get('template')}")
        reason, view = recovery_candidate(rec)
        reasons[reason or "recovered_candidate"] += 1
        if reason is None:
            key = T.episode_key(rec, view)
            if rec["id"] not in best or key < best[rec["id"]][0]:
                best[rec["id"]] = (key, rec)
    return best, reasons


def habit_pool(source: list[dict], exclude_ids: set[str], heldout: set[str]) -> tuple[list[dict], Counter]:
    """The r3 replay pool: q35 v3 rows that pass the habit filter, not already a new trace, not held out."""
    reasons: Counter = Counter()
    pool = []
    for row in source:
        if row["id"] in exclude_ids:
            reasons["id_in_new_traces"] += 1
            continue
        reason = R3.habit_reason(row["prompt"])
        if reason is None and is_heldout(row.get("template"), heldout):
            reason = "heldout_template"
        reasons[reason or "pass"] += 1
        if reason is None:
            pool.append(row)
    return pool, reasons


def error_share(rows: list[dict]) -> dict:
    """Tool errors over tool calls, with grader.episode_stats (the eval's n_errors and n_tool_calls)."""
    calls = errors = 0
    for row in rows:
        stats = episode_stats(row["prompt"])
        calls += stats["n_tool_calls"]
        errors += stats["n_errors"]
    return {"tool_calls": calls, "tool_errors": errors, "error_share": round(errors / calls, 4) if calls else None}


def reasoning_chars(messages: list[dict]) -> list[int]:
    """Reasoning characters per assistant turn that carries reasoning (both reasoning keys)."""
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            text = m.get("reasoning_content") or m.get("reasoning") or ""
            out.append(len(text))
    return out


def percentiles(xs: list[int]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)

    def pick(q: float) -> int:
        return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]

    return {"n": len(s), "median": statistics.median(s), "p90": pick(0.90), "p99": pick(0.99), "max": s[-1]}


def cap_select(candidates: list[dict], taken: Counter, cap: int) -> list[dict]:
    """Candidates in order, skipping any whose template already holds `cap` rows."""
    out = []
    count = Counter(taken)
    for row in candidates:
        if count[row["template"]] < cap:
            count[row["template"]] += 1
            out.append(row)
    return out


def build(out: Path = OUT, report: Path = REPORT, stats_path: Path = STATS,
          replay_share: float = REPLAY_SHARE, seed: int = REPLAY_SEED) -> dict:
    heldout = heldout_set()
    base = [json.loads(line) for line in R3_TRACES.read_text().splitlines() if line.strip()]
    check_rows(base, heldout)
    base_ids = {r["id"] for r in base}
    if len(base_ids) != len(base):
        raise SystemExit("duplicate ids in the r3 traces")
    items = {r["id"]: r for r in T.require_items()}
    episodes: list[dict] = []
    for path in SOURCE_EPISODES:
        episodes += compare_models.read_jsonl(path)
    if len(episodes) != 1679:
        raise SystemExit(f"expected 1,679 sampled episodes, found {len(episodes)}")

    best, cand_reasons = collect_candidates(episodes, items, heldout)
    recovered = []
    for item_id in sorted(best):
        _, rec = best[item_id]
        recovered.append(teacher_traces.sft_row(items[item_id], T.clean_messages(rec["messages"]), T.TEACHER,
                                                stateful=True, sci_libs=True))

    # Per-template cap on the whole mix: the cap is a share of the final row count, so solve for it by iteration.
    source = [json.loads(line) for line in R3.SRC.read_text().splitlines() if line.strip()]
    pool, pool_reasons = habit_pool(source, base_ids | {r["id"] for r in recovered}, heldout)
    fixed = Counter(r["template"] for r in base)
    total = len(base)
    for _ in range(50):
        cap = math.floor(TEMPLATE_CAP * total)
        new_rows = cap_select(recovered, fixed, cap)
        n_new = len(base) + len(new_rows)
        n_replay = round(n_new * replay_share / (1 - replay_share))
        if n_replay > len(pool):
            raise SystemExit(f"replay pool has {len(pool)} rows, needs {n_replay}")
        rng = random.Random(seed)
        pick = rng.sample(sorted(pool, key=lambda r: r["id"]), n_replay)
        replay = cap_select(pick, fixed | Counter(r["template"] for r in new_rows), cap)
        new_total = n_new + len(replay)
        if new_total == total:
            break
        total = new_total
    else:
        raise SystemExit("per-template cap did not converge")

    rows = base + new_rows + replay
    check_rows(rows, heldout)
    templates = Counter(r["template"] for r in rows)
    shares = {t: round(n / len(rows), 4) for t, n in templates.most_common()}
    if max(templates.values()) > cap:
        raise SystemExit(f"template over cap: {templates.most_common(1)} cap {cap}")
    rng.shuffle(rows)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    guard_rows = check_file(out)
    guard_verdict = f"PASS: {guard_rows} rows, no held-out template"

    err_all = error_share(rows)
    err_base = error_share(base)
    err_new = error_share(new_rows)
    err_replay = error_share(replay)
    think_mix = reasoning_chars([m for r in rows for m in r["prompt"]])
    eval_episodes = compare_models.read_jsonl(EVAL_REASONING) if EVAL_REASONING.exists() else []
    eval_think = [c for ep in eval_episodes for c in reasoning_chars(ep.get("messages") or [])]
    stats = {
        "mix": {"rows": len(rows), "r3_rows": len(base), "recovered_rows": len(new_rows),
                "replay_rows": len(replay), "replay_share": round(len(replay) / len(rows), 4)},
        "think_chars_per_assistant_turn": {"new_mix": percentiles(think_mix),
                                           "eval_rl_c1": percentiles(eval_think)},
        "tool_error_share": {"all": err_all, "r3_base": err_base, "recovered": err_new, "replay": err_replay},
        "templates": {"cap_share": TEMPLATE_CAP, "cap_rows": cap, "distinct": len(templates),
                      "top5": list(shares.items())[:5]},
    }
    report_obj = {
        "out": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "counts": {"episodes_sampled": len(episodes), "items": len(items),
                   "r3_rows": len(base), "recovered_rows_available": len(recovered),
                   "recovered_rows_used": len(new_rows), "replay_rows": len(replay),
                   "rows_total": len(rows), "replay_pool": len(pool)},
        "candidate_reasons": dict(cand_reasons), "replay_pool_reasons": dict(pool_reasons),
        "caps": {"template_cap_share": TEMPLATE_CAP, "template_cap_rows": cap, "replay_share": replay_share,
                 "replay_seed": seed, "max_recovered_errors": MAX_RECOVERED_ERRORS},
        "template_shares": shares, "tool_error_share": stats["tool_error_share"],
        "target_error_share": TARGET_ERROR_SHARE, "guard_verdict": guard_verdict,
        "think_chars": stats["think_chars_per_assistant_turn"],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(report_obj, indent=1) + "\n")
    stats_path.write_text(json.dumps(stats, indent=1) + "\n")
    return report_obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["build"])
    parser.parse_args(argv)
    print(json.dumps(build(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
