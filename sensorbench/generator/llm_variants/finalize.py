"""Step 5 (finalize): consensus answer keys + SFT traces + stats.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.generator.llm_variants.finalize \
        --questions data/new_types/questions_raw.jsonl --raw data/new_types/solver_raw/full.jsonl \
        --judged data/new_types/kinds_judged.json --out data/new_types

A question is KEPT only if both solvers' parsed final answers agree within the grader tolerance (grader.grade both
ways). The agreed value is the answer key. A KIND is kept only if >= 50% of its questions reach agreement.
For each kept question the shorter correct trace (fewest tool calls; tie: fewer completion tokens, then the first
solver) becomes an SFT row in exactly the build_sft_mix ROW_KEYS schema; assistant turns keep their hidden reasoning
in a separate ``reasoning`` field (reviewer change). Outputs:
  items.jsonl        question, files ref, answer key, kind, provenance
  sft_traces.jsonl   ROW_KEYS trace rows (loadable by build_sft_mix.py final with the leakage guard ON)
  stats.json         per-kind agreement, kept/dropped, reasoning + cost stats
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.env import tool_schema  # noqa: E402
from sensorbench.grader import grade  # noqa: E402
from sensorbench.generator.llm_variants import common as C  # noqa: E402

ROW_KEYS = ["prompt", "tools", "id", "template", "family", "tier", "generated_with"]
MIN_KIND_AGREEMENT = 0.5


def answer_dict(q: dict, parsed: dict | None) -> dict | None:
    if not parsed or "value" not in parsed:
        return None
    return {"type": q["answer_type"], "tol": q.get("tol"), "value": parsed["value"],
            "unit": q.get("unit") if q.get("unit") is not None else parsed.get("unit")}


def _well_typed(q: dict, ans: dict) -> bool:
    """A solver's value must have the question's answer type; a text reply to a numeric question is a disagreement."""
    v = ans.get("value")
    if q["answer_type"] in ("int", "float"):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if q["answer_type"] == "list[str]":
        return isinstance(v, list)
    return isinstance(v, str)


def agree(q: dict, a: dict | None, b: dict | None) -> bool:
    """Both parsed answers match each other within the grader tolerance (checked both directions)."""
    if a is None or b is None:
        return False
    if not (_well_typed(q, a) and _well_typed(q, b)):
        return False
    return grade(a, answer_dict(q, b)) == 1.0 and grade(b, answer_dict(q, a)) == 1.0


def n_calls(messages) -> int:
    return sum(len(m.get("tool_calls") or []) for m in (messages or []) if m.get("role") == "assistant")


def finalize(questions: list[dict], raw: list[dict], out: Path, models: list[str]) -> dict:
    by_q: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in raw:
        by_q[r["qid"]][r["model"]] = r
    per_kind: dict[str, dict] = defaultdict(lambda: {"n": 0, "agree": 0, "kept": 0})
    items, traces = [], []
    for q in questions:
        recs = by_q.get(q["qid"], {})
        per_kind[q["kind"]]["n"] += 1  # unsolved (budget/failure) questions count in n, so they lower the kind's rate
        if any(m not in recs for m in models):
            continue
        parsed = {m: recs[m].get("parsed") for m in models}
        ok = agree(q, parsed[models[0]], parsed[models[1]])
        if not ok:
            continue
        per_kind[q["kind"]]["agree"] += 1
        key_model = models[0]  # the agreed value is the answer key (first solver's parsed value)
        key = answer_dict(q, parsed[key_model])
        # shorter correct trace: fewest tool calls, then fewer completion tokens, then first solver
        cand = [m for m in models if recs[m].get("messages") and recs[m].get("completed")]
        if not cand:
            continue
        kept_model = min(cand, key=lambda m: (n_calls(recs[m]["messages"]), recs[m]["completion_tokens"], models.index(m)))
        msgs = recs[kept_model]["messages"]
        row = {k: None for k in ROW_KEYS}
        row.update({"prompt": msgs, "tools": tool_schema(True, True), "id": q["id"], "template": q["template"],
                    "family": q["family"], "tier": q["tier"], "generated_with": kept_model})
        traces.append(row)
        per_kind[q["kind"]]["kept"] += 1
        items.append({
            "id": q["id"], "qid": q["qid"], "kind": q["kind"], "template": q["template"], "family": q["family"],
            "tier": q["tier"], "question": q["question"], "prompt": q["prompt"], "files": q["files"],
            "data_root": q["data_root"], "source": q["source"], "source_item_id": q["source_item_id"],
            "source_seed": q["source_seed"], "answer": key,
            "provenance": {
                "kind": q["kind"], "kind_source": "llm_variants (DeepSeek-V4-Pro authored, leakage-judged)",
                "source_item_id": q["source_item_id"], "source": q["source"], "source_seed": q["source_seed"],
                "seed_floor_ok": (q["source_seed"] or 0) < C.EVAL_SEED_FLOOR and C.id_seed(q["id"]) < C.EVAL_SEED_FLOOR,
                "solvers": {m: {"value": (parsed[m] or {}).get("value"), "unit": (parsed[m] or {}).get("unit"),
                                "n_tool_calls": recs[m]["n_tool_calls"], "completed": recs[m]["completed"],
                                "usd": recs[m]["usd"]} for m in models},
                "agreement": "both solvers within grader tolerance",
                "kept_trace_model": kept_model, "kept_trace_tool_calls": n_calls(msgs),
                "reasoning_kept_in_field": True,
            },
        })
    # kind-level keep/drop
    kind_stats = {}
    for kind, st in per_kind.items():
        rate = st["agree"] / st["n"] if st["n"] else 0.0
        kind_stats[kind] = {**st, "agreement_rate": round(rate, 4), "kept": rate >= MIN_KIND_AGREEMENT}
    kept_kinds = {k for k, s in kind_stats.items() if s["kept"]}
    items = [it for it in items if it["kind"] in kept_kinds]
    kept_qids = {it["qid"] for it in items}
    traces = [t for t in traces if t["id"] in kept_qids]
    # safety: re-run the train-side leakage guards on every output row
    banned = C.forbidden_templates()
    for it in items:
        assert it["template"] not in banned and C.id_seed(it["id"]) < C.EVAL_SEED_FLOOR
    for t in traces:
        assert list(t.keys()) == ROW_KEYS and C.id_seed(t["id"]) < C.EVAL_SEED_FLOOR and t["template"] not in banned
    C.write_jsonl(out / "items.jsonl", items)
    C.write_jsonl(out / "sft_traces.jsonl", traces)
    # stats
    reas_turns = sum(r.get("reasoning_turns", 0) for rs in by_q.values() for r in rs.values())
    reas_tok = sum(r.get("reasoning_tokens", 0) for rs in by_q.values() for r in rs.values())
    assistant_turns = sum(1 for rs in by_q.values() for r in rs.values()
                          for m in (r.get("messages") or []) if m.get("role") == "assistant")
    stats = {
        "min_kind_agreement": MIN_KIND_AGREEMENT,
        "questions": len(questions),
        "questions_solved_by_both": sum(1 for q in questions if all(m in by_q.get(q["qid"], {}) for m in models)),
        "questions_agreed": sum(st["agree"] for st in per_kind.values()),
        "kinds_total": len(per_kind), "kinds_kept": len(kept_kinds),
        "kinds_dropped": sorted(k for k, s in kind_stats.items() if not s["kept"]),
        "per_kind": kind_stats,
        "items_written": len(items), "traces_written": len(traces),
        "usd_by_model": {m: round(sum(r["usd"] for rs in by_q.values() for r in rs.values() if r["model"] == m), 5)
                         for m in models},
        "usd_total": round(sum(r["usd"] for rs in by_q.values() for r in rs.values()), 5),
        "reasoning": {
            "returned": reas_turns > 0 or reas_tok > 0,
            "assistant_turns": assistant_turns,
            "turns_with_reasoning": reas_turns,
            "reasoning_tokens_reported": reas_tok,
            "mean_reasoning_tokens_per_assistant_turn": round(reas_tok / assistant_turns, 2) if assistant_turns else 0.0,
        },
    }
    kept_calls, kept_errs, kept_reas_chars, kept_turns = [], 0, 0, 0
    for t in traces:
        kept_calls.append(n_calls(t["prompt"]))
        kept_turns += sum(1 for m in t["prompt"] if m.get("role") == "assistant")
        kept_reas_chars += sum(len(m.get("reasoning") or "") for m in t["prompt"] if m.get("role") == "assistant")
        rec = by_q[t["id"]][t["generated_with"]]
        kept_errs += int(rec.get("n_errors", 0))
    stats["kept_traces"] = {
        "traces": len(traces),
        "tool_calls_mean": round(sum(kept_calls) / len(kept_calls), 3) if kept_calls else 0.0,
        "tool_calls_hist": dict(sorted(Counter(kept_calls).items())),
        "tool_errors_total": kept_errs,
        "tool_error_rate_per_call": round(kept_errs / sum(kept_calls), 4) if sum(kept_calls) else 0.0,
        "reasoning_chars_mean_per_assistant_turn": round(kept_reas_chars / kept_turns, 1) if kept_turns else 0.0,
        "generated_with": dict(Counter(t["generated_with"] for t in traces)),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(C.NEW_TYPES / "questions_raw.jsonl"))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--judged", default=str(C.NEW_TYPES / "kinds_judged.json"))
    ap.add_argument("--out", default=str(C.NEW_TYPES))
    ap.add_argument("--models", default=",".join(["zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Pro-0813"]))
    args = ap.parse_args(argv)
    questions = C.read_jsonl(Path(args.questions))
    raw = C.read_jsonl(Path(args.raw))
    stats = finalize(questions, raw, Path(args.out), [m.strip() for m in args.models.split(",") if m.strip()])
    print(json.dumps({k: v for k, v in stats.items() if k != "per_kind"}, indent=1))
    return stats


if __name__ == "__main__":
    main()
