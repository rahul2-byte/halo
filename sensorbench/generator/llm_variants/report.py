"""Build runs/new_types_report.md from the pipeline outputs (kinds, judge, questions, stats, items, spend log).

    uv run --offline --no-project --python 3.12 python -m sensorbench.generator.llm_variants.report
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.generator.llm_variants import common as C  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RUNS / "new_types_report.md"))
    ap.add_argument("--data", default=str(C.NEW_TYPES))
    args = ap.parse_args(argv)
    data = Path(args.data)
    raw = json.loads((data / "kinds_raw.json").read_text())
    judged = json.loads((data / "kinds_judged.json").read_text())
    stats = json.loads((data / "stats.json").read_text())
    items = C.read_jsonl(data / "items.jsonl")
    rejected = C.read_jsonl(data / "rejected_kinds.jsonl")
    questions = C.read_jsonl(data / "questions_raw.jsonl")
    jobs = list({j["job_id"]: j for j in json.loads((C.RUNS / "jobs.json").read_text())
                 if j.get("task") == "new-types-variety"}.values())  # aborted attempts share a job_id: keep the last
    spend = [s for s in json.loads((C.RUNS / "spend.json").read_text())
             if "new_types" in s.get("what", "") or "newtypes" in s.get("what", "")]
    total_usd = round(sum(s["usd"] for s in spend), 5)

    per_kind = stats["per_kind"]
    kept = sorted(k for k, s in per_kind.items() if s["kept"])
    dropped = stats["kinds_dropped"]
    lines = []
    lines.append("# New question types (llm_variants) — variety expansion report")
    lines.append("")
    lines.append(f"- Authoring model: `{raw['model']}` on {raw['provider']}; proposed {raw['raw_count']} kinds, "
                 f"{raw['kept']} structurally valid.")
    lines.append(f"- Leakage judge: `{judged['judge_model']}` (LLM similarity vs the 7 held-out question-text skeletons) "
                 f"+ keyword filter. Kept {judged['n_kept']}, rejected {judged['n_rejected']} of {judged['n_input']}.")
    lines.append(f"- Questions instantiated: {len(questions)} on train-split files only "
                 f"(v3 train seeds < 1e6 + train_real); sources: "
                 f"{dict(Counter(q['source'] for q in questions))}.")
    lines.append(f"- Solvers: {', '.join(stats['usd_by_model'])} in the t16libs env (max_turns 16, stateful, sci_libs, "
                 f"efficient_libs, turn reminders, forced final), temp 0.7 / top_p 0.8 / max_tokens 2048, seed 0.")
    lines.append(f"- Consensus: {stats['questions_agreed']}/{stats['questions_solved_by_both']} solved-by-both questions "
                 f"agreed within the grader tolerance. Kinds kept (>= {stats['min_kind_agreement']:.0%} agreement): "
                 f"**{stats['kinds_kept']}/{stats['kinds_total']}** -> **{len(items)} items / traces** written.")
    lines.append(f"- Reasoning: returned={stats['reasoning']['returned']}, "
                 f"turns_with_reasoning={stats['reasoning']['turns_with_reasoning']}/{stats['reasoning']['assistant_turns']}, "
                 f"mean reasoning tokens/assistant turn={stats['reasoning']['mean_reasoning_tokens_per_assistant_turn']} "
                 f"(kept in the `reasoning` field of every assistant turn in solver_raw and sft_traces.jsonl).")
    lines.append(f"- Paid cost (Nebius): **${total_usd}** across {len(spend)} logged batches "
                 f"(jobs.json task `new-types-variety`: {len(jobs)} entries, all DONE). Cap was $15.")
    lines.append("")
    lines.append("## Agreement rate per kind")
    lines.append("")
    lines.append("| kind | n | agreed | rate | kept |")
    lines.append("|---|---|---|---|---|")
    for k in sorted(per_kind):
        s = per_kind[k]
        lines.append(f"| {k} | {s['n']} | {s['agree']} | {s['agreement_rate']:.2f} | {'yes' if s['kept'] else 'NO'} |")
    lines.append("")
    kt = stats["kept_traces"]
    lines.append("## Kept SFT traces (fewest tool calls among the agreeing solvers)")
    lines.append("")
    lines.append(f"- traces: {kt['traces']}; generated with: {kt['generated_with']}")
    lines.append(f"- tool calls per trace: mean {kt['tool_calls_mean']}; histogram {kt['tool_calls_hist']}")
    lines.append(f"- tool errors: {kt['tool_errors_total']} total = {kt['tool_error_rate_per_call']:.2%} of tool calls")
    lines.append(f"- reasoning length: mean {kt['reasoning_chars_mean_per_assistant_turn']} characters per assistant turn "
                 "(stored in the `reasoning` field, not in content)")
    lines.append("")
    lines.append("## Held-out similarity check (rejections)")
    lines.append("")
    lines.append(f"{len(rejected)} kinds rejected before instantiation; reasons (keyword filter / LLM judge):")
    lines.append("")
    for r in rejected:
        why = (f"keyword {r['keyword_hits']}" if r.get("keyword_hits")
               else f"LLM judge: same task as {r.get('judge_heldout_ids')} — {r.get('judge_reason')}")
        lines.append(f"- `{r['kind_id']}` ({r.get('name')}): {why}")
    if raw.get("structurally_rejected"):
        lines.append("")
        lines.append("Structurally invalid proposals (not sent to the judge):")
        for r in raw["structurally_rejected"]:
            lines.append(f"- `{r['kind_id']}`: {r['reason']}")
    lines.append("")
    lines.append("## 5 example questions (kept kinds)")
    lines.append("")
    step = max(1, len(items) // 5)
    for it in items[::step][:5]:
        lines.append(f"- **{it['kind']}** (`{it['id']}`, answer `{json.dumps(it['answer']['value'])[:80]}`): "
                     + it["question"].replace("\n", " ")[:600])
        lines.append("")
    lines.append("## Known limitations")
    lines.append("")
    lines.append("- Agreement is consensus between two solvers, not checked against ground truth. Traces are only as correct "
                 "as the two solvers were together.")
    lines.append("- The metric picker takes the first numeric column that is not the time or asset column, so date parts "
                 "(for example `year`) can be used as a metric; the questions are deterministic but some read oddly.")
    lines.append("- Rendered questions wrap `{asset}` in backticks twice (cosmetic; the solvers saw the same text).")
    lines.append("")
    lines.append("## Batches (runs/jobs.json, task new-types-variety)")
    lines.append("")
    for j in jobs:
        lines.append(f"- `{j['job_id']}` — {j['what']}; cap ${j['cost_cap_usd']}, cost ${j['cost_usd']}, {j['status']}.")
    lines.append("")
    lines.append("## Outputs")
    lines.append("")
    lines.append(f"- items: `{data / 'items.jsonl'}` ({len(items)} rows)")
    lines.append(f"- traces: `{data / 'sft_traces.jsonl'}` ({stats['traces_written']} rows, ROW_KEYS schema, "
                 "`reasoning` kept on assistant turns)")
    lines.append(f"- raw solver records: `{data / 'solver_raw'}`; questions: `{data / 'questions_raw.jsonl'}`; "
                 f"kinds: `{data / 'kinds_raw.json'}`, `{data / 'kinds_judged.json'}`; rejected: `{data / 'rejected_kinds.jsonl'}`")
    lines.append(f"- stats: `{data / 'stats.json'}`")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(json.dumps({"report": args.out, "kinds_kept": stats["kinds_kept"], "items": len(items), "usd": total_usd}))
    return {"report": args.out}


if __name__ == "__main__":
    main()
