"""Answer-key audit report: audit teacher_attempts.jsonl files vs the answer key -> data/audit/report.md.

Reads, for every set <name> with <audit-dir>/<name>_out/teacher_attempts.jsonl (written by
teacher_traces.py, see runs/run_audit.sh):
  <audit-dir>/<name>.jsonl                  the items (id -> row, incl. `audit_template` and `answer`)
  <audit-dir>/<name>_out/teacher_attempts.jsonl   one row per attempt (id, status, accepted, messages, tokens)
  <audit-dir>/<name>_out/teacher_summary.json     optional, for the estimated cost of the set

A disagreement is an attempt that is neither accepted nor an infra/error status
(status in {wrong, incomplete, duplicate_path}; errors = {api, sandbox, auth, budget}).
Per template it lists attempts, agreement % (accepted / non-error attempts) and the disagreeing
item ids with the auditing model's final answer vs our key.

Where the values come from: teacher_traces.py does NOT store the answer key or the parsed model
answer in teacher_attempts.jsonl (only id/status/objective/messages/tokens). This report joins the
key from <name>.jsonl by item id (the same `answer` dict the grader uses), and parses the model's
final answer out of the last assistant message with sensorbench.grader.parse_final_answer
(the `FINAL_ANSWER: {...}` line). run_eval.py's trajectories.jsonl does store `gold` per record,
if you ever need the key from an eval-side artifact instead.

    uv run --no-project --python 3.12 python -m sensorbench.scripts.audit_report \
        --audit-dir data/audit --out data/audit/report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench.grader import parse_final_answer  # noqa: E402

ERROR_STATUSES = {"api", "sandbox", "auth", "budget"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_assistant_text(messages) -> str | None:
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            return m.get("content")
    return None


def fmt_answer(parsed: dict | None, raw: str | None) -> str:
    if parsed is not None:
        u = parsed.get("unit")
        return f"{parsed.get('value')!r}" + (f" {u}" if u else "")
    text = (raw or "").strip().splitlines()
    tail = text[-1][:160] if text else ""
    return f"(no FINAL_ANSWER line; last line: {tail!r})"


def fmt_key(answer) -> str:
    if isinstance(answer, dict) and "value" in answer:
        u = answer.get("unit")
        s = f"{answer.get('value')!r}" + (f" {u}" if u else "")
        extra = {k: v for k, v in answer.items() if k not in ("value", "unit")}
        return s + (f"  [{extra}]" if extra else "")
    return repr(answer)


def report_set(audit: Path, name: str) -> tuple[list[str], dict]:
    items_path = audit / f"{name}.jsonl"
    att_path = audit / f"{name}_out" / "teacher_attempts.jsonl"
    items = {r["id"]: r for r in read_jsonl(items_path)}
    attempts = read_jsonl(att_path)
    summary_path = audit / f"{name}_out" / "teacher_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    per_template: dict[str, list[dict]] = defaultdict(list)
    for a in attempts:
        t = a.get("template") or items.get(a["id"], {}).get("audit_template") or "(unknown)"
        per_template[t].append(a)

    lines: list[str] = []
    stats = {"attempts": len(attempts), "errors": 0, "disagreements": 0, "not_attempted": 0}
    lines.append(f"## set `{name}` — {len(items)} items, {len(attempts)} attempts "
                 f"(model {attempts[0].get('model') if attempts else 'n/a'})")
    if summary:
        tr = summary.get("this_run", {})
        lines.append(f"estimated cost this run: ${tr.get('usd_estimated', summary.get('est_cost_usd'))} "
                     f"(cap ${tr.get('max_usd')}); tokens {summary.get('prompt_tokens')}+{summary.get('completion_tokens')}")
    if not attempts:
        lines.append("no attempts recorded yet.")
        return lines, stats

    lines.append("")
    lines.append("| template | attempts | errors | agreement | disagreements |")
    lines.append("|---|---|---|---|---|")
    for t in sorted(per_template):
        rows = per_template[t]
        errs = [a for a in rows if a.get("status") in ERROR_STATUSES]
        good = [a for a in rows if a.get("status") not in ERROR_STATUSES]
        acc = sum(1 for a in good if a.get("accepted"))
        dis = [a for a in good if not a.get("accepted")]
        stats["errors"] += len(errs)
        stats["disagreements"] += len(dis)
        agr = f"{100 * acc / len(good):.1f}%" if good else "n/a"
        lines.append(f"| `{t}` | {len(rows)} | {len(errs)} | {agr} ({acc}/{len(good)}) | {len(dis)} |")
    total_good = len(attempts) - stats["errors"]
    acc_all = sum(1 for a in attempts if a.get("accepted"))
    lines.append(f"| **all** | {len(attempts)} | {stats['errors']} | "
                 f"{100 * acc_all / total_good:.1f}% ({acc_all}/{total_good}) | {stats['disagreements']} |")

    attempted = {a["id"] for a in attempts}
    not_attempted = sorted(set(items) - attempted)
    stats["not_attempted"] = len(not_attempted)
    if not_attempted:
        lines.append("")
        lines.append(f"not attempted ({len(not_attempted)}): " + ", ".join(f"`{i}`" for i in not_attempted[:40])
                     + (" ..." if len(not_attempted) > 40 else ""))

    lines.append("")
    lines.append("### disagreements (model final answer vs our key)")
    any_dis = False
    for t in sorted(per_template):
        for a in per_template[t]:
            if a.get("status") in ERROR_STATUSES or a.get("accepted"):
                continue
            any_dis = True
            item = items.get(a["id"], {})
            parsed = parse_final_answer(last_assistant_text(a.get("messages")))
            model_ans = fmt_answer(parsed, last_assistant_text(a.get("messages")))
            key = fmt_key(item.get("answer"))
            lines.append(f"- `{a['id']}` (`{t}`, status={a.get('status')}, objective={a.get('objective')}): "
                         f"model={model_ans} | key={key}")
    if not any_dis:
        lines.append("none — the auditing model agreed with the key on every non-error attempt.")
    lines.append("")
    return lines, stats


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=str(ROOT / "data" / "audit"))
    ap.add_argument("--out", default=None, help="default <audit-dir>/report.md")
    a = ap.parse_args(argv)
    audit = Path(a.audit_dir)
    out = Path(a.out) if a.out else audit / "report.md"

    sets = sorted(p.parent.name[:-4] for p in audit.glob("*_out/teacher_attempts.jsonl"))
    lines = ["# Answer-key audit report", "",
             "Audited by a stronger independent model (one attempt per item, teacher_traces.py settings of "
             "runs/run_audit.sh). Disagreement = attempt that is neither accepted nor an error status "
             f"({sorted(ERROR_STATUSES)}).", "",
             "teacher_attempts.jsonl does not store the key or the parsed answer; the key is joined from "
             "<set>.jsonl by id (the `answer` dict the grader uses) and the model answer is parsed from the last "
             "assistant `FINAL_ANSWER:` line via sensorbench.grader.parse_final_answer.", ""]
    totals = {"attempts": 0, "errors": 0, "disagreements": 0, "not_attempted": 0}
    for name in sets:
        sl, st = report_set(audit, name)
        lines += sl
        for k in totals:
            totals[k] += st[k]
    lines += ["## totals", "",
              f"sets={len(sets)} attempts={totals['attempts']} errors={totals['errors']} "
              f"disagreements={totals['disagreements']} not_attempted={totals['not_attempted']}", ""]
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(sets)} sets, {totals['attempts']} attempts, {totals['disagreements']} disagreements)")
    return {"sets": sets, "out": str(out), **totals}


if __name__ == "__main__":
    main()
