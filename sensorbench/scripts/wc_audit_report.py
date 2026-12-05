"""Report for the White Circle SFT data audit (sensorbench/scripts/wc_audit.py output).

Reads data/wc_audit/results.jsonl and writes data/wc_audit/report.md plus data/wc_audit/drop_ids.txt (the ids of
scored traces flagged by at least one data_audit policy - the ones to drop before the final training; unscored traces
are listed separately and are NOT dropped).

    python -m sensorbench.scripts.wc_audit_report [--results data/wc_audit/results.jsonl] [--out data/wc_audit]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "data/wc_audit/results.jsonl"
DEFAULT_OUT = ROOT / "data/wc_audit"
EXAMPLES = 10


def load_results(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def flag_rates(records: list[dict], key) -> dict[str, dict]:
    """per value of ``key(row)``: scored count, unscored count, and flagged/scored per policy."""
    out: dict[str, dict] = defaultdict(lambda: {"n": 0, "scored": 0, "unscored": 0, "flagged": Counter(), "flagged_any": 0})
    for r in records:
        cell = out[key(r)]
        cell["n"] += 1
        if r.get("scored"):
            cell["scored"] += 1
            for name, flagged in (r.get("flagged") or {}).items():
                if flagged:
                    cell["flagged"][name] += 1
            if r.get("any_flagged"):
                cell["flagged_any"] += 1
        else:
            cell["unscored"] += 1
    return {k: {"n": v["n"], "scored": v["scored"], "unscored": v["unscored"],
               "flagged": dict(v["flagged"]), "flagged_any": v["flagged_any"]} for k, v in sorted(out.items())}


def rate(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "-"


def write_report(records: list[dict], out_md: Path, drop_path: Path) -> dict:
    policies = sorted({name for r in records for name in (r.get("flagged") or {})})
    scored = [r for r in records if r.get("scored")]
    unscored = [r for r in records if not r.get("scored")]
    flagged_any = [r for r in scored if r.get("any_flagged")]

    lines = ["# White Circle SFT data audit", "",
             f"- traces in results.jsonl: {len(records)} (scored {len(scored)}, unscored {len(unscored)})",
             f"- policies: {', '.join(policies) if policies else '(none yet)'}", "",
             "## Flag rate per policy (flagged / scored)", "",
             "| policy | flag rate |", "|---|---|"]
    for p in policies:
        n = sum(1 for r in scored if (r.get("flagged") or {}).get(p))
        lines.append(f"| {p} | {rate(n, len(scored))} |")
    lines += ["", f"Any policy flagged: {rate(len(flagged_any), len(scored))}", "",
              "## Flag rate per source", "",
              "| source | n | scored | unscored | flagged/scored per policy | any flagged |", "|---|---|---|---|---|---|"]
    for src, cell in flag_rates(records, lambda r: r.get("source") or "?").items():
        per = "; ".join(f"{p}: {rate(c, cell['scored'])}" for p, c in sorted(cell["flagged"].items())) or "-"
        lines.append(f"| {src} | {cell['n']} | {cell['scored']} | {cell['unscored']} | {per} | "
                     f"{rate(cell['flagged_any'], cell['scored'])} |")
    lines += ["", "## Flag rate per template", "",
              "| template | n | scored | unscored | any flagged |", "|---|---|---|---|---|"]
    for tpl, cell in flag_rates(records, lambda r: r.get("template") or "?").items():
        lines.append(f"| {tpl} | {cell['n']} | {cell['scored']} | {cell['unscored']} | "
                     f"{rate(cell['flagged_any'], cell['scored'])} |")
    lines += ["", f"## Unscored traces (rate-limited / no verdict - never counted as not flagged): {len(unscored)}", ""]
    if unscored:
        lines += ["| id | source | events |", "|---|---|---|"]
        lines += [f"| {r['id']} | {r.get('source')} | {r.get('events')} |" for r in unscored]
    lines += ["", f"## {EXAMPLES} flagged examples (flagged assistant text snippet)", ""]
    for r in flagged_any[:EXAMPLES]:
        lines.append(f"### {r['id']} (source {r.get('source')}, template {r.get('template')})")
        lines.append(f"flagged policies: {', '.join(sorted(p for p, f in (r.get('flagged') or {}).items() if f))}")
        for fe in r.get("flagged_events") or []:
            lines.append(f"- `{fe['event_id']}`: {fe['snippet']!r}")
        lines.append("")
    lines += ["## Ids to drop", "",
              f"{len(flagged_any)} scored traces are flagged by at least one policy; their ids are written to "
              f"{drop_path.name}. Unscored traces are NOT dropped.", ""]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    drop_path.write_text("".join(r["id"] + "\n" for r in flagged_any))
    return {"traces": len(records), "scored": len(scored), "unscored": len(unscored),
            "flagged_any": len(flagged_any), "policies": policies}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="report.md and drop_ids.txt are written here")
    args = ap.parse_args(argv)
    records = load_results(args.results)
    out = Path(args.out)
    stats = write_report(records, out / "report.md", out / "drop_ids.txt")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
