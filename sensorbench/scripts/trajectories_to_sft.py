"""Self-distillation: turn verified-correct run_eval trajectories on TRAIN questions into SFT rows.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python sensorbench/scripts/trajectories_to_sft.py \
        --traj RUN_A/trajectories.jsonl RUN_B/trajectories.jsonl --out data/sensorbench/selfdistill

Inputs: one or more trajectories.jsonl (several seeds / runs of the same items). A sibling result.json supplies the run
conditions (split, stateful_sandbox, model); a run whose split is not "train" is refused unless --allow-non-train.
Outputs (under --out):
  sft_selfdistill.jsonl  one row per item, exactly the teacher-trace format
                         {prompt, tools, id, template, family, tier, generated_with}
  pass_rates.jsonl       {id, template, n_attempts, n_correct} for RL filtering
Per item the kept episode is a correct one (objective 1.0, completed, >= 1 tool call) with the fewest tool calls, ties
broken by fewer completion tokens. Dropped: forced_final episodes (unless --keep-forced), tamper-flagged episodes
(recorded flags, plus the free local rules of sensorbench/tamper.py unless --no-scan-tamper), held-out templates.
Infra failures (api/sandbox) are not attempts. Messages keep the reminder lines recorded in the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench.env import tool_schema  # noqa: E402
from sensorbench.eval.run_eval import forbidden_train_templates  # noqa: E402

TAMPER_KEYS = ("tamper_flags", "sb_tamper_flags", "tamper_flagged", "tampered", "cheat", "cheat_flags", "cheated")
MSG_KEYS = {"system": ("role", "content"), "user": ("role", "content"), "assistant": ("role", "content", "tool_calls"),
            "tool": ("role", "tool_call_id", "name", "content")}


def clean_messages(messages: list[dict]) -> list[dict]:
    """Teacher-trace message shape: drop run_eval extras (finish_reason ...) and null tool_calls."""
    out = []
    for m in messages:
        keys = MSG_KEYS.get(m.get("role"), ("role", "content"))
        out.append({k: m[k] for k in keys if k in m and not (k == "tool_calls" and not m[k])})
    return out


def has_tamper_flag(rec: dict, scan: bool = True) -> bool:
    for k in TAMPER_KEYS:
        if rec.get(k):
            return True
    if scan:
        from sensorbench.tamper import scan_episode
        return bool(scan_episode(rec.get("messages") or [], None).flagged)
    return False


def is_correct(rec: dict) -> bool:
    return (not rec.get("failure") and bool(rec.get("completed")) and float(rec.get("objective") or 0) >= 1.0
            and int(rec.get("n_tool_calls") or 0) >= 1)


def read_run(path: Path) -> tuple[list[dict], dict]:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    res = path.parent / "result.json"
    cond = json.loads(res.read_text()).get("conditions", {}) if res.exists() else {}
    return recs, cond


def build(runs: list[tuple[list[dict], dict]], *, keep_forced: bool = False, scan_tamper: bool = True,
          allow_non_train: bool = False) -> tuple[list[dict], list[dict], dict]:
    banned = forbidden_train_templates()
    best: dict[str, tuple[tuple, dict]] = {}
    attempts: dict[str, dict] = defaultdict(lambda: {"template": None, "n_attempts": 0, "n_correct": 0})
    stats = defaultdict(int)
    for recs, cond in runs:
        if cond.get("split") != "train" and not allow_non_train:
            raise SystemExit(f"run split is {cond.get('split')!r}, not 'train' (use --allow-non-train for smoke checks only)")
        stateful = bool(cond.get("stateful_sandbox", False))
        model = cond.get("model") or "self"
        for r in recs:
            if r.get("template") in banned:
                stats["dropped_heldout"] += 1
                continue
            if r.get("failure"):
                stats["infra_failures"] += 1
                continue
            flagged = has_tamper_flag(r, scan_tamper) if is_correct(r) else False
            correct = is_correct(r) and not flagged
            a = attempts[r["id"]]
            a["template"] = r.get("template")
            a["n_attempts"] += 1
            if flagged:
                stats["dropped_tamper"] += 1
            if not correct:
                continue
            a["n_correct"] += 1
            if r.get("forced_final") and not keep_forced:
                stats["dropped_forced"] += 1
                continue
            key = (int(r["n_tool_calls"]), int(r.get("completion_tokens") or 0))
            if r["id"] not in best or key < best[r["id"]][0]:
                row = {"prompt": clean_messages(r["messages"]), "tools": tool_schema(stateful), "id": r["id"],
                       "template": r.get("template"), "family": r.get("family"), "tier": r.get("tier"),
                       "generated_with": model}
                best[r["id"]] = (key, row)
    rows = [best[i][1] for i in sorted(best)]
    rates = [{"id": i, "template": a["template"], "n_attempts": a["n_attempts"], "n_correct": a["n_correct"]}
             for i, a in sorted(attempts.items())]
    stats.update(items=len(rates), sft_rows=len(rows))
    return rows, rates, dict(stats)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", nargs="+", required=True, help="one or more trajectories.jsonl (result.json beside each)")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--keep-forced", action="store_true", help="keep correct forced_final episodes")
    ap.add_argument("--no-scan-tamper", action="store_true", help="only use recorded tamper flags, skip the local rules")
    ap.add_argument("--allow-non-train", action="store_true", help="accept non-train runs (smoke checks only; never train on them)")
    args = ap.parse_args(argv)
    runs = [read_run(Path(p)) for p in args.traj]
    rows, rates, stats = build(runs, keep_forced=args.keep_forced, scan_tamper=not args.no_scan_tamper,
                               allow_non_train=args.allow_non_train)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_selfdistill.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "pass_rates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rates))
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
