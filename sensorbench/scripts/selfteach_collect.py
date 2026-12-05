"""Collect the selfteach2 shards: per-item pass rates, verified SFT rows, and the RL pilot item set.

    uv run --offline --no-project --python 3.12 --with numpy --with pandas==2.3.3 python \
        sensorbench/scripts/selfteach_collect.py --traj runs/selfteach2/shards/shard0 runs/selfteach2/shards/shard1 ... \
        --items data/selfteach2/items.jsonl --out data/selfteach2

Inputs: one or more shard result dirs (each holds trajectories.jsonl + result.json, possibly one level down, e.g.
final075__t16libs/) or trajectories.jsonl paths directly; the 8 shards of a round sample the same items with
--seeds 0,1,2,3, so every item gets n_seeds attempts across the shards. A sibling result.json supplies the run
conditions, which must be the t16libs settings (--max_turns 16 --stateful_sandbox --sci_libs --prompt_variant
efficient_libs --turn_reminder --final_answer_on_limit, split train); anything else is refused unless
--allow-non-t16libs / --allow-non-train (smoke checks on old runs only, never for training data).

Per item (id):
  * pass rate = n_correct / n_attempts over all non-infra attempts (seeds 0-3 -> 0..4 correct);
  * the kept trace is a correct (objective 1.0, completed, >= 1 tool call), non-forced, tamper-unflagged episode
    whose FINAL_ANSWER is grounded in an earlier tool output (check_answer_grounding.check_row logic), with the
    fewest tool calls, ties by fewer completion tokens;
  * the SFT row is exactly the trajectories_to_sft.py / sft_selfdistill.jsonl format
    {prompt, tools, id, template, family, tier, generated_with}, already in t16libs form (tools =
    tool_schema(stateful=True, sci_libs=True); validated with build_sft_mix.check_t12all(..., max_turns=16,
    variant="efficient_libs", sci_libs=True)).

Outputs under --out:
  sft_selfteach2.jsonl  one row per item with a kept trace (t16libs form)
  pass_rates.jsonl      {id, template, n_attempts, n_correct} for every sampled item
  rl_items.jsonl        the items whose pass rate is 1..n_seeds-1 of n_seeds (the RL pilot set), full item rows
                        plus n_attempts / n_correct
  collect_report.json   stats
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
from sensorbench.scripts.build_sft_mix import check_t12all  # noqa: E402
from sensorbench.scripts.check_answer_grounding import check_row  # noqa: E402
from sensorbench.scripts.trajectories_to_sft import clean_messages, has_tamper_flag, is_correct  # noqa: E402

T16LIBS = {"max_turns": 16, "stateful_sandbox": True, "sci_libs": True, "prompt_variant": "efficient_libs",
           "turn_reminder": True, "final_answer_on_limit": True}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def find_runs(path: Path) -> list[tuple[list[dict], dict]]:
    """A dir -> every trajectories.jsonl in it (one level down for sweep subdirs) with its sibling result.json;
    a file -> itself, conditions from the sibling result.json."""
    path = Path(path)
    if path.is_dir():
        trajs = sorted({*path.glob("trajectories.jsonl"), *path.glob("*/trajectories.jsonl"),
                        *path.glob("*/*/trajectories.jsonl")})
        if not trajs:
            raise SystemExit(f"no trajectories.jsonl under {path}")
    else:
        trajs = [path]
    runs = []
    for t in trajs:
        res = t.parent / "result.json"
        cond = json.loads(res.read_text()).get("conditions", {}) if res.exists() else {}
        runs.append((read_jsonl(t), cond))
    return runs


def check_conditions(cond: dict, *, allow_non_train: bool, allow_non_t16libs: bool) -> None:
    if cond.get("split") != "train" and not allow_non_train:
        raise SystemExit(f"run split is {cond.get('split')!r}, not 'train' (use --allow-non-train for smoke checks only)")
    if not allow_non_t16libs:
        bad = {k: (cond.get(k), want) for k, want in T16LIBS.items() if cond.get(k) != want}
        if bad:
            raise SystemExit(f"run is not t16libs (conditions {bad}); use --allow-non-t16libs for smoke checks only")


def is_grounded(rec: dict) -> bool:
    """FINAL_ANSWER of the last assistant message appears in an earlier (reminder-stripped) tool output."""
    return bool(check_row({"prompt": rec.get("messages") or []})["grounded"])


def collect(runs: list[tuple[list[dict], dict]], items: list[dict], *, n_seeds: int = 4,
            allow_non_train: bool = False, allow_non_t16libs: bool = False,
            scan_tamper: bool = True) -> tuple[list[dict], list[dict], list[dict], dict]:
    banned = forbidden_train_templates()
    best: dict[str, tuple[tuple, dict]] = {}
    attempts: dict[str, dict] = defaultdict(lambda: {"template": None, "n_attempts": 0, "n_correct": 0})
    stats = defaultdict(int)
    for recs, cond in runs:
        check_conditions(cond, allow_non_train=allow_non_train, allow_non_t16libs=allow_non_t16libs)
        stateful = bool(cond.get("stateful_sandbox", False))
        sci_libs = bool(cond.get("sci_libs", False))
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
            if r.get("forced_final"):
                stats["dropped_forced"] += 1
                continue
            if not is_grounded(r):
                stats["dropped_ungrounded"] += 1
                continue
            key = (int(r["n_tool_calls"]), int(r.get("completion_tokens") or 0))
            if r["id"] not in best or key < best[r["id"]][0]:
                row = {"prompt": clean_messages(r["messages"]), "tools": tool_schema(stateful, sci_libs),
                       "id": r["id"], "template": r.get("template"), "family": r.get("family"),
                       "tier": r.get("tier"), "generated_with": model}
                best[r["id"]] = (key, row)
    rows = [best[i][1] for i in sorted(best)]
    if not allow_non_t16libs:
        bad_rows = [r["id"] for r in rows if check_t12all(r, max_turns=16, variant="efficient_libs", sci_libs=True)]
        stats["rows_not_t16libs_form"] = len(bad_rows)
        if bad_rows:
            raise SystemExit(f"{len(bad_rows)} kept rows are not in t16libs form, e.g. {bad_rows[:3]}")
    rates = [{"id": i, "template": a["template"], "n_attempts": a["n_attempts"], "n_correct": a["n_correct"]}
             for i, a in sorted(attempts.items())]
    by_id = {r["id"]: r for r in items}
    rl = []
    for rate in rates:
        if rate["n_attempts"] == n_seeds and 1 <= rate["n_correct"] <= n_seeds - 1:
            item = by_id.get(rate["id"])
            if item is None:
                stats["rl_item_missing_from_items"] += 1
                continue
            rl.append({**item, "n_attempts": rate["n_attempts"], "n_correct": rate["n_correct"]})
    stats.update(items=len(rates), sft_rows=len(rows), rl_items=len(rl),
                 pass0=sum(1 for r in rates if r["n_correct"] == 0),
                 pass_full=sum(1 for r in rates if r["n_attempts"] == n_seeds and r["n_correct"] == n_seeds))
    return rows, rates, rl, dict(stats)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", nargs="+", required=True, help="shard result dirs or trajectories.jsonl paths")
    ap.add_argument("--items", required=True, help="the item set the shards sampled (data/selfteach2/items.jsonl)")
    ap.add_argument("--out", required=True, help="output dir (data/selfteach2)")
    ap.add_argument("--seeds", type=int, default=4, help="samples per item across all shards (seeds 0..n-1)")
    ap.add_argument("--allow-non-train", action="store_true", help="accept non-train runs (smoke checks only)")
    ap.add_argument("--allow-non-t16libs", action="store_true", help="accept non-t16libs runs (smoke checks only)")
    ap.add_argument("--no-scan-tamper", action="store_true", help="only use recorded tamper flags, skip the local rules")
    args = ap.parse_args(argv)
    runs = [run for p in args.traj for run in find_runs(Path(p))]
    items = read_jsonl(Path(args.items))
    rows, rates, rl, stats = collect(runs, items, n_seeds=args.seeds, allow_non_train=args.allow_non_train,
                                     allow_non_t16libs=args.allow_non_t16libs, scan_tamper=not args.no_scan_tamper)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_selfteach2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), newline="\n")
    (out / "pass_rates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rates), newline="\n")
    (out / "rl_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rl), newline="\n")
    (out / "collect_report.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
