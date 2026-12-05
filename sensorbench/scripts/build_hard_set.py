"""SensorBench-Hard builder: real-data bundles -> big-model sessions -> executed gold -> independent check -> items.

Subcommands (run from halo-private with the uv line in the project rules):
  plan      build bundles only (no API). Prints cells, bundle counts and how many are valid.
  run       generate (DeepSeek-V4-Pro on Baseten) and check (GLM-5.4 on Nebius) for one side, append raw records.
  assemble  turn kept raw records into items, files tars, leakage checks and report.md.

Examples:
  python -m sensorbench.scripts.build_hard_set plan --side eval --per-cell 8
  python -m sensorbench.scripts.build_hard_set run --side eval --pilot 10 --gen-cap 0.5 --check-cap 0.5
  python -m sensorbench.scripts.build_hard_set assemble
Hard caps for this task: Baseten $6.00 and Nebius $6.00 (set with --gen-cap / --check-cap; never above).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from sensorbench.generator.hard import assemble as A
from sensorbench.generator.hard import bundles as B
from sensorbench.generator.hard import leakage as LK
from sensorbench.generator.hard import llm_pipeline as P
from sensorbench.generator.hard.kinds import KINDS, buildable
from sensorbench.generator.llm_variants import common as C

ROOT = Path(__file__).resolve().parents[2]          # halo-private
OUT = ROOT / "data" / "hard" / "v1"
SEED_BASE = {"eval": 5_000_000, "pool": 6_000_000}
SIDE_DIR = {"eval": "eval", "pool": "train"}
DEFAULT_CAP = 6.0
WALL_MIN_DEFAULT = 25.0
DEFAULT_RPM = {"gen": 20.0, "check": 20.0}           # assumed until headers say otherwise (see report)


def plan_cells(side: str, per_cell: int, levels=(1, 2, 3), kinds=None) -> list[dict]:
    """Deterministic list of (kind, level, seed, dataset) cells. Dataset rotates over the kind's sources."""
    cells = []
    ks = [KINDS[k] for k in kinds] if kinds else buildable(side)
    for ki, kind in enumerate(ks):
        for lvl in levels:
            for j in range(per_cell):
                seed = SEED_BASE[side] + ki * 10_000 + lvl * 1_000 + j
                ds = kind.dataset[j % len(kind.dataset)]
                n_turns = 2 if lvl == 1 else (3 if lvl == 3 else 2 + (zlib.crc32(str(seed).encode()) % 2))
                cells.append({"cell_id": f"{side}-{kind.id}-d{lvl}-{seed}", "kind": kind.id, "difficulty": lvl,
                              "seed": seed, "dataset": ds, "side": side,
                              "pool": "eval" if side == "eval" else "pool", "n_turns": n_turns})
    return cells


ATTEMPT_STRIDE = 100_000_000   # retry seeds never collide with another cell or side


def build_for_cell(cell: dict):
    """(bundle, seed used). A slice that fails the sources' validity checks is retried with a shifted seed."""
    for attempt in range(4):
        seed = cell["seed"] + attempt * ATTEMPT_STRIDE
        b = B.build_bundle(seed, cell["dataset"], cell["pool"], cell["difficulty"])
        if b is not None:
            return b, seed
    return None, cell["seed"]


def cmd_plan(args) -> int:
    cells = plan_cells(args.side, args.per_cell, kinds=args.kinds)
    ok, reasons = 0, Counter()
    for c in cells:
        b, _ = build_for_cell(c)
        if b is None:
            reasons["slice_none"] += 1
        else:
            ok += 1
    print(f"side={args.side} cells={len(cells)} valid_bundles={ok} invalid={len(cells) - ok} {dict(reasons)}")
    per_kind = Counter(c["kind"] for c in cells)
    print("kinds:", dict(per_kind))
    return 0


def _log_batch(job_id: str, spend: list[tuple[str, float, str]], ran_min: float) -> None:
    """One runs/spend.json entry per service, and the batch's runs/jobs.json entry marked DONE with the real cost."""
    for service, usd, what in spend:
        C.log_spend(service, usd, what)
    C.mark_job_done(job_id, sum(usd for _, usd, _ in spend), ran_min, status="DONE")


def cmd_run(args) -> int:
    t0 = time.monotonic()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / f"raw_{args.side}.jsonl"
    done = {r["cell_id"] for r in C.read_jsonl(raw_path) if "cell_id" in r} if raw_path.exists() else set()
    cells = [c for c in plan_cells(args.side, args.per_cell, kinds=args.kinds) if c["difficulty"] in args.levels]
    if args.pilot:
        cells = _spread(cells, args.pilot)
    ps = {"gen": P.Pacer(args.rpm_gen), "check": P.Pacer(args.rpm_check)}
    gen_budget = P.HardBudget(P.GEN[0], args.gen_cap)
    chk_budget = P.HardBudget(P.CHECK[0], args.check_cap)
    gen = P.Caller(P.GEN[0], P.GEN[1], C.make_client(P.GEN[0]), gen_budget, ps["gen"])
    chk = P.Caller(P.CHECK[0], P.CHECK[1], C.make_client(P.CHECK[0]), chk_budget, ps["check"])
    job_id = f"hard-v1-{args.side}-{started}"
    C.log_job(job_id, f"SensorBench-Hard {args.side}: {len(cells)} cells, gen {P.GEN[1]}, check {P.CHECK[1]}",
              "hard set v1", "API (no GPU)", args.gen_cap + args.check_cap, str(raw_path), status="RUNNING",
              timeout_min=int(args.wall_min), started_utc=started)
    lock = threading.Lock()
    counts = Counter()
    stop = threading.Event()

    def work(cell):
        if stop.is_set() or time.monotonic() - t0 > args.wall_min * 60:
            stop.set()
            return None
        b, seed = build_for_cell(cell)
        if b is None:
            return {"cell_id": cell["cell_id"], "bundle_id": None, "kind": cell["kind"],
                    "difficulty": cell["difficulty"], "seed": cell["seed"], "dataset": cell["dataset"],
                    "pool": cell["pool"], "status": "dropped", "reason": "bundle_none"}
        bid = b.bundle_id
        kind = KINDS[cell["kind"]]
        try:
            rec = P.process_session(b, kind, cell["n_turns"], gen, chk, args.backend)
        except C.BudgetExhausted:
            stop.set()
            return None
        except Exception as e:  # a bad response or sandbox error must not kill the batch
            rec = {"status": "dropped", "reason": "exception", "detail": repr(e)[:300]}
        rec.update({"cell_id": cell["cell_id"], "bundle_id": bid, "kind": kind.id,
                    "difficulty": cell["difficulty"], "seed": seed,
                    "dataset": cell["dataset"], "pool": cell["pool"], "gen_model": P.GEN[1],
                    "check_model": P.CHECK[1], "n_turns_asked": cell["n_turns"]})
        return rec

    todo = [c for c in cells if c["cell_id"] not in done]
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, c) for c in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            with lock:
                C.append_jsonl(raw_path, rec)
                counts[rec["status"]] += 1
                n_done += 1
    gen_usd, chk_usd = gen_budget.usd, chk_budget.usd
    ran_min = (time.monotonic() - t0) / 60
    _log_batch(job_id, [
        ("Baseten", gen_usd, f"SensorBench-Hard v1 {args.side}: DeepSeek-V4-Pro generation, {n_done} sessions, "
                             f"cap ${args.gen_cap}"),
        ("Nebius Token Factory", chk_usd, f"SensorBench-Hard v1 {args.side}: GLM-5.4 independent check, "
                                          f"{n_done} sessions, cap ${args.check_cap}")], ran_min)
    summary = {"side": args.side, "cells": len(todo), "finished": n_done, "status": dict(counts),
               "gen_usd": round(gen_usd, 4), "check_usd": round(chk_usd, 4), "gen_calls": gen.calls,
               "check_calls": chk.calls, "gen_retries": gen.retries, "check_retries": chk.retries,
               "gen_headers": gen.headers, "check_headers": chk.headers, "wall_min": round(ran_min, 2),
               "rpm_assumed": {"gen": args.rpm_gen, "check": args.rpm_check}, "job_id": job_id}
    (out / f"run_summary_{args.side}.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _spread(cells: list[dict], n: int) -> list[dict]:
    """Pick n cells round-robin over (kind, level) so a pilot touches every kind."""
    groups: dict = {}
    for c in cells:
        groups.setdefault((c["kind"], c["difficulty"]), []).append(c)
    out, i = [], 0
    keys = sorted(groups)
    while len(out) < n and any(groups.values()):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop(0))
        i += 1
        if i > 10 * (n + len(keys)):
            break
    return out


def cmd_assemble(args) -> int:
    raw = {s: C.read_jsonl(OUT / f"raw_{s}.jsonl") for s in ("eval", "pool") if (OUT / f"raw_{s}.jsonl").exists()}
    results = {}
    existing = LK.scan_existing()
    for side in ("eval", "pool"):
        recs = raw.get(side, [])
        kept = [r for r in recs if r["status"] == "kept"]
        items, sides, files_by_item = [], [], {}
        for r in kept:
            b = B.build_bundle(r["seed"], r["dataset"], r["pool"], r["difficulty"])
            if b is None or b.bundle_id != r["bundle_id"]:
                raise SystemExit(f"bundle rebuild mismatch for {r['bundle_id']}")
            item, side_row = A.make_item(r, b, SIDE_DIR[side])
            items.append(item)
            sides.append(side_row)
            files_by_item[item["id"]] = b.files
        results[side] = {"items": items, "sides": sides, "files": files_by_item, "records": recs}
    eval_items, pool_items = results["eval"]["items"], results["pool"]["items"]
    lk = {"eval": LK.check_against_existing(eval_items, results["eval"]["files"], existing) if eval_items else None,
          "pool": LK.check_against_existing(pool_items, results["pool"]["files"], existing) if pool_items else None}
    ent = LK.check_entities(eval_items, pool_items) if (eval_items or pool_items) else {}
    for side, name in (("eval", "candidates_eval"), ("pool", "pool_train")):
        if results[side]["items"]:
            A.write_side(OUT, name, results[side]["items"], results[side]["files"], results[side]["sides"],
                         SIDE_DIR[side])
    report = build_report(results, lk, ent, existing)
    (OUT / "report.md").write_text(report)
    print(f"eval kept {len(eval_items)}, pool kept {len(pool_items)}; leakage {json.dumps(lk, default=str)[:400]}")
    print(f"entity problems: {ent.get('problems', [])[:5]}")
    return 0


def build_report(results: dict, lk: dict, ent: dict, existing: dict) -> str:
    lines = ["# SensorBench-Hard v1 report", "",
             "Generated by `sensorbench/scripts/build_hard_set.py` (plan, run, assemble). Gold = executed generator code; "
             "a session is kept only if the independent checker's executed answers agree with the gold on every turn.", ""]
    for side in ("eval", "pool"):
        recs = results[side]["records"]
        s = A.summarize(recs) if recs else {"per_cell": {}, "drops": {}, "turn_agreement": {}}
        lines += [f"## {side} side", f"- records: {len(recs)}, kept: {len(results[side]['items'])}"]
        lines += [f"- drops: `{json.dumps(s['drops'], sort_keys=True)}`",
                  f"- turn agreement: `{json.dumps(s['turn_agreement'], sort_keys=True)}`"]
        lines += ["", "| cell (kind, level) | kept | dropped |", "|---|---|---|"]
        for cell, c in s["per_cell"].items():
            lines.append(f"| {cell} | {c.get('kept', 0)} | {c.get('dropped', 0)} |")
        lines.append("")
    lines += ["## Leakage", f"- existing sets scanned: {len(existing['sources'])} sources; missing: {existing['missing']}",
              f"- counts: `{json.dumps(lk, default=str)[:600]}`", f"- entity check: `{json.dumps(ent, default=str)[:600]}`", ""]
    kept_examples = [it for it in results["eval"]["items"][:3]]
    lines += ["## Examples (eval side)", ""]
    for it, sd in zip(kept_examples, results["eval"]["sides"][:3]):
        lines.append(A.example_block(it, sd))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--side", choices=("eval", "pool"), default="eval")
    p.add_argument("--per-cell", type=int, default=8)
    p.add_argument("--kinds", nargs="*", default=None)
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("--side", choices=("eval", "pool"), required=True)
    r.add_argument("--per-cell", type=int, default=8)
    r.add_argument("--levels", type=int, nargs="*", default=[1, 2, 3])
    r.add_argument("--kinds", nargs="*", default=None)
    r.add_argument("--pilot", type=int, default=0, help="run only N cells spread over kinds and levels")
    r.add_argument("--gen-cap", type=float, default=DEFAULT_CAP)
    r.add_argument("--check-cap", type=float, default=DEFAULT_CAP)
    r.add_argument("--rpm-gen", type=float, default=DEFAULT_RPM["gen"])
    r.add_argument("--rpm-check", type=float, default=DEFAULT_RPM["check"])
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--wall-min", type=float, default=WALL_MIN_DEFAULT)
    r.add_argument("--backend", default="auto")
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("assemble")
    a.set_defaults(fn=cmd_assemble)
    args = ap.parse_args(argv)
    if args.cmd in ("run",) and (args.gen_cap > DEFAULT_CAP or args.check_cap > DEFAULT_CAP):
        raise SystemExit(f"caps above ${DEFAULT_CAP} need the user's approval")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
