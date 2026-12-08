"""Judged-eval summary: load one run dir (trajectories.jsonl + result.json), check it is complete, print the metrics.

Reuses compare_hard.answer_metrics (no new scoring). Usage:
  python -m sensorbench.eval.judge_summary --run-dir DIR --model M --seed S --n N
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sensorbench.eval.compare_hard import answer_metrics, load_jsonl


def _fail(msg: str) -> int:
    print(f"[judge_summary] FAIL: {msg}", file=sys.stderr)
    return 2


def _fmt(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--n", required=True, type=int)
    args = ap.parse_args(argv)
    run = args.run_dir

    traj, res_path = run / "trajectories.jsonl", run / "result.json"
    for p in (traj, res_path):
        if not p.is_file():
            return _fail(f"missing {p}")
    eps = load_jsonl(traj)
    if len(eps) != args.n:
        return _fail(f"{len(eps)} episodes in {traj}, expected {args.n}")
    ids = {ep.get("id") for ep in eps}
    if len(ids) != args.n:
        return _fail(f"{len(ids)} unique ids among {len(eps)} episodes, expected {args.n}")
    try:
        result = json.loads(res_path.read_text())
    except ValueError as exc:
        return _fail(f"unreadable {res_path}: {exc}")
    summary, status = result.get("summary", {}), result.get("status", {})
    if status.get("ok") is not True:
        return _fail(f"result.json status.ok is {status.get('ok')!r} (status: {json.dumps(status)})")
    contention = summary.get("sandbox_contention")
    if contention != "ok":
        print(f"[judge_summary] WARNING: sandbox_contention is {contention!r}, not 'ok'", file=sys.stderr)

    m = answer_metrics(eps)
    out = {
        "model": args.model, "seed": args.seed, "n_items": m["n"],
        "accuracy": m["accuracy"], "precision": m["precision"], "coverage": m["coverage"],
        "cutoff_pct": m["cutoff_pct"], "avg_tool_calls": summary.get("avg_tool_calls"),
        "sandbox_backend": result.get("conditions", {}).get("sandbox_backend"),
        "sandbox_kills": summary.get("sandbox_kills"),
    }
    (run / "judge_result.json").write_text(json.dumps(out, indent=2) + "\n")

    rows = [("model", args.model), ("seed", args.seed), ("items", m["n"]),
            ("accuracy %", _fmt(m["accuracy"])), ("precision %", _fmt(m["precision"])),
            ("coverage %", _fmt(m["coverage"])), ("cut-off %", _fmt(m["cutoff_pct"])),
            ("avg tool calls", _fmt(out["avg_tool_calls"])), ("sandbox", out["sandbox_backend"]),
            ("sandbox kills", out["sandbox_kills"])]
    for k, v in rows:
        print(f"  {k:<15} {v}")
    print("JUDGE_RESULT: " + json.dumps(out, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
