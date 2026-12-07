"""SFT round 3 training mix: the fresh Qwen3.8-27B traces plus a replay share from the q35 v3 mix.

    python -m sensorbench.scripts.sft_r3_mix build

Replay rows are run_python episodes from data/final_mix/q35/sft_final_t16_q35v3.jsonl that pass the habit filter: at most
MAX_CODE_ERRORS code errors and a first call that is not inspect-only (sft_r3_traces.episode_view, is_inspect_call).
Replay is REPLAY_SHARE of the final file, so rows_new / (1 - share) x share. Held-out templates are excluded from the
replay pool, and the output is checked by check_train_dataset before it is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private
WHITE = ROOT.parent  # runs/ sits beside halo-private
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.eval.run_eval import heldout_set, is_heldout  # noqa: E402
from sensorbench.scripts import sft_r3_traces as T  # noqa: E402
from sensorbench.scripts.check_train_dataset import check_file, check_rows  # noqa: E402

NEW = ROOT / "data" / "sft_r3" / "traces_qwen38.jsonl"
SRC = ROOT / "data" / "final_mix" / "q35" / "sft_final_t16_q35v3.jsonl"
OUT = ROOT / "data" / "sft_r3" / "train" / "sft_r3_mix.jsonl"
REPORT = WHITE / "runs" / "sft_r3" / "mix_report.json"
REPLAY_SHARE = 0.30
REPLAY_SEED = 0
MAX_CODE_ERRORS = 1


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def habit_reason(messages: list[dict]) -> str | None:
    """None when the episode meets the habit filter, else the reason it fails."""
    calls = T.episode_view(messages)["calls"]
    names = {tc["function"]["name"] for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or []}
    if not calls or names != {"run_python"} or not all(c["code"] for c in calls):
        return "not_run_python_episode"
    if sum(c["error"] for c in calls) > MAX_CODE_ERRORS:
        return "errors_gt1"
    if any(not (m.get("reasoning_content") or m.get("reasoning")) for m in messages if m.get("role") == "assistant"):
        return "no_reasoning"  # the r3 traces keep reasoning on every turn (thinking on); a bare turn teaches no thinking
    if T.is_inspect_call(calls[0]["code"]):
        return "inspect_first"
    return None


def build(new_path: Path = NEW, src_path: Path = SRC, out: Path = OUT, report: Path = REPORT,
          share: float = REPLAY_SHARE, seed: int = REPLAY_SEED) -> dict:
    heldout = heldout_set()
    new = read_jsonl(new_path)
    check_rows(new, heldout)
    new_ids = {r["id"] for r in new}
    if len(new_ids) != len(new):
        raise SystemExit("duplicate ids in the new traces")
    source = read_jsonl(src_path)
    reasons: Counter = Counter()
    pool = []
    for row in source:
        if row["id"] in new_ids:
            reasons["id_in_new_traces"] += 1
            continue
        reason = habit_reason(row["prompt"])
        if reason is None and is_heldout(row.get("template"), heldout):  # general chat rows carry no template
            reason = "heldout_template"
        reasons[reason or "pass"] += 1
        if reason is None:
            pool.append(row)
    n_replay = round(len(new) * share / (1 - share))
    if len(pool) < n_replay:
        raise SystemExit(f"replay pool has {len(pool)} rows, needs {n_replay}")
    rng = random.Random(seed)
    replay = rng.sample(sorted(pool, key=lambda r: r["id"]), n_replay)
    rows = new + replay
    check_rows(rows, heldout)
    rng.shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    check_file(out)
    stats = {
        "out": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rows_total": len(rows), "rows_new": len(new), "rows_replay": len(replay),
        "replay_share": round(len(replay) / len(rows), 4), "replay_seed": seed,
        "source": str(src_path), "source_rows": len(source), "source_reasons": dict(reasons), "replay_pool": len(pool),
        "filter": {"episode": "run_python tool episodes only", "max_code_errors": MAX_CODE_ERRORS,
                   "first_call": "not inspect-only (sft_r3_traces.is_inspect_call)",
                   "reasoning": "every assistant turn has reasoning (added to the two named rules)", "heldout": "excluded"},
        "templates_new": len({r["template"] for r in new}),
        "templates_replay": len({r["template"] for r in replay}),
        "templates_total": len({r["template"] for r in rows}),
        "replay_generated_with": dict(Counter(r["generated_with"] for r in replay)),
        "new_generated_with": dict(Counter(r["generated_with"] for r in new)),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["build"])
    parser.parse_args(argv)
    print(json.dumps(build(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
