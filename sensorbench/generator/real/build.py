"""CLI: python -m sensorbench.generator.real.build --split train_real|eval_real|heldout_real --n N --seed S --out DIR

Writes DIR/<split>.jsonl and DIR/files/<split>/<id>/<file>.csv (same layout as generator.build). Exit code 1 if any
oracle mismatch happened.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import sources as S
from .templates import TEMPLATES, OracleMismatch, templates_for

SPLIT_SEED_BASE = {"train_real": 0, "eval_real": 1_000_000, "heldout_real": 4_000_000}
TIER_ABBR = {"easy": "easy", "medium": "med", "hard": "hard"}
PREFIX = {"bdg2": "bd", "beijing": "bj", "pleia": "pl", "opsd": "op", "real": "rg"}
MAX_ATTEMPTS = 80
STATS = Counter()


def generate(template_id: str, seed: int, split: str):
    """Deterministic in (template_id, seed, split). Raises OracleMismatch if the two oracles disagree."""
    if split not in S.SPLITS:
        raise ValueError(split)
    if template_id not in templates_for(split):
        raise ValueError(f"{template_id} is not allowed in {split}")
    tpl = TEMPLATES[template_id]
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, zlib.crc32(template_id.encode()), attempt])
        task = tpl.build(tpl, rng, split)
        if task is not None:
            task.seed = seed
            return task
    raise RuntimeError(f"no valid item for {template_id} seed={seed} split={split}")


def task_id(task) -> str:
    return f"{PREFIX[task.template.split('.')[0]]}-{TIER_ABBR[task.tier]}-{task.seed:06d}-{zlib.crc32(task.template.encode()) % 100:02d}"


def build_split(split: str, n: int, seed: int, out: Path) -> dict:
    tids = templates_for(split)
    base = SPLIT_SEED_BASE[split] + seed
    rows, counts, mism = [], Counter(), 0
    for i in range(n):
        tid = tids[i % len(tids)]
        try:
            task = generate(tid, base + i, split)
        except OracleMismatch as e:
            mism += 1
            print(f"ORACLE MISMATCH {e}")
            continue
        name = task_id(task)
        d = out / "files" / split / name
        d.mkdir(parents=True, exist_ok=True)
        for fn, text in task.files.items():
            (d / fn).write_text(text, newline="\n")
        row = task.row(split, name)
        row["provenance"] = task.prov
        rows.append(row)
        counts[tid] += 1
    with open(out / f"{split}.jsonl", "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return {"rows": len(rows), "counts": dict(counts), "oracle_mismatches": mism}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=S.SPLITS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/real/built/")
    a = ap.parse_args(argv)
    t = time.time()
    res = build_split(a.split, a.n, a.seed, Path(a.out))
    print(f"wrote {res['rows']} {a.split} items to {a.out} in {time.time() - t:.1f}s; "
          f"oracle mismatches {res['oracle_mismatches']}")
    for k, v in sorted(res["counts"].items()):
        print(f"  {k}: {v}")
    if res["oracle_mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
