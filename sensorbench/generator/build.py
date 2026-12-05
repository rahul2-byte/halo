"""CLI: python -m sensorbench.generator.build --split train|eval|fresh|unseen|eval_v1|fresh_v1 --n N --seed S --out data/sensorbench/

`eval`/`fresh` cover ALL registered v2 question types (40 = 33 trained + 7 held out), round-robin, held-out
schemas, no paraphrases (see v2.build_eval_v2). `eval_v1`/`fresh_v1` keep the old v1-only 15-type eval/fresh
(same seed bases, so earlier numbers stay reproducible). `train` is unchanged (v1 train items, byte-identical).
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

from .schemas import HELDOUT_SCHEMA_IDS, SCHEMAS, SPLIT_SEED_BASE, TRAIN_SCHEMA_IDS, Ctx, Task
from .templates import ALL_TEMPLATES, TRAIN_TEMPLATES

FAMILY_ABBR = {"resample": "rs", "rolling": "ro", "anomaly": "an", "joins": "jn", "timezones": "tz"}
TIER_ABBR = {"easy": "easy", "medium": "med", "hard": "hard"}
# eval/fresh are built by v2.build_eval_v2 over all 40 types: n=200 -> 5 items per type (>= 5 required);
# the v1-only splits keep their old default of 600.
DEFAULT_N = {"train": 6000, "eval": 200, "fresh": 200, "unseen": 120, "eval_v1": 600, "fresh_v1": 600}
# seed base of the v1-only splits (eval_v1/fresh_v1 reuse the eval/fresh bases so they reproduce the old items)
V1_SEED_LABEL = {"eval_v1": "eval", "fresh_v1": "fresh"}
SPLITS = ("train", "eval", "fresh", "unseen", "eval_v1", "fresh_v1")
MAX_ATTEMPTS = 60


def _degenerate(tpl, task: Task) -> bool:
    v = task.value
    if isinstance(v, (float, np.floating)):
        return not math.isfinite(v)
    if isinstance(v, (int, np.integer)):
        return tpl.nonzero and int(v) == 0
    if isinstance(v, list):
        return len(v) == 0
    return v is None or v == ""


def task_id(task: Task) -> str:
    return f"{FAMILY_ABBR[task.family]}-{TIER_ABBR[task.tier]}-{task.seed:06d}"


def generate(template_id: str, seed: int, split: str) -> Task:
    """Deterministic in (template_id, seed, split); resamples parameters if the answer is degenerate."""
    tpl = ALL_TEMPLATES[template_id]
    if split == "train" and template_id not in TRAIN_TEMPLATES:
        raise ValueError(f"{template_id} is held out of train")
    pool = TRAIN_SCHEMA_IDS if split == "train" else HELDOUT_SCHEMA_IDS
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, zlib.crc32(template_id.encode()), attempt])
        schema = SCHEMAS[pool[int(rng.integers(len(pool)))]]
        task = tpl.build(Ctx(rng, split, schema))
        if task is not None and not _degenerate(tpl, task):
            task.seed = seed
            return task
    raise RuntimeError(f"no non-degenerate item for {template_id} seed={seed}")


def build_split(split: str, n: int, seed: int, out: Path) -> dict:
    if split == "unseen":
        from .v2 import build_unseen  # lazy: v2 imports this module
        return build_unseen(n, seed, out)
    if split in ("eval", "fresh"):
        from .v2 import build_eval_v2  # lazy: v2 imports this module; all 40 v2 types, round-robin
        return build_eval_v2(split, n, seed, out)
    templates = list(TRAIN_TEMPLATES) if split == "train" else list(ALL_TEMPLATES)
    base = SPLIT_SEED_BASE[V1_SEED_LABEL.get(split, split)] + seed
    rows = []
    for i in range(n):
        task = generate(templates[i % len(templates)], base + i, split)
        tid = task_id(task)
        d = out / "files" / split / tid
        d.mkdir(parents=True, exist_ok=True)
        for name, text in task.files.items():
            (d / name).write_text(text, newline="\n")
        rows.append(task.row(split, tid))
    with open(out / f"{split}.jsonl", "w", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {"rows": len(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/sensorbench/")
    a = ap.parse_args(argv)
    n = a.n if a.n is not None else DEFAULT_N[a.split]
    t = time.time()
    res = build_split(a.split, n, a.seed, Path(a.out))
    extra = "" if "rows" not in res or len(res) == 1 else f" { {k: v for k, v in res.items() if k != 'rows'} }"
    print(f"wrote {n} {a.split} items to {a.out} in {time.time() - t:.1f}s{extra}")


if __name__ == "__main__":
    main()
