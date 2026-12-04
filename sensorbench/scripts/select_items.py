"""Select item sets from the v2 train split (no API calls, deterministic).

  teacher_set.jsonl    ~60 items per v2-only TRAIN template + ~40 per v1 train template where model C scored < 70% on
                       the eval split; never a held-out template, never an id already in sft_traces.jsonl.
  selfdistill_set.jsonl  N items balanced over ALL train templates, disjoint from the teacher set and sft ids,
                       drawn from train items beyond the first 2000 (the legacy v1 prefix).
Each set gets <name>.jsonl (rows as in train.jsonl) and <name>.tar (train.jsonl + files/train/<id>/*.csv, ready to be
untarred into an eval/teacher data root).

  python -m sensorbench.scripts.select_items --data data/sensorbench_v2 --sft data/sensorbench/sft_traces.jsonl \
      --c-result <C/result.json>
"""
from __future__ import annotations

import argparse
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

N_LEGACY = 2000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def pick(pools: dict, quota: dict, seed: int) -> list[dict]:
    """Deterministic: per template, a seeded shuffle of its pool, first quota[t] rows (fewer if the pool is short)."""
    out = []
    for t in sorted(quota):
        pool = list(pools.get(t, []))
        random.Random(f"{seed}:{t}").shuffle(pool)
        out += pool[: quota[t]]
    return out


def select(rows: list[dict], sft_ids: set, c_per_template: dict, v1_train: set, v2_train: set, forbidden: set,
           n_new: int = 60, n_weak: int = 40, weak_below: float = 0.70, n_self: int = 1500, seed: int = 0):
    """Returns (teacher_rows, selfdistill_rows). `rows` is the full v2 train split in file order."""
    cand = [r for r in rows[N_LEGACY:] if r["id"] not in sft_ids and r["template"] in v2_train
            and r["template"] not in forbidden]
    pools: dict = {}
    for r in cand:
        pools.setdefault(r["template"], []).append(r)
    quota = {}
    for t in v2_train:
        if t in forbidden:
            continue
        if t not in v1_train:
            quota[t] = n_new
        elif c_per_template.get(t, {}).get("accuracy", 1.0) < weak_below:
            quota[t] = n_weak
    teacher = pick(pools, quota, seed)
    used = {r["id"] for r in teacher}
    rest = {t: [r for r in p if r["id"] not in used] for t, p in pools.items()}
    # balanced: water-fill per-template counts to n_self over the templates' remaining pools
    take = {t: 0 for t in rest}
    left = n_self
    while left > 0:
        open_ = [t for t in rest if take[t] < len(rest[t])]
        if not open_:
            break
        t = min(open_, key=lambda x: (take[x], x))
        take[t] += 1
        left -= 1
    return teacher, pick(rest, take, seed + 1)


def merge_per_template(*per: dict) -> dict:
    """Pool several per_template summaries ({t: {accuracy, n}}) into one, weighting accuracy by n."""
    acc: dict = {}
    for d in per:
        for t, v in d.items():
            a = acc.setdefault(t, [0.0, 0])
            a[0] += v["accuracy"] * v["n"]
            a[1] += v["n"]
    return {t: {"accuracy": a[0] / a[1] if a[1] else 1.0, "n": a[1]} for t, a in acc.items()}


def select_v3(rows: list[dict], traced_ids: set, c_per_template: dict, v1_train: set, train_v2: set, forbidden: set,
              n_new: int = 50, n_weak: int = 25, weak_below: float = 0.80, seed: int = 0) -> list[dict]:
    """teacher_set_v3: n_new items for every train template not in v1 (the 13 new ones) + n_weak for every other
    train template whose pooled model-C accuracy < weak_below; ids in `traced_ids` and held-out templates excluded."""
    pools: dict = {}
    for r in rows:
        if r["id"] in traced_ids or r["template"] in forbidden or r["template"] not in train_v2:
            continue
        pools.setdefault(r["template"], []).append(r)
    quota = {}
    for t in sorted(train_v2):
        if t in forbidden:
            continue
        if t not in v1_train:
            quota[t] = n_new
        elif c_per_template.get(t, {}).get("accuracy", 1.0) < weak_below:
            quota[t] = n_weak
    return pick(pools, quota, seed)


def read_trace_ids(path: Path) -> set:
    p = Path(path)
    if not p.exists():
        return set()
    out = set()
    for r in read_jsonl(p):
        out.add(r.get("id") or r.get("task_id") or (r.get("meta") or {}).get("id"))
    out.discard(None)
    return out


def write_set(rows: list[dict], name: str, out: Path):
    jl = out / f"{name}.jsonl"
    jl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), newline="\n")
    with tarfile.open(out / f"{name}.tar", "w") as tf:
        tf.add(jl, arcname="train.jsonl")
        for r in rows:
            for rel in r["files"].values():
                tf.add(out / "files" / rel, arcname=f"files/{rel}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensorbench_v2", help="dir with train.jsonl and files/")
    ap.add_argument("--sft", default="data/sensorbench/sft_traces.jsonl")
    ap.add_argument("--v3", action="store_true", help="write teacher_set_v3.jsonl (50/new template + 25/weak template)")
    ap.add_argument("--traced", nargs="*", default=[], help="extra trace jsonls whose ids are excluded (v3)")
    ap.add_argument("--c-result", required=True, nargs="+", help="eval-split result.json of model C (summary.per_template)")
    ap.add_argument("--n-new", type=int, default=60)
    ap.add_argument("--n-weak", type=int, default=40)
    ap.add_argument("--n-self", type=int, default=1500)
    a = ap.parse_args(argv)
    from sensorbench.eval.run_eval import forbidden_train_templates
    from sensorbench.generator.templates import TRAIN_TEMPLATES
    from sensorbench.generator.v2 import TRAIN_V2
    data = Path(a.data)
    rows = read_jsonl(data / "train.jsonl")
    sft = {r.get("id") or r.get("task_id") or (r.get("meta") or {}).get("id") for r in read_jsonl(Path(a.sft))}
    sft.discard(None)
    per = merge_per_template(*[json.loads(Path(f).read_text())["summary"]["per_template"] for f in a.c_result])
    if a.v3:
        traced = read_trace_ids(Path(a.sft))
        for f in a.traced:
            traced |= read_trace_ids(Path(f))
        rows3 = select_v3(rows, traced, per, set(TRAIN_TEMPLATES), set(TRAIN_V2), forbidden_train_templates())
        write_set(rows3, "teacher_set_v3", data)
        c = Counter(r["template"] for r in rows3)
        print(f"== teacher_set_v3: {len(rows3)} items, {len(c)} templates (traced ids excluded: {len(traced)})")
        for t in sorted(c):
            print(f"  {t:70s} {c[t]:4d}")
        return
    teacher, selfd = select(rows, sft, per, set(TRAIN_TEMPLATES), set(TRAIN_V2), forbidden_train_templates(),
                            a.n_new, a.n_weak, n_self=a.n_self)
    assert not ({r["id"] for r in teacher} & {r["id"] for r in selfd})
    for name, rs in (("teacher_set", teacher), ("selfdistill_set", selfd)):
        write_set(rs, name, data)
        c = Counter(r["template"] for r in rs)
        print(f"== {name}: {len(rs)} items, {len(c)} templates")
        for t in sorted(c):
            print(f"  {t:70s} {c[t]:4d}")


if __name__ == "__main__":
    main()
