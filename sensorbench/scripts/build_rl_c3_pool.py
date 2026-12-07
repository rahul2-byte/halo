"""RL cycle 3 pool: fresh items of TRAINED templates, weighted to rl_c1's weak templates, hardest by measured features.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,pyarrow \
        python -m sensorbench.scripts.build_rl_c3_pool --out data/rl_c3 \
        --c2a ../runs/rl_c2/raw/c2A_0.jsonl ... --evalhard ../runs/rl_c3/ref_rl_c1/rl_c1_fixed.jsonl

Weakness (no new sampling): per template, smoothed seed-0 miss rate of rl-c1-merged on the 2,400 fresh c2 candidates
(stage A) plus rl_c1's (merged-r10) miss fraction on its eval-hard-v1 trained-hard items. Allocation: FLOOR rows per
trained template, the rest proportional to weakness. Inside a template: candidates from fresh train-split seeds
(SEED_BASE + k*SEED_STRIDE + j), both oracles must agree, ranked by eval.hard_v1.hardness (rows, files, columns,
missing fraction, UTC offsets, question length), hardest first, skipping any candidate that hits a train/RL/eval pool.
Held-out templates are never generated (generate_v2 refuses them on the train split; check_train_dataset re-checks).
"""
from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from sensorbench.eval import hard_v1, leakage
from sensorbench.generator.v2 import HELDOUT_V2, TRAIN_V2, generate_v2, task_id
from sensorbench.scripts.check_train_dataset import check_rows
from sensorbench.scripts.freeze_questions import files_sha, sha_text

SEED_BASE = 960_000          # train-split seeds: c1 pool max 900,195; c2 950,000-952,399; < 1e6 (eval/fresh bases)
SEED_STRIDE = 1_000
N_TOTAL = 480                # 60 steps x 8 prompts
FLOOR = 4                    # every trained template keeps some rows (forgetting guard)
CAND_FACTOR, CAND_MIN = 3, 12
# pools a model may have trained on or been evaluated with that leakage.TRAIN/EVAL globs do not list
EXTRA_POOLS = ("data/eval_hard_v1/eval.jsonl", "data/sft_r3/items/train.jsonl", "data/sft_r3/train/sft_r3_mix.jsonl",
               "data/sft_r3b/sft_r3b_mix.jsonl", "data/selfteach2/items.jsonl")
EXTRA_FILE_DIRS = ("data/eval_hard_v1/files", "data/sft_r3/items/files")


def weakness(c2a_eps: list[dict], evalhard_eps: list[dict], evalhard_items: dict[str, dict]) -> dict[str, float]:
    """template -> (misses+1)/(n+2) on the c2 stage-A candidates + miss fraction on eval-hard-v1 trained-hard."""
    n, miss = Counter(), Counter()
    for e in c2a_eps:
        n[e["template"]] += 1
        miss[e["template"]] += e["objective"] < 1
    hn, hmiss = Counter(), Counter()
    for e in evalhard_eps:
        it = evalhard_items.get(e["id"])
        if it and it.get("stratum") == "trained-hard":
            hn[it["template"]] += 1
            hmiss[it["template"]] += e["objective"] < 1
    return {t: round((miss[t] + 1) / (n[t] + 2) + (hmiss[t] / hn[t] if hn[t] else 0.0), 5) for t in sorted(TRAIN_V2)}


def allocate(weak: dict[str, float], total: int = N_TOTAL, floor: int = FLOOR) -> dict[str, int]:
    """FLOOR each, the remainder by largest-remainder apportionment on weakness. Sums to exactly `total`."""
    tpls = sorted(weak)
    if floor * len(tpls) > total:
        raise ValueError(f"floor {floor} x {len(tpls)} templates exceeds total {total}")
    rest, s = total - floor * len(tpls), sum(weak.values())
    quota = {t: rest * weak[t] / s for t in tpls}
    out = {t: floor + int(quota[t]) for t in tpls}
    left = total - sum(out.values())
    for t in sorted(tpls, key=lambda t: (-(quota[t] - int(quota[t])), t))[:left]:
        out[t] += 1
    return out


def candidates(t: str, n: int, drops: Counter) -> list[hard_v1.Cand]:
    k, out = sorted(TRAIN_V2).index(t), []
    if n > SEED_STRIDE:
        raise ValueError(f"{t}: {n} candidates exceed the seed stride {SEED_STRIDE}")
    for j in range(n):
        seed = SEED_BASE + k * SEED_STRIDE + j
        try:
            task = generate_v2(t, seed, "train", paraphrased=True)
        except RuntimeError:
            drops[(t, "degenerate")] += 1
            continue
        if not hard_v1._two_oracles_agree(t, task):
            drops[(t, "oracle_disagree")] += 1
            continue
        out.append(hard_v1.Cand(t, seed, task_id(task), task, "train", task.schema_id, False))
    return out


def build_index(root: Path) -> leakage.PoolIndex:
    idx = leakage.build_index()
    for rel in EXTRA_POOLS:
        p = root / rel
        if p.exists():
            idx.add_path(p)
        else:
            idx.missing.append(rel)
    for rel in EXTRA_FILE_DIRS:
        d = root / rel
        if not d.exists():
            idx.missing.append(rel)
            continue
        for f in d.rglob("*.csv"):
            idx.file_bytes.setdefault(leakage.sha(f.read_bytes()), f"{rel}:{f.name}")
    return idx


def pool_row(c: hard_v1.Cand) -> dict:
    row = c.task.row("train", c.id)
    row["files"] = {name: f"items/{c.id}/{name}" for name in c.task.files}
    row.update(pool="P1", source="fresh_c3", split="train", real=False, replaced=None,
               prompt_sha=sha_text(row["prompt"]), files_sha=files_sha(c.task.files),
               hardness=c.h, features=c.feats)
    return row


def build(out: Path, weak: dict[str, float], root: Path) -> dict:
    if set(weak) & set(HELDOUT_V2):
        raise SystemExit(f"held-out template in the weakness table: {sorted(set(weak) & set(HELDOUT_V2))}")
    alloc = allocate(weak)
    idx = build_index(root)
    drops: Counter = Counter()
    picked: list[hard_v1.Cand] = []
    for t, q in alloc.items():
        cands = candidates(t, max(CAND_MIN, CAND_FACTOR * q), drops)
        got = hard_v1.select(cands, q, idx, drops)  # sets feats + hardness, hardest first, skips pool hits
        if len(got) < q:
            drops[(t, "short")] += q - len(got)
        picked += got
    rows = [pool_row(c) for c in picked]
    check_rows(rows)
    files_by_id = {c.id: c.task.files for c in picked}
    leak = leakage.check_pools(rows, idx, files_by_id)
    dup = leakage.internal_duplicates(rows)
    (out / "pool").mkdir(parents=True, exist_ok=True)
    with open(out / "pool" / "rl_c3_pool.jsonl", "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with tarfile.open(out / "pool" / "files_rl_c3.tar", "w") as tf:
        for c in picked:
            for name, text in sorted(c.task.files.items()):
                data = text.encode("utf-8")
                info = tarfile.TarInfo(f"items/{c.id}/{name}")
                info.size = len(data)
                tf.addfile(info, BytesIO(data))
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["template"]].append(r["hardness"])
    report = {"n_rows": len(rows), "allocation": alloc, "weakness": weak,
              "per_template": {t: {"n": len(v), "hardness_mean": round(sum(v) / len(v), 4)} for t, v in sorted(by_t.items())},
              "tiers": dict(Counter(r["tier"] for r in rows)),
              "drops": {f"{t}|{why}": n for (t, why), n in sorted(drops.items())},
              "seed_range": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)],
              "heldout_templates_in_pool": sorted({r["template"] for r in rows} & set(HELDOUT_V2)),
              "leakage": {"n_hits": leak["n_hits"], "hits": leak["hits"], "pools_read": len(leak["pools_read"]),
                          "pools_missing": leak["pools_missing"], "files_checked": leak["files_checked"]},
              "internal_duplicates": dup}
    (out / "pool" / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    if leak["n_hits"] or dup or len(rows) != sum(alloc.values()):
        raise SystemExit(f"pool check failed: leak hits {leak['n_hits']}, dups {dup}, rows {len(rows)}/{sum(alloc.values())}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c2a", type=Path, nargs="+", required=True, help="rl_c2 stage-A raw episode files (rl-c1-merged)")
    ap.add_argument("--evalhard", type=Path, required=True, help="rl_c1 eval-hard-v1 trajectories (one file, 320 eps)")
    ap.add_argument("--items", type=Path, default=hard_v1.ROOT / "data/eval_hard_v1/eval.jsonl")
    a = ap.parse_args(argv)
    c2a = [json.loads(l) for p in a.c2a for l in p.read_text().splitlines() if l.strip()]
    ev = [json.loads(l) for l in a.evalhard.read_text().splitlines() if l.strip()]
    items = {r["id"]: r for r in (json.loads(l) for l in a.items.read_text().splitlines() if l.strip())}
    rep = build(a.out, weakness(c2a, ev, items), hard_v1.ROOT)
    print(json.dumps({k: rep[k] for k in ("n_rows", "tiers", "seed_range", "heldout_templates_in_pool", "leakage")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
