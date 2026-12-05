"""Select the selfteach2 rejection-sampling item set (train questions the final model has NOT seen).

    uv run --offline --no-project --python 3.12 --with numpy --with pandas==2.3.3 python \
        -m sensorbench.scripts.select_selfteach2 [--out data/selfteach2] [--n-total 2000] [--real-share 0.30] \
        [--shards 8] [--real-seed 100000] [--real-pool-n 1200]

Pool (train seeds only, hard-checked):
  * synthetic: data/sensorbench_v3/train.jsonl (the 33 trained types = TRAIN_V2), minus every id in the final SFT
    set (data/final_mix/final/sft_final_t16_final1p.jsonl + val_final_t16_final1p.jsonl) and minus eval/fresh/unseen/
    eval_real/heldout_real ids;
  * real: data/real_items/train_real/train_real.jsonl plus a fresh train_real build with the existing generator at
    --real-seed (train seed region: seed base + n must stay below the smallest non-train seed base, 1_000_000), minus
    the final-set ids. OPSD (heldout_real-only) templates can never appear: templates_for("train_real") excludes them.

Selection: ~n_total items, of which round(real-share * n_total) real, balanced per template inside each pool
(water-fill, then a seeded shuffle per template). Outputs under --out:
  items.jsonl          the selected rows, sorted by (template, id), unchanged item schema
  real_pool/           the generated real items (train_real.jsonl + files/), kept so the shard tars can reference them
  shards/shard<i>.tar  --shards tars, each with train.jsonl + files/ (ready for eval.sh --items_tar, --split train);
                       rows are dealt round-robin over the sorted list, so every shard mixes templates
  selection_report.json  per-template counts, real share, pool sizes

Leakage guards (hard error): held-out templates, OPSD ids/templates, ids in the final SFT set or any non-train split
file, item seeds >= the eval seed floor. Local code and data only: no network, no paid calls.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench.eval.run_eval import forbidden_train_templates  # noqa: E402
from sensorbench.generator.v2 import TRAIN_V2  # noqa: E402
from sensorbench.scripts.build_sft_mix import eval_seed_floor, id_seed  # noqa: E402

V3 = ROOT / "data/sensorbench_v3"
V3_TRAIN = V3 / "train.jsonl"
REAL_PACKAGED = ROOT / "data/real_items/train_real/train_real.jsonl"
FINAL_SFT = (ROOT / "data/final_mix/final/sft_final_t16_final1p.jsonl",
             ROOT / "data/final_mix/final/val_final_t16_final1p.jsonl")
NON_TRAIN_SPLIT_FILES = (ROOT / "data/real/built/eval_real.jsonl", ROOT / "data/real/built/heldout_real.jsonl")
SEED = "selfteach2"
REAL_ID_PREFIXES = {"bd", "bj", "pl", "rg"}  # real-data item id prefixes (PREFIX in generator/real/build.py)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def all_ids(paths) -> set[str]:
    out = set()
    for p in paths:
        p = Path(p)
        if p.exists():
            for r in read_jsonl(p):
                if isinstance(r, str):
                    out.add(r)
                elif "id" in r:
                    out.add(r["id"])
    return out


def waterfill(pools: dict[str, list[dict]], total: int) -> dict[str, int]:
    """Balanced per-template quota summing to `total` (never more than a pool holds)."""
    take = {t: 0 for t in pools}
    left = total
    while left > 0:
        open_ = [t for t in pools if take[t] < len(pools[t])]
        if not open_:
            break
        t = min(open_, key=lambda x: (take[x], x))
        take[t] += 1
        left -= 1
    return take


def pick(pools: dict[str, list[dict]], quota: dict[str, int], seed: str) -> list[dict]:
    """Deterministic: per template, a seeded shuffle of its pool, first quota[t] rows."""
    out = []
    for t in sorted(quota):
        pool = list(pools.get(t, []))
        random.Random(f"{seed}:{t}").shuffle(pool)
        out += pool[: quota[t]]
    return out


def guard(rows: list[dict], *, final_ids: set[str], non_train_ids: set[str], floor: int, label: str) -> None:
    banned = forbidden_train_templates()
    bad: dict[str, list[str]] = {}
    for r in rows:
        i, t = r.get("id"), str(r.get("template") or "")
        seed = id_seed(i) if i else None
        why = ("heldout_template" if t in banned
               else "opsd" if t.startswith("opsd.") or str(i).startswith("op-") or r.get("family") == "real_grid"
               else "final_sft_id" if i in final_ids
               else "non_train_id" if i in non_train_ids
               else "seed_above_floor" if seed is not None and seed >= floor else None)
        if why:
            bad.setdefault(why, []).append(str(i))
    if bad:
        raise SystemExit(f"LEAKAGE in {label}: " + "; ".join(f"{k}: {len(v)} e.g. {sorted(v)[:3]}" for k, v in sorted(bad.items())))


def build_real_pool(out: Path, n: int, seed: int) -> tuple[list[dict], Path]:
    """Fresh train_real items from the existing generator, written under <out>/real_pool (train seeds only)."""
    from sensorbench.generator.real.build import SPLIT_SEED_BASE, build_split
    floor = min(b for s, b in SPLIT_SEED_BASE.items() if s != "train_real")
    if seed + n >= floor:
        raise SystemExit(f"real seed {seed} + n {n} must stay below the eval_real seed base {floor} (train seeds only)")
    pool_dir = out / "real_pool"
    res = build_split("train_real", n, seed, pool_dir)
    if res["oracle_mismatches"]:
        raise SystemExit(f"{res['oracle_mismatches']} oracle mismatches building the real pool")
    return read_jsonl(pool_dir / "train_real.jsonl"), pool_dir


def pack_shard(rows: list[dict], tar_path: Path, roots: list[tuple[str, Path]]) -> None:
    """Deterministic tar of train.jsonl + every referenced file (arcnames files/<rel>)."""
    def src_of(rel: str) -> Path:
        for prefix, root in roots:
            if rel.startswith(prefix):
                p = root / "files" / rel
                if p.exists():
                    return p
        raise SystemExit(f"no files root has {rel}")

    def norm(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
        return ti

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    jl = tar_path.parent / "train.jsonl"
    jl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), newline="\n")
    rels = sorted({rel for r in rows for rel in r["files"].values()})
    with tarfile.open(tar_path, "w") as tf:
        tf.add(jl, arcname="train.jsonl", filter=norm)
        for rel in rels:
            tf.add(src_of(rel), arcname=f"files/{rel}", filter=norm)
    jl.unlink()


def select(n_total: int, real_share: float, out: Path, real_seed: int, real_pool_n: int,
           shards: int, build_real: bool = True) -> dict:
    floor, _ = eval_seed_floor()
    final_ids = all_ids(FINAL_SFT)
    non_train_ids = all_ids(NON_TRAIN_SPLIT_FILES)

    v3_rows = read_jsonl(V3_TRAIN)
    v3_templates = {r["template"] for r in v3_rows}
    if v3_templates != set(TRAIN_V2):
        raise SystemExit(f"v3 train templates != TRAIN_V2 ({len(v3_templates)} vs {len(TRAIN_V2)})")
    syn_pool_rows = [r for r in v3_rows if r["id"] not in final_ids]
    guard(syn_pool_rows, final_ids=final_ids, non_train_ids=non_train_ids, floor=floor, label="v3 train")

    real_rows = [r for r in read_jsonl(REAL_PACKAGED) if r["id"] not in final_ids]
    if build_real:
        gen_rows, pool_dir = build_real_pool(out, real_pool_n, real_seed)
        real_rows += [r for r in gen_rows if r["id"] not in final_ids]
    else:
        pool_dir = out / "real_pool"
    guard(real_rows, final_ids=final_ids, non_train_ids=non_train_ids, floor=floor, label="real train")

    real_quota_total = min(round(n_total * real_share), len(real_rows))
    syn_quota_total = n_total - real_quota_total
    syn_pools: dict[str, list[dict]] = {}
    for r in syn_pool_rows:
        syn_pools.setdefault(r["template"], []).append(r)
    real_pools: dict[str, list[dict]] = {}
    for r in real_rows:
        real_pools.setdefault(r["template"], []).append(r)
    selected = (pick(syn_pools, waterfill(syn_pools, syn_quota_total), SEED)
                + pick(real_pools, waterfill(real_pools, real_quota_total), SEED + ":real"))
    selected.sort(key=lambda r: (r["template"], r["id"]))
    guard(selected, final_ids=final_ids, non_train_ids=non_train_ids, floor=floor, label="selected")

    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in selected), newline="\n")

    shard_dir = out / "shards"
    roots = [("train_real/", pool_dir), ("train_real/", ROOT / "data/real_items/train_real"), ("train/", V3)]
    for i in range(shards):
        pack_shard(selected[i::shards], shard_dir / f"shard{i}.tar", roots)

    counts = Counter(r["template"] for r in selected)
    real_n = sum(1 for r in selected if r["id"].split("-")[0] in REAL_ID_PREFIXES)
    report = {"n_total": len(selected), "real": real_n, "real_share": round(real_n / len(selected), 4),
              "synthetic": len(selected) - real_n, "real_quota_total": real_quota_total,
              "syn_pool": len(syn_pool_rows), "real_pool": len(real_rows), "real_seed": real_seed,
              "shards": shards, "per_shard": len(selected) // shards, "seeds_per_item": 4,
              "final_ids_excluded": len(final_ids), "eval_seed_floor": floor,
              "per_template": dict(sorted(counts.items()))}
    (out / "selection_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data/selfteach2"))
    ap.add_argument("--n-total", type=int, default=2000)
    ap.add_argument("--real-share", type=float, default=0.30, help="max share of real-data train items")
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--real-seed", type=int, default=100_000, help="train-seed base for the fresh real pool")
    ap.add_argument("--real-pool-n", type=int, default=1200, help="size of the fresh real pool to generate")
    ap.add_argument("--no-build-real", action="store_true", help="reuse an existing real_pool/ instead of generating")
    a = ap.parse_args(argv)
    rep = select(a.n_total, a.real_share, Path(a.out), a.real_seed, a.real_pool_n, a.shards,
                 build_real=not a.no_build_real)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_template"}, indent=1))
    for t, n in rep["per_template"].items():
        print(f"  {t:65s} {n}")
    return rep


if __name__ == "__main__":
    main()
