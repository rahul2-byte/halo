"""Build a split locally and pack it into a tar for eval.sh (`--items_tar`, any split label).

The real-data splits need raw data under data/real/raw, which job/Modal images do not have, so build here, upload the
tar, and run `eval.sh <model> --split heldout_real --items_tar <tar>`.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python \
        sensorbench/scripts/package_items.py --split heldout_real --n 200 --out /tmp/items_heldout_real.tar

The judged 40-type eval set (all ALL_V2 question types, split label `eval`) as 8 batch tars of 5 types each, for a
parallel 8-GPU scoring run (each GPU: `eval.sh <model> --split eval --items_tar data/items/eval40_batchK.tar`):

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python \
        sensorbench/scripts/package_items.py --split eval --n 200 --seed 0 --batch-types 5 \
        --out data/items/eval40_batch.tar        # writes data/items/eval40_batch1.tar .. eval40_batch8.tar

Tar layout: <split>.jsonl + files/<split>/<id>/*.csv (the build layout; rows' `files` paths are relative to files/).
With --batch-types K, each tar holds the <split>.jsonl rows of its K template types only (plus their files), numbered
<stem><i>.tar next to --out. Local only: no network, no paid calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

REAL_SPLITS = ("train_real", "eval_real", "heldout_real")
V1_SPLITS = ("train", "eval", "fresh", "eval_v1", "fresh_v1")


def build(split: str, n: int, seed: int, out: Path) -> dict:
    if split in REAL_SPLITS:
        from sensorbench.generator.real.build import build_split
        res = build_split(split, n, seed, out)
        if res["oracle_mismatches"]:
            raise SystemExit(f"{res['oracle_mismatches']} oracle mismatches building {split}")
        return res
    if split in V1_SPLITS:
        from sensorbench.generator.build import build_split
        return build_split(split, n, seed, out)
    raise SystemExit(f"unknown split {split}")


def pack(src: Path, split: str, tar_path: Path, jl: Path | None = None) -> list[str]:
    """Deterministic tar (sorted members, zeroed mtime/owner) of <split>.jsonl and every file the rows reference.
    `jl` overrides the jsonl to pack (batch mode packs a subset of the built rows; files stay in src/files)."""
    jl = jl or src / f"{split}.jsonl"
    rows = [json.loads(l) for l in jl.read_text().splitlines() if l.strip()]
    rels = sorted({rel for r in rows for rel in r["files"].values()})
    tar_path.parent.mkdir(parents=True, exist_ok=True)

    def norm(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
        return ti

    with tarfile.open(tar_path, "w") as tf:
        tf.add(jl, arcname=f"{split}.jsonl", filter=norm)
        for rel in rels:
            tf.add(src / "files" / rel, arcname=f"files/{rel}", filter=norm)
    return [r["id"] for r in rows]


def pack_batches(src: Path, split: str, out: Path, batch_types: int) -> list[dict]:
    """One tar per group of `batch_types` template types: <out stem><i>.tar (i from 1), each with the rows of its
    types in <split>.jsonl plus their files. Returns one summary dict per tar."""
    rows = [json.loads(l) for l in (src / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    by_tpl: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tpl[r["template"]].append(r)
    tpls = sorted(by_tpl)
    if batch_types <= 0 or batch_types >= len(tpls):
        raise SystemExit(f"--batch-types must be in 1..{len(tpls) - 1} for {len(tpls)} template types")
    summaries = []
    with tempfile.TemporaryDirectory(prefix="sb_pack_batch_") as td:
        jl_dir = Path(td)
        for i in range(0, len(tpls), batch_types):
            chunk = tpls[i:i + batch_types]
            keep = set(chunk)
            jl = jl_dir / f"{split}.jsonl"
            with jl.open("w", newline="\n") as f:
                for r in rows:
                    if r["template"] in keep:
                        f.write(json.dumps(r, sort_keys=True) + "\n")
            tar_path = out.with_name(f"{out.stem}{i // batch_types + 1}{out.suffix}")
            ids = pack(src, split, tar_path, jl=jl)
            summaries.append({"split": split, "tar": str(tar_path), "types": chunk, "rows": len(ids),
                              "sha256": hashlib.sha256(tar_path.read_bytes()).hexdigest()})
            print(summaries[-1])
    return summaries


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=REAL_SPLITS + V1_SPLITS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="tar path to write")
    ap.add_argument("--batch-types", type=int, default=0,
                    help="if >0, write one tar per group of K template types as <out stem><i>.tar instead of a single tar")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="sb_pack_") as td:
        src = Path(td)
        build(a.split, a.n, a.seed, src)
        if a.batch_types > 0:
            pack_batches(src, a.split, Path(a.out), a.batch_types)
            return {"split": a.split, "batch_types": a.batch_types, "tars": a.out}
        ids = pack(src, a.split, Path(a.out))
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    res = {"split": a.split, "rows": len(ids), "tar": a.out, "sha256": sha}
    print(res)
    return res


if __name__ == "__main__":
    main()
