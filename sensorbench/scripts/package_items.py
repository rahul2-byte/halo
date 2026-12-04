"""Build a split locally and pack it into a tar for eval.sh (`--items_tar`, any split label).

The real-data splits need raw data under data/real/raw, which job/Modal images do not have, so build here, upload the
tar, and run `eval.sh <model> --split heldout_real --items_tar <tar>`.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python \
        sensorbench/scripts/package_items.py --split heldout_real --n 200 --out /tmp/items_heldout_real.tar

Tar layout: <split>.jsonl + files/<split>/<id>/*.csv (the build layout; rows' `files` paths are relative to files/).
Local only: no network, no paid calls.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

REAL_SPLITS = ("train_real", "eval_real", "heldout_real")
V1_SPLITS = ("train", "eval", "fresh")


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


def pack(src: Path, split: str, tar_path: Path) -> list[str]:
    """Deterministic tar (sorted members, zeroed mtime/owner) of <split>.jsonl and every file the rows reference."""
    import json
    jl = src / f"{split}.jsonl"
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


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=REAL_SPLITS + V1_SPLITS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="tar path to write")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="sb_pack_") as td:
        src = Path(td)
        build(a.split, a.n, a.seed, src)
        ids = pack(src, a.split, Path(a.out))
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    res = {"split": a.split, "rows": len(ids), "tar": a.out, "sha256": sha}
    print(res)
    return res


if __name__ == "__main__":
    main()
