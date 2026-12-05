"""Convert the frozen RL pool into Halo's environment-arm dataset (train.parquet + files.tar).

The pool is data/frozen_questions/v1/rl_pool.jsonl with files_rl.tar (items/<id>/<csv>). The env resolves each
`files` path under <data_root>/files, so the tar is re-rooted to files/items/... here. Rows are never used for SFT.

Usage (pinned oracle stack, same as make_halo_dataset.py):
    uv run --offline --no-project --python 3.12 --with pandas==2.3.3 --with numpy==2.4.6 --with pyarrow \
        python sensorbench/scripts/make_rl_dataset.py --out <dir> [--exclude-families a,b] [--limit N]

--exclude-families drops RL-pool types before training (the DAPO pre-filter used when online filtering is absent).
"""
import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

POOL_DIR = Path(__file__).resolve().parents[2] / "data" / "frozen_questions" / "v1"
COLUMNS = ("prompt", "answer", "files", "id", "template", "family", "tier", "pool")


def load_rows(pool_jsonl: Path, exclude: set[str], exclude_types: set[str], limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in pool_jsonl.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["family"] not in exclude and r["template"] not in exclude_types]
    return rows[:limit] if limit else rows


def write_parquet(rows: list[dict], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = {
        "prompt": [r["prompt"] for r in rows],
        "answer": [json.dumps(r["answer"], sort_keys=True) for r in rows],
        "files": [json.dumps(r["files"], sort_keys=True) for r in rows],
        "id": [r["id"] for r in rows],
        "template": [str(r["template"]) for r in rows],
        "family": [r["family"] for r in rows],
        "tier": [str(r["tier"]) for r in rows],
        "pool": [r["pool"] for r in rows],
    }
    pq.write_table(pa.table({k: cols[k] for k in COLUMNS}), path)


def write_files_tar(src_tar: Path, ids: set[str], out_tar: Path) -> int:
    """Re-root items/<id>/... to files/items/<id>/... for the rows kept, so the env finds every CSV."""
    count = 0
    with tarfile.open(src_tar) as src, tarfile.open(out_tar, "w") as dst:
        for member in src.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 3 or parts[0] != "items" or parts[1] not in ids:
                continue
            info = tarfile.TarInfo(name=f"files/{member.name}")
            info.size = member.size
            dst.addfile(info, src.extractfile(member))
            count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=Path, default=POOL_DIR / "rl_pool.jsonl")
    ap.add_argument("--files-tar", type=Path, default=POOL_DIR / "files_rl.tar")
    ap.add_argument("--exclude-families", default="", help="comma-separated family names to drop")
    ap.add_argument("--exclude-types", type=Path, default=None, help="file of template keys (eval types) to drop, one per line")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    exclude = {x.strip() for x in a.exclude_families.split(",") if x.strip()}
    exclude_types = {x.strip() for x in a.exclude_types.read_text().splitlines() if x.strip()} if a.exclude_types else set()
    rows = load_rows(a.pool, exclude, exclude_types, a.limit)
    if not rows:
        raise SystemExit("no rows left after filtering")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_parquet(rows, out / "train.parquet")
    n_files = write_files_tar(a.files_tar, {r["id"] for r in rows}, out / "files.tar")
    print(f"rows={len(rows)} files={n_files} excluded_families={sorted(exclude)} excluded_types={len(exclude_types)}")
    print("pools:", dict(Counter(r["pool"] for r in rows)))
    print("families:", len({r["family"] for r in rows}))


if __name__ == "__main__":
    main()
