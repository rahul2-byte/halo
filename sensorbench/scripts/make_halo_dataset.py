"""Build the SensorBench train split and convert it for Halo's environment-arm loader; optionally upload it.

Run with the pinned oracle stack (answers differ under other pandas versions):
    uv run --with pandas==2.3.3 --with numpy==2.4.6 --with pyarrow --with huggingface_hub \
        python sensorbench/scripts/make_halo_dataset.py --n 600 --out /tmp/sb_data [--upload rahulsingh22/sensorbench]
Full train split (6,000 items, pool column):  --n 6000 --sft-n 2000 --repo-prefix full/

Output: <out>/train.parquet (prompt, answer, files, id, template, family, tier; `answer` and `files` are JSON strings,
Arrow needs uniform types) and <out>/files.tar (the files/ CSV tree, extracted in-job). Train split only.
"""
import argparse
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench.generator.build import build_split  # noqa: E402


def convert(out: Path, sft_n: int = 0) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    cols = {
        "prompt": [r["prompt"] for r in rows],
        "answer": [json.dumps(r["answer"], sort_keys=True) for r in rows],
        "files": [json.dumps(r["files"], sort_keys=True) for r in rows],
        "id": [r["id"] for r in rows],
        "template": [r["template"] for r in rows],
        "family": [r["family"] for r in rows],
        "tier": [r["tier"] for r in rows],
    }
    if sft_n:  # row i is seed i, so the first sft_n rows are exactly the items the teacher run uses (build --n sft_n)
        cols["pool"] = ["sft" if i < sft_n else "rl" for i in range(len(rows))]
    path = out / "train.parquet"
    pq.write_table(pa.table(cols), path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sft-n", type=int, default=0,
                    help="add a `pool` column: first N rows 'sft' (teacher items), the rest 'rl'. 0 = no column (smoke set)")
    ap.add_argument("--upload", default=None, help="private HF dataset repo id")
    ap.add_argument("--repo-prefix", default="", help="folder in the repo for the two files, e.g. 'full/' (default: repo root)")
    a = ap.parse_args()
    out = Path(a.out)
    build_split("train", a.n, a.seed, out)
    pq_path = convert(out, a.sft_n)
    tar_path = out / "files.tar"
    with tarfile.open(tar_path, "w") as t:
        t.add(out / "files" / "train", arcname="files/train")
    print(f"wrote {pq_path} and {tar_path} ({a.n} train items)")
    if a.upload:
        from huggingface_hub import HfApi

        api = HfApi()  # HF_TOKEN from the environment
        api.create_repo(a.upload, repo_type="dataset", private=True, exist_ok=True)
        for p in (pq_path, tar_path):
            api.upload_file(path_or_fileobj=str(p), path_in_repo=a.repo_prefix + p.name, repo_id=a.upload, repo_type="dataset")
        print("uploaded ->", a.upload)


if __name__ == "__main__":
    main()
