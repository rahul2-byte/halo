"""Build the answer-key audit item sets under data/audit/ (data/ is gitignored).

Reuses the existing generation code, no reimplementation:
  eval/unseen  -> sensorbench.generator.build.build_split (exactly what eval.sh builds for
                  `--split eval --n 100 --seed 0` / `--split unseen --n 120 --seed 0`)
  eval_real    -> the already-built data/real/built/eval_real.jsonl (+ its files/)
  eval_real_extra -> items 101-200 of data/items/items_eval_real.tar (the 200-item eval_real tar; the
                  first 100 rows are the built eval_real.jsonl), tar extracted under <out>/eval_real_tar
  heldout_real -> the already-built data/real/built/heldout_real.jsonl (data_root data/real/built)
  hard         -> train items no strong model ever solved:
                    - v2 selfdistill items with pass rate 0 (data/sensorbench_v2/selfdistill/pass_rates.jsonl,
                      n_correct == 0), rows from data/sensorbench_v2/train.jsonl
                    - v3 multipath items with no accepted attempt in
                      data/sensorbench_v3/teacher_out/teacher_attempts.jsonl, rows from data/sensorbench_v3/train.jsonl
                    - real items with no accepted attempt in
                      data/real_items/teacher_out/teacher_attempts.jsonl, rows from data/real_items/train_real/train_real.jsonl
                  their CSVs are copied into <out>/hard_data/files/ so one --data-root serves the whole set
  smoke        -> the first 3 eval items (tiny end-to-end test, run with a small --max-usd)

Outputs under --out (default data/audit):
  <set>.jsonl     the items file for teacher_traces.py --items (one row per item)
  gen/eval/, gen/unseen/   built splits incl. files/ (the --data-root for those sets)
  hard_data/files/         merged CSV tree for the hard set (its --data-root)
  sets.json       {set: {items, data_root, n}} with repo-relative paths, read by runs/run_audit.sh
                  and audit_report.py

Item rows keep the generator/built format, with one deliberate change: `template` is renamed to
`audit_template`. teacher_traces.py --items silently drops rows whose `template` is a held-out
template (training-data hygiene), but this audit must run exactly the eval/unseen items, held-out
templates included; audit_report.py joins the template back by id from these files.

    uv run --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python \
        -m sensorbench.scripts.build_audit_items --out data/audit
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EVAL_N, UNSEEN_N, EVAL_SEED = 100, 120, 0
SMOKE_N = 3
EVAL_REAL_EXTRA_START = 100  # items 101+ of the 200-item eval_real tar (items 1-100 = built eval_real.jsonl)

V2 = ROOT / "data" / "sensorbench_v2"
V3 = ROOT / "data" / "sensorbench_v3"
REAL = ROOT / "data" / "real"
REAL_ITEMS = ROOT / "data" / "real_items"
EVAL_REAL_TAR = ROOT / "data" / "items" / "items_eval_real.tar"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), newline="\n")


def audit_row(row: dict) -> dict:
    """Same item format, but the template rides under `audit_template` (see module docstring)."""
    out = {k: v for k, v in row.items() if k != "template"}
    out["audit_template"] = row.get("template")
    return out


def build_generated(out: Path, split: str, n: int, seed: int) -> tuple[list[dict], Path]:
    """Build a v1/v2 split with the generator itself; returns (rows, data_root)."""
    from sensorbench.generator.build import build_split
    gen = out / "gen" / split
    build_split(split, n, seed, gen)  # writes gen/<split>.jsonl + gen/files/<split>/<id>/*.csv
    return read_jsonl(gen / f"{split}.jsonl"), gen


def copy_files(rows: list[dict], src_root: Path, dst_root: Path) -> int:
    """Copy every row's files into dst_root/files/, preserving the relative paths the rows reference."""
    n = 0
    for r in rows:
        for rel in r["files"].values():
            src, dst = src_root / "files" / rel, dst_root / "files" / rel
            if not src.exists():
                raise SystemExit(f"missing data file {src} (item {r['id']})")
            if dst.exists():
                if dst.stat().st_size != src.stat().st_size:
                    raise SystemExit(f"file collision with different content: {dst}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
    return n


def no_accepted_ids(attempts_path: Path) -> set[str]:
    """Item ids in a teacher_attempts.jsonl with no attempt row whose `accepted` is true."""
    accepted: set[str] = set()
    all_ids: set[str] = set()
    for a in read_jsonl(attempts_path):
        all_ids.add(a["id"])
        if a.get("accepted"):
            accepted.add(a["id"])
    return all_ids - accepted


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "audit"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets: dict[str, dict] = {}

    def rel(p: Path) -> str:
        return str(p.resolve().relative_to(ROOT))

    # 1. eval: the 100 items the eval command scores (--split eval --n 100, seed 0)
    rows, gen = build_generated(out, "eval", EVAL_N, EVAL_SEED)
    write_jsonl(out / "eval.jsonl", [audit_row(r) for r in rows])
    sets["eval"] = {"items": rel(out / "eval.jsonl"), "data_root": rel(gen), "n": len(rows)}

    # 2. unseen: the 120 unseen-type items (--split unseen --n 120, seed 0)
    rows, gen = build_generated(out, "unseen", UNSEEN_N, EVAL_SEED)
    write_jsonl(out / "unseen.jsonl", [audit_row(r) for r in rows])
    sets["unseen"] = {"items": rel(out / "unseen.jsonl"), "data_root": rel(gen), "n": len(rows)}

    # 3. eval_real: every row of the built real eval split (first 100 of the 200-item eval_real tar)
    real_rows = read_jsonl(REAL / "built" / "eval_real.jsonl")
    write_jsonl(out / "eval_real.jsonl", [audit_row(r) for r in real_rows])
    sets["eval_real"] = {"items": rel(out / "eval_real.jsonl"), "data_root": rel(REAL / "built"), "n": len(real_rows)}

    # 3b. eval_real_extra: items 101-200 of the 200-item eval_real tar (data/items/items_eval_real.tar,
    #     built by `package_items.py --split eval_real --n 200`); tar extracted under <out>/eval_real_tar
    if not EVAL_REAL_TAR.exists():
        raise SystemExit(f"missing {EVAL_REAL_TAR}; run `python -m sensorbench.scripts.package_items --split eval_real --n 200 --out data/items/items_eval_real.tar`")
    import tarfile
    tar_dir = out / "eval_real_tar"
    if not (tar_dir / "eval_real.jsonl").exists():
        tar_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(EVAL_REAL_TAR) as tf:
            tf.extractall(tar_dir, filter="data")
    tar_rows = read_jsonl(tar_dir / "eval_real.jsonl")
    extra = tar_rows[EVAL_REAL_EXTRA_START:]
    if len(tar_rows) <= EVAL_REAL_EXTRA_START:
        raise SystemExit(f"{EVAL_REAL_TAR} has only {len(tar_rows)} rows; expected > {EVAL_REAL_EXTRA_START}")
    if [r["id"] for r in tar_rows[:len(real_rows)]] != [r["id"] for r in real_rows]:
        raise SystemExit("tar prefix does not match the built eval_real.jsonl")
    write_jsonl(out / "eval_real_extra.jsonl", [audit_row(r) for r in extra])
    sets["eval_real_extra"] = {"items": rel(out / "eval_real_extra.jsonl"), "data_root": rel(tar_dir), "n": len(extra)}

    # 3c. heldout_real: every row of the built real heldout split
    held_rows = read_jsonl(REAL / "built" / "heldout_real.jsonl")
    write_jsonl(out / "heldout_real.jsonl", [audit_row(r) for r in held_rows])
    sets["heldout_real"] = {"items": rel(out / "heldout_real.jsonl"), "data_root": rel(REAL / "built"), "n": len(held_rows)}

    # 4. hard: train items no strong model ever solved (v2 pass-rate-0 + v3/real no accepted teacher attempt)
    pr = read_jsonl(V2 / "selfdistill" / "pass_rates.jsonl")
    v2_zero = {r["id"] for r in pr if r.get("n_correct") == 0}
    v3_zero = no_accepted_ids(V3 / "teacher_out" / "teacher_attempts.jsonl")
    real_zero = no_accepted_ids(REAL_ITEMS / "teacher_out" / "teacher_attempts.jsonl")
    v2_rows = {r["id"]: r for r in read_jsonl(V2 / "train.jsonl")}
    v3_rows = {r["id"]: r for r in read_jsonl(V3 / "train.jsonl")}
    real_rows_by_id = {r["id"]: r for r in read_jsonl(REAL_ITEMS / "train_real" / "train_real.jsonl")}
    hard: list[dict] = []
    missing: list[str] = []
    for _src, ids, store in ((V2, v2_zero, v2_rows), (V3, v3_zero, v3_rows), (REAL_ITEMS / "train_real", real_zero, real_rows_by_id)):
        for i in sorted(ids):
            if i not in store:
                missing.append(i)
                continue
            hard.append(store[i])
    if missing:
        raise SystemExit(f"hard-set ids missing from their train jsonl: {missing}")
    hard_data = out / "hard_data"
    if hard_data.exists():
        shutil.rmtree(hard_data)
    for src, ids, store in ((V2, v2_zero, v2_rows), (V3, v3_zero, v3_rows), (REAL_ITEMS / "train_real", real_zero, real_rows_by_id)):
        copy_files([store[i] for i in sorted(ids)], src, hard_data)
    write_jsonl(out / "hard.jsonl", [audit_row(r) for r in hard])
    sets["hard"] = {"items": rel(out / "hard.jsonl"), "data_root": rel(hard_data), "n": len(hard),
                    "parts": {"v2_pass_rate_0": len(v2_zero), "v3_no_accepted": len(v3_zero),
                              "real_no_accepted": len(real_zero)}}

    # smoke: first SMOKE_N eval items, same data root as the eval set
    eval_rows = read_jsonl(out / "eval.jsonl")
    write_jsonl(out / "smoke.jsonl", eval_rows[:SMOKE_N])
    sets["smoke"] = {"items": rel(out / "smoke.jsonl"), "data_root": sets["eval"]["data_root"], "n": SMOKE_N}

    (out / "sets.json").write_text(json.dumps({"sets": sets}, indent=2) + "\n")
    summary = {name: {"n": s["n"], "items": s["items"], "data_root": s["data_root"], **({"parts": s["parts"]} if "parts" in s else {})}
               for name, s in sets.items()}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
