"""Leakage check of an eval item set against every training / RL / earlier-eval pool.

Keys compared (a hit on ANY key is a leak): item id, (template, seed), (template, params-hash), the whole-item
file hash, every single data file's hash, and the exact normalised question text. `check_pools` returns the hits and
the list of pools that could not be read (a missing pool is reported, never silently ignored).

    python -m sensorbench.eval.leakage --items <items.jsonl> --files-root <dir with files/eval/...>
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../halo-private
WHITE = ROOT.parent
DATA = ROOT / "data"

# every pool a model may have trained on (train / RL / SFT mixes / teacher traces) ...
TRAIN_POOL_GLOBS = (
    "data/frozen_questions/v1/sft_pool.jsonl", "data/frozen_questions/v1/rl_pool.jsonl",   # SFT pool, RL c1 pool
    "data/final_mix/**/*.jsonl", "data/final_mix/q35/*.jsonl",                             # every SFT mix (q35 explicit)
    "data/rl_c2/pool/rl_c2_pool.jsonl", "data/rl_c2/cand/*.jsonl", "data/rl_c2/cand/*.tar",  # RL c2 pool + candidates
    "data/rl_c2/dataset/train.parquet", "data/rl_c2/dataset/files.tar",                    # RL c2 dataset (c2-rem is a subset)
    "data/rl_c3/pool/rl_c3_pool.jsonl", "data/rl_c3/pool/files_rl_c3.tar",                 # RL c3 pool (build_rl_c3_pool.py)
    "data/sensorbench_v2/**/*.jsonl", "data/sensorbench_v2/*.tar",
    "data/sensorbench_v3/**/*.jsonl", "data/sensorbench_v3/*.tar",
    "data/glm_traces/**/*.jsonl", "data/hard/v1/*.jsonl", "../data/teacher_q35/*.jsonl",
)
# ... and every earlier eval pool (eval100 is a subset of the eval40 batch tars)
EVAL_POOL_GLOBS = (
    "data/items/*.tar", "data/audit/*.jsonl", "data/real/built/*.jsonl", "data/frozen_questions/v1/files_*.tar",
    "../runs/eval100_ids.txt", "../runs/qwen35/build/eval40_all.tar", "../runs/bigmodel/items/all.jsonl",
)
SELF_MARK = "eval_hard_v1"           # the set under test is never part of its own index
ID_SEED_RE = re.compile(r"-(\d{4,9})(?:-\d{2})?$")


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def files_hash(files: dict) -> str:
    """Whole-item hash of {name: text}; the same recipe as freeze_questions.files_sha."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode("utf-8") + b"\0" + files[name].encode("utf-8") + b"\0")
    return h.hexdigest()


def params_hash(params: dict) -> str:
    return sha(json.dumps(params, sort_keys=True, default=str))


def seed_of(row: dict) -> int | None:
    if isinstance(row.get("seed"), int):
        return row["seed"]
    m = ID_SEED_RE.search(str(row.get("id", "")))
    return int(m.group(1)) if m else None


def question_of(row: dict) -> str | None:
    p = row.get("prompt")
    if isinstance(p, str):
        return p
    if isinstance(p, list):  # chat rows: the first user message is the question
        for m in p:
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                return m["content"]
    return None


class PoolIndex:
    """Hash index of every row/file of the pools; `sources` lists what was read, `missing` what was not."""

    def __init__(self):
        self.ids: dict[str, str] = {}
        self.template_seed: dict[tuple, str] = {}
        self.template_params: dict[tuple, str] = {}
        self.prompts: dict[str, str] = {}
        self.item_files: dict[str, str] = {}
        self.file_bytes: dict[str, str] = {}
        self.sources: dict[str, int] = {}
        self.missing: list[str] = []

    def add_row(self, row: dict, src: str) -> None:
        if "id" in row:
            self.ids.setdefault(str(row["id"]), src)
        seed, tpl = seed_of(row), row.get("template")
        if tpl is not None and seed is not None:
            self.template_seed.setdefault((str(tpl), seed), src)
        if tpl is not None and isinstance(row.get("params"), dict):
            self.template_params.setdefault((str(tpl), params_hash(row["params"])), src)
        q = question_of(row)
        if q:
            self.prompts.setdefault(sha(norm_text(q)), src)
        if isinstance(row.get("files_sha"), str):
            self.item_files.setdefault(row["files_sha"], src)

    def add_jsonl(self, path: Path) -> None:
        n = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    self.add_row(row, path.name)
                    n += 1
        self.sources[str(path)] = n

    def add_tar(self, path: Path) -> None:
        n = 0
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                data = tf.extractfile(m).read()
                if m.name.endswith(".jsonl"):
                    for line in data.decode().splitlines():
                        if line.strip():
                            self.add_row(json.loads(line), path.name)
                            n += 1
                elif m.name.endswith(".csv"):
                    self.file_bytes.setdefault(sha(data), f"{path.name}:{m.name}")
        self.sources[str(path)] = n

    def add_id_list(self, path: Path) -> None:
        ids = [x.split()[0] for x in path.read_text().splitlines() if x.strip()]
        for i in ids:
            self.add_row({"id": i}, path.name)
        self.sources[str(path)] = len(ids)

    def add_parquet(self, path: Path) -> None:
        import pandas as pd  # noqa: PLC0415  only for the parquet pools
        df = pd.read_parquet(path)
        for row in df.to_dict("records"):
            self.add_row({k: (v if not hasattr(v, "tolist") else v.tolist()) for k, v in row.items()}, path.name)
        self.sources[str(path)] = len(df)

    def add_path(self, path: Path) -> None:
        if path.suffix == ".parquet":
            self.add_parquet(path)
        elif path.suffix == ".tar":
            self.add_tar(path)
        elif path.suffix == ".jsonl":
            self.add_jsonl(path)
        else:
            self.add_id_list(path)


def expand(globs, root: Path = ROOT) -> tuple[list[Path], list[str]]:
    """Existing files matching the globs (relative to `root`) and the globs that matched nothing."""
    found, empty = [], []
    for g in globs:
        hits = sorted(h for h in glob.glob(str(root / g), recursive=True) if SELF_MARK not in h)
        (found.extend(Path(h) for h in hits) if hits else empty.append(g))
    return found, empty


def build_index(globs=TRAIN_POOL_GLOBS + EVAL_POOL_GLOBS, root: Path = ROOT) -> PoolIndex:
    idx = PoolIndex()
    paths, empty = expand(globs, root)
    idx.missing = list(empty)
    for p in dict.fromkeys(paths):
        try:
            idx.add_path(p)
        except ImportError as exc:   # e.g. no parquet engine in this environment: reported, never silent
            idx.missing.append(f"{p} (unreadable: {exc})")
    return idx


def check_pools(items: list[dict], index: PoolIndex, files_by_id: dict[str, dict] | None = None) -> dict:
    """items: rows with id, template, seed, prompt, optional params. files_by_id: {id: {filename: text}} (optional
    but needed for the file-hash keys). Returns {"hits": {key: [(id, pool)]}, "n_items", "missing_pools", ...}."""
    hits: dict[str, list] = defaultdict(list)
    for it in items:
        iid, tpl = str(it["id"]), str(it["template"])
        if iid in index.ids:
            hits["id"].append((iid, index.ids[iid]))
        seed = seed_of(it)
        if (tpl, seed) in index.template_seed:
            hits["template_seed"].append((iid, index.template_seed[(tpl, seed)]))
        if isinstance(it.get("params"), dict) and (tpl, params_hash(it["params"])) in index.template_params:
            hits["template_params"].append((iid, index.template_params[(tpl, params_hash(it["params"]))]))
        q = question_of(it)
        if q and sha(norm_text(q)) in index.prompts:
            hits["question_text"].append((iid, index.prompts[sha(norm_text(q))]))
        files = (files_by_id or {}).get(iid)
        if files:
            if files_hash(files) in index.item_files:
                hits["files_item"].append((iid, index.item_files[files_hash(files)]))
            for text in files.values():
                h = sha(text.encode("utf-8"))
                if h in index.file_bytes:
                    hits["file_bytes"].append((iid, index.file_bytes[h]))
                    break
    return {"n_items": len(items), "hits": {k: v for k, v in hits.items()},
            "n_hits": sum(len(v) for v in hits.values()), "pools_read": dict(index.sources),
            "pools_missing": list(index.missing), "files_checked": files_by_id is not None}


def internal_duplicates(items: list[dict]) -> dict:
    """Duplicates inside the set itself (same id, (template, seed) or question text)."""
    out: dict[str, list] = {}
    for key, fn in (("id", lambda r: r["id"]), ("template_seed", lambda r: (r["template"], seed_of(r))),
                    ("question_text", lambda r: sha(norm_text(question_of(r) or "")))):
        seen, dup = set(), []
        for r in items:
            k = fn(r)
            (dup.append(r["id"]) if k in seen else seen.add(k))
        if dup:
            out[key] = dup
    return out


def load_items_with_files(items_path: Path, files_root: Path) -> tuple[list[dict], dict]:
    items = [json.loads(l) for l in items_path.read_text().splitlines() if l.strip()]
    files_by_id = {}
    for it in items:
        files_by_id[it["id"]] = {name: (files_root / "files" / rel).read_text() for name, rel in it["files"].items()}
    return items, files_by_id


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--files-root", required=True, help="dir holding files/<split>/<id>/*.csv")
    ap.add_argument("--require-pools", type=int, default=0, help="fail if fewer pool files were read")
    ap.add_argument("--out", default=None, help="write the report json here")
    a = ap.parse_args(argv)
    items, files_by_id = load_items_with_files(Path(a.items), Path(a.files_root))
    res = check_pools(items, build_index(), files_by_id)
    res["internal_duplicates"] = internal_duplicates(items)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "pools_read"}, default=str)[:2000])
    bad = res["n_hits"] or res["internal_duplicates"] or len(res["pools_read"]) < a.require_pools
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
