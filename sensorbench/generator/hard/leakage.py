"""Leakage checks for SensorBench-Hard: no overlap with existing eval or frozen sets, and an entity-level split.

Compared against: eval40 batch tars, items_eval_real, items_heldout7, data/real/built (eval_real, heldout_real),
data/frozen_questions/v1 (rl_pool.jsonl, files_rl.tar, files_sft.tar). Three keys: item id, sha256 of every file's
bytes, sha256 of the normalised prompt text.
"""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path

import pandas as pd

from ..real import sources as S

HELD_OUT_KINDS = ("HK-03", "HK-07", "HK-09", "HK-14")

ROOT = Path(__file__).resolve().parents[3] / "data"
EXISTING_TARS = [ROOT / "items" / f"eval40_batch{i}.tar" for i in range(1, 9)] + [
    ROOT / "items" / "items_heldout7.tar", ROOT / "items" / "items_eval_real.tar",
    ROOT / "frozen_questions" / "v1" / "files_rl.tar", ROOT / "frozen_questions" / "v1" / "files_sft.tar",
]
EXISTING_JSONL = [ROOT / "real" / "built" / "eval_real.jsonl", ROOT / "real" / "built" / "heldout_real.jsonl",
                  ROOT / "frozen_questions" / "v1" / "rl_pool.jsonl"]
EXISTING_DIRS = [ROOT / "real" / "built" / "files"]


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def scan_existing(tars=EXISTING_TARS, jsonls=EXISTING_JSONL, dirs=EXISTING_DIRS) -> dict:
    """Ids, file hashes and prompt hashes of every existing set. Missing sources are listed, not ignored."""
    out = {"ids": set(), "files": set(), "prompts": set(), "sources": [], "missing": []}

    def add_row(r: dict, src: str):
        if "id" in r:
            out["ids"].add(str(r["id"]))
        if isinstance(r.get("prompt"), str):
            out["prompts"].add(sha(norm_prompt(r["prompt"])))
        out["sources"].append(src)

    for t in tars:
        if not t.exists():
            out["missing"].append(str(t))
            continue
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                data = tf.extractfile(m).read()
                if m.name.endswith(".jsonl"):
                    for line in data.decode().splitlines():
                        if line.strip():
                            add_row(json.loads(line), f"{t.name}:{m.name}")
                elif "/files/" in m.name or m.name.startswith("files/") or "/items/" in m.name or m.name.startswith("items/"):
                    out["files"].add(sha(data))
        out["sources"].append(t.name)
    for j in jsonls:
        if not j.exists():
            out["missing"].append(str(j))
            continue
        for line in j.read_text().splitlines():
            if line.strip():
                add_row(json.loads(line), j.name)
    for d in dirs:
        if not d.exists():
            out["missing"].append(str(d))
            continue
        for p in d.rglob("*"):
            if p.is_file():
                out["files"].add(sha(p.read_bytes()))
    return out


def item_keys(item: dict, texts: dict) -> dict:
    """The three keys of one new item: id, file hashes, prompt hashes (every turn's question)."""
    return {"id": item["id"], "files": {sha(t) for t in texts.values()},
            "prompts": {sha(norm_prompt(turn["question"])) for turn in item["turns"]}}


def check_against_existing(items: list[dict], files_by_item: dict, existing: dict) -> dict:
    """Count hits per key type. Zero everywhere is required."""
    hits = {"id": [], "files": [], "prompt": []}
    for it in items:
        k = item_keys(it, files_by_item[it["id"]])
        if k["id"] in existing["ids"]:
            hits["id"].append(it["id"])
        if k["files"] & existing["files"]:
            hits["files"].append(it["id"])
        if k["prompts"] & existing["prompts"]:
            hits["prompt"].append(it["id"])
    return {"checked": len(items), "hits": {k: len(v) for k, v in hits.items()}, "hit_ids": hits}


def check_entities(eval_items: list[dict], pool_items: list[dict]) -> dict:
    """Entity split: eval and pool assets are disjoint; each window lies inside its split's time range
    (train: first 60% of the span, eval: last 30%, sources.time_range); held-out kinds never reach the pool."""
    def ents(items):
        return {f"{it['source_dataset']}:{a}" for it in items for a in it["provenance"]["assets"]}

    ev, pl = ents(eval_items), ents(pool_items)
    problems = []
    overlap = sorted(ev & pl)
    if overlap:
        problems.append(f"entity overlap {overlap[:5]}")
    for side, items, split in (("eval", eval_items, "eval_real"), ("pool", pool_items, "train_real")):
        for it in items:
            lo, hi = S.time_range(it["source_dataset"], split)
            start, end = (pd.Timestamp(x) for x in it["provenance"]["window"])
            if start < lo or end > hi:
                problems.append(f"{it['id']} window outside {split} range")
    for it in pool_items:
        if it["kind"] in HELD_OUT_KINDS:
            problems.append(f"{it['id']} held-out kind {it['kind']} in pool")
    return {"eval_entities": len(ev), "pool_entities": len(pl), "overlap": overlap, "problems": problems}
