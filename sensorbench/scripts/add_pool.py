"""Check a reviewed question pool against the frozen v1 set; write it as a pool folder; optionally merge it into SFT.

Checks (the freeze's rules, plus the frozen set itself):
  - held-out templates; OPSD; eval seed range;
  - overlap with every eval-side source by id, (template, seed), files hash, prompt+files hash;
  - the source is train-only: v3_train (seed < 1e6, item in data/sensorbench_v3/train.jsonl) or train_real
    (item in train_real.jsonl); the source item is not an eval id;
  - exact duplicates within the pool and against the frozen SFT/RL pools (template+files, id);
  - near-duplicate prompts: token Jaccard >= NEAR_DUP against every eval-side prompt and every frozen prompt.

Input rows (jsonl): id, template, family, tier, prompt, answer, seed or source_seed, and either
  files {name: csv text}, or files {name: path} with data_root (the path is read from data_root/files/<path>).

--merge-sft appends the kept items to the frozen SFT pool (never RL), updates manifest.json (sft_ids, prompt_sha,
counts, file hashes) and report.md. Refuses ids already in the frozen set.

  uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,pytest python \\
      sensorbench/scripts/add_pool.py --pool data/new_types/items.jsonl --name P3_new_kinds --merge-sft
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.scripts import freeze_questions as F  # noqa: E402

NEAR_DUP = 0.95
V3_TRAIN_IDS = ROOT / "data/sensorbench_v3/train.jsonl"
REAL_TRAIN_IDS = ROOT / "data/real_items/train_real/train_real.jsonl"


def _files_text(row: dict) -> dict:
    if "data_root" in row:
        root = Path(row["data_root"]) / "files"
        return {name: (root / rel).read_text() for name, rel in row["files"].items()}
    return dict(row["files"])


def _item(row: dict) -> dict:
    files = _files_text(row)
    seed = row.get("seed", row.get("source_seed"))
    return {"id": row["id"], "pool": row.get("pool", "P3"), "source": row.get("source", "new_pool"),
            "split": "train", "template": row["template"], "family": row["family"], "tier": row["tier"],
            "schema_id": row.get("schema_id"), "seed": int(seed), "real": False, "prompt": row["prompt"],
            "answer": row["answer"], "context": row.get("context"), "provenance": row.get("provenance"),
            "source_item_id": row.get("source_item_id"), "files_text": files, "replaced": None,
            "prompt_sha": F.sha_text(row["prompt"]), "files_sha": F.files_sha(files)}


def _source_problem(it: dict, eval_ids: set[str], v3_ids: set[str], real_ids: set[str]) -> str | None:
    src = it["source"]
    if src == "v3_train":
        if it["seed"] >= F.EVAL_SEED_FLOOR:
            return "source seed in eval range"
        if it["source_item_id"] not in v3_ids:
            return "source item not in v3 train"
    elif src == "train_real":
        if it["source_item_id"] not in real_ids:
            return "source item not in train_real"
    else:
        return f"source not train-only: {src}"
    if it["source_item_id"] in eval_ids:
        return "source item is an eval id"
    return None


def _frozen_rows(frozen: Path) -> list[dict]:
    rows = []
    for name in ("sft_pool.jsonl", "rl_pool.jsonl"):
        p = frozen / name
        if p.exists():
            rows += F.read_jsonl(p)
    return rows


def _count(rows: list[dict]) -> dict:
    return {"total": len(rows),
            "by_template": dict(sorted(collections.Counter(r["template"] for r in rows).items())),
            "by_family": dict(sorted(collections.Counter(r["family"] for r in rows).items())),
            "by_tier": dict(sorted(collections.Counter(r["tier"] for r in rows).items())),
            "real": sum(1 for r in rows if r.get("real")),
            "real_share": round(sum(1 for r in rows if r.get("real")) / max(1, len(rows)), 4)}


def check(items: list[dict], frozen: Path, stats: collections.Counter, log: list) -> list[dict]:
    keys = F.eval_keys(log)
    eval_ids = keys["ids"]
    v3_ids = {r["id"] for r in F.read_jsonl(V3_TRAIN_IDS)}
    real_ids = {r["id"] for r in F.read_jsonl(REAL_TRAIN_IDS)}
    banned = F.held_out_templates()

    ok = []
    for it in items:
        why = _source_problem(it, eval_ids, v3_ids, real_ids)
        if why:
            stats[f"source_{why.replace(' ', '_')}"] += 1
            log.append({"id": it["id"], "event": "dropped_source", "check": why})
        else:
            ok.append(it)
    kept = F.leakage_filter(ok, keys, banned, stats, log)
    kept = F.dedupe(kept, stats, log)

    frozen_rows = _frozen_rows(frozen) if frozen.exists() else []
    f_files = {r["files_sha"] for r in frozen_rows}
    f_tf = {(r["template"], r["files_sha"]) for r in frozen_rows}
    f_ids = {r["id"] for r in frozen_rows}
    refs = [(i, t) for i, t in keys["prompts"]] + [(r["id"], F.prompt_tokens(r["prompt"])) for r in frozen_rows]
    out = []
    for it in kept:
        if it["id"] in f_ids:
            stats["frozen_id_present"] += 1
            log.append({"id": it["id"], "event": "dropped_already_frozen", "check": "id"})
            continue
        if it["files_sha"] in f_files and (it["template"], it["files_sha"]) in f_tf:
            stats["dedupe_against_frozen_files"] += 1
            log.append({"id": it["id"], "event": "dropped_dedupe", "check": "frozen_template_files"})
            continue
        toks = F.prompt_tokens(it["prompt"])
        best = max(((len(toks & t) / len(toks | t), r) for r, t in refs if toks | t), default=(0.0, None))
        if best[0] >= NEAR_DUP:
            stats["near_duplicate"] += 1
            log.append({"id": it["id"], "event": "dropped_near_duplicate", "check": f"jaccard {best[0]:.3f} vs {best[1]}"})
            continue
        out.append(it)
    return out


def _write_pool_folder(folder: Path, kept: list[dict], stats: collections.Counter, log: list, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "items.jsonl", "w") as f:
        for it in sorted(kept, key=lambda i: i["id"]):
            f.write(json.dumps(F.public_row(it), sort_keys=True) + "\n")
    with tarfile.open(folder / "files.tar", "w") as tf:
        F.add_items_to_tar(tf, sorted(kept, key=lambda i: i["id"]))
    summary = {"name": name, "stats": dict(stats), "counts": _count([{**it, "real": False} for it in kept]),
               "frozen_sets_changed": False}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    (folder / "changes.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in log))


def merge_sft(frozen: Path, kept: list[dict], name: str, stats: collections.Counter) -> dict:
    man_p = frozen / "manifest.json"
    man = json.loads(man_p.read_text())
    if any(it["id"] in set(man["sft_ids"]) | set(man["rl_ids"]) for it in kept):
        raise SystemExit("merge refused: some ids are already in the frozen set")
    if not kept:
        raise SystemExit("merge refused: no items passed the checks")
    sft_p = frozen / "sft_pool.jsonl"
    with open(sft_p, "a") as f:
        for it in sorted(kept, key=lambda i: i["id"]):
            f.write(json.dumps(F.public_row(it), sort_keys=True) + "\n")
    with tarfile.open(frozen / "files_sft.tar", "a") as tf:
        F.add_items_to_tar(tf, sorted(kept, key=lambda i: i["id"]))

    sft_rows = F.read_jsonl(sft_p)
    man["sft_ids"] = sorted(r["id"] for r in sft_rows)
    man["prompt_sha"].update({it["id"]: it["prompt_sha"] for it in kept})
    man["counts"]["sft"] = _count(sft_rows)
    new_per_kind = dict(sorted(collections.Counter(it["template"] for it in kept).items()))
    man[f"merged_{name}"] = {"items": len(kept), "per_kind": new_per_kind, "stats": dict(stats)}

    rep_p = frozen / "report.md"
    text = rep_p.read_text()
    text = re.sub(r"- SFT pool: .*", f"- SFT pool: {len(sft_rows)} items (real {man['counts']['sft']['real']}, "
                  f"share {man['counts']['sft']['real_share']})", text, count=1)
    text = re.sub(r"- P3 new kinds: .*", f"- {name}: merged into SFT, {len(kept)} items, {len(new_per_kind)} kinds "
                  f"(section below)", text, count=1)
    text += (f"\n## {name} merged into SFT (new kinds)\n\n| kind (template) | items |\n|---|---|\n"
             + "".join(f"| {t} | {n} |\n" for t, n in new_per_kind.items()))
    rep_p.write_text(text)

    man_files = ["sft_pool.jsonl", "rl_pool.jsonl", "general_replay_ids.txt", "files_sft.tar", "files_rl.tar",
                 "report.md"]
    man["files"] = {n: {"sha256": hashlib.sha256((frozen / n).read_bytes()).hexdigest(),
                        "bytes": (frozen / n).stat().st_size} for n in man_files}
    man_p.write_text(json.dumps(man, indent=1, sort_keys=True))
    return man


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="reviewed pool jsonl")
    ap.add_argument("--name", required=True, help="pool folder name, e.g. P3_new_kinds")
    ap.add_argument("--frozen", default=str(F.OUT), help="frozen set dir")
    ap.add_argument("--merge-sft", action="store_true", help="append the kept items to the frozen SFT pool")
    a = ap.parse_args(argv)

    frozen = Path(a.frozen)
    rows = F.read_jsonl(Path(a.pool))
    stats: collections.Counter = collections.Counter()
    log: list = []
    stats["input_rows"] = len(rows)
    items = [_item(r) for r in rows]
    kept = check(items, frozen, stats, log)
    stats["kept"] = len(kept)
    _write_pool_folder(frozen / "pools" / a.name, kept, stats, log, a.name)
    print(f"checked {len(rows)} rows: kept {len(kept)}; stats {dict(stats)}", flush=True)
    if a.merge_sft:
        man = merge_sft(frozen, kept, a.name, stats)
        print(f"merged {len(kept)} items into SFT; SFT total {man['counts']['sft']['total']}", flush=True)


if __name__ == "__main__":
    main()
