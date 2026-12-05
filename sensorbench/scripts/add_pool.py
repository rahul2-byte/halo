"""Check a reviewed question pool against the frozen v1 set and write it as a pool folder (P3 and later).

Runs the same leakage and duplicate checks as freeze_questions.py (eval tars, audit sets, regenerated eval splits,
held-out templates, OPSD, eval seed range, id/template-seed/files-hash/prompt+files-hash, exact and near duplicates).
It writes data/frozen_questions/v1/pools/<name>/ and never edits sft_pool.jsonl, rl_pool.jsonl or manifest.json:
merging a pool into the SFT set is a separate, reviewed step.

Input rows (jsonl): id, template, family, tier, seed, prompt, answer, files {name: csv text}, optional schema_id.

  uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 \\
      python sensorbench/scripts/add_pool.py --pool data/new_types/items.jsonl --name P3_new_kinds
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.scripts import freeze_questions as F  # noqa: E402


def _item(row: dict) -> dict:
    files = row["files"]
    return {"id": row["id"], "pool": row.get("pool", "P3"), "source": row.get("source", "new_pool"),
            "split": "train", "template": row["template"], "family": row["family"], "tier": row["tier"],
            "schema_id": row.get("schema_id"), "seed": int(row["seed"]), "real": False,
            "prompt": row["prompt"], "answer": row["answer"], "context": row.get("context"),
            "provenance": row.get("provenance"), "files_text": files, "replaced": None,
            "prompt_sha": F.sha_text(row["prompt"]), "files_sha": F.files_sha(files)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="reviewed pool jsonl")
    ap.add_argument("--name", required=True, help="pool folder name, e.g. P3_new_kinds")
    ap.add_argument("--out", default=str(F.OUT))
    a = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(a.pool).read_text().splitlines() if line.strip()]
    stats: collections.Counter = collections.Counter()
    log: list = []
    items = [_item(r) for r in rows]
    stats["input_rows"] = len(items)

    banned = F.held_out_templates()
    keys = F.eval_keys(log)
    kept = F.leakage_filter(items, keys, banned, stats, log)
    kept = F.dedupe(kept, stats, log)
    stats["kept"] = len(kept)

    folder = Path(a.out) / "pools" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "items.jsonl", "w") as f:
        for it in sorted(kept, key=lambda i: i["id"]):
            files = {n: f"items/{it['id']}/{n}" for n in it["files_text"]}
            f.write(json.dumps({k: it[k] for k in ("id", "pool", "source", "template", "family", "tier", "schema_id",
                                                   "seed", "prompt", "answer", "prompt_sha", "files_sha")} | {
                "files": files}, sort_keys=True) + "\n")
    with tarfile.open(folder / "files.tar", "w") as tf:
        for it in sorted(kept, key=lambda i: i["id"]):
            for name in sorted(it["files_text"]):
                data = it["files_text"][name].encode("utf-8")
                info = tarfile.TarInfo(name=f"items/{it['id']}/{name}")
                info.size = len(data)
                info.mtime = 0
                tf.addfile(info, io.BytesIO(data))
    summary = {"name": a.name, "stats": dict(stats),
               "per_template": dict(sorted(collections.Counter(i["template"] for i in kept).items())),
               "frozen_sets_changed": False}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    (folder / "changes.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in log))
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
