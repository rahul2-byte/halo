"""Turn the frozen RL pool into a prepared eval item tar (<split>.jsonl + files/<split>/<id>/<csv>).

eval.sh --items_tar reads this layout. The split label is `train`: the pool is training-side questions, so the
held-out guard still applies and refuses any held-out template. Questions only; no trace, answer or score is written.

Usage (stdlib only, no uv sync needed):
    python3 sensorbench/scripts/build_rl_items_tar.py --out <dir>
Writes <dir>/rl_items_train.tar and <dir>/rl_items_train.manifest.json (counts, excluded ids).
"""
import argparse
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "frozen_questions" / "v1"
SPLIT = "train"
GENERATOR = ROOT / "sensorbench" / "generator" / "v2.py"


def held_out_templates() -> set[str]:
    """The 7 held-out templates, read from the generator source (v1 3 + v2 4), so no import of the generator is needed."""
    src = GENERATOR.read_text()
    new = re.search(r"NEW_HELDOUT_TEMPLATES: tuple = \((.*?)\)\n", src, re.S)
    if not new:
        raise SystemExit("NEW_HELDOUT_TEMPLATES not found in generator/v2.py")
    v2_only = set(re.findall(r'"([^"]+)"', new.group(1)))
    v1 = {"joins.region_median", "anomaly.episode_count", "timezones.mixed_offset_nearest_join"}
    held = v1 | v2_only
    if len(held) != 7:
        raise SystemExit(f"expected 7 held-out templates, found {len(held)}: {sorted(held)}")
    return held


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-ids", type=Path, default=None, help="eval id list (one per line) to drop")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    held = held_out_templates()
    excl = {x.strip() for x in a.exclude_ids.read_text().splitlines() if x.strip()} if a.exclude_ids else set()
    rows = [json.loads(line) for line in (POOL / "rl_pool.jsonl").read_text().splitlines() if line.strip()]
    kept, dropped_held, dropped_eval = [], [], []
    for r in rows:
        if str(r["template"]) in held:
            dropped_held.append(r["id"])
        elif r["id"] in excl:
            dropped_eval.append(r["id"])
        else:
            kept.append(r)
    if not kept:
        raise SystemExit("no rows left after the held-out and eval exclusions")

    ids = {r["id"] for r in kept}
    jsonl_lines = []
    for r in kept:
        files = {name: f"{SPLIT}/{r['id']}/{Path(src).name}" for name, src in r["files"].items()}
        item = {k: r[k] for k in ("id", "prompt", "answer", "family", "tier", "template", "context", "schema_id", "seed")}
        item["files"] = files
        jsonl_lines.append(json.dumps(item, sort_keys=True))

    tar_path = out / f"rl_items_{SPLIT}.tar"
    n_files = 0
    with tarfile.open(tar_path, "w") as tar:
        data = ("\n".join(jsonl_lines) + "\n").encode()
        info = tarfile.TarInfo(name=f"{SPLIT}.jsonl")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        with tarfile.open(POOL / "files_rl.tar") as src:
            for m in src.getmembers():
                if not m.isfile():
                    continue
                parts = Path(m.name).parts
                if len(parts) < 3 or parts[0] != "items" or parts[1] not in ids:
                    continue
                info = tarfile.TarInfo(name=f"files/{SPLIT}/" + "/".join(parts[1:]))
                info.size = m.size
                tar.addfile(info, src.extractfile(m))
                n_files += 1

    manifest = {
        "split_label": SPLIT, "items": len(kept), "files": n_files,
        "dropped_held_out_template": len(dropped_held), "dropped_eval_ids": len(dropped_eval),
        "templates": len({str(r["template"]) for r in kept}),
        "tier": dict(Counter(r["tier"] for r in kept)),
    }
    (out / f"rl_items_{SPLIT}.manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
