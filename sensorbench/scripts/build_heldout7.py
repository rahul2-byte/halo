"""Build the `heldout7` eval set: 10 items for each of the 7 held-out question types, fresh non-train seeds.

The 7 types are `sensorbench.eval.run_eval.forbidden_train_templates()` minus the opsd.* real-only templates
(= `sensorbench.generator.v2.HELDOUT_V2`: 3 v1 held-out + 4 v2-only held-out). They are packed under the split
label `heldout_real` so eval.sh accepts them via `--split heldout_real --items_tar items/items_heldout7.tar`
(ITEMS_TAR works for any allowed split label; the tar must hold <split>.jsonl).

Seeds: SPLIT_SEED_BASE["fresh"] + 500_000 + i (2_500_000..). Train seeds are < ~20_000 (v1 train 0..5999, v2 train
10_000+), so these can never collide with a train item; prior eval/fresh/unseen builds use 1e6+/2e6+0..~700/3e6+.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python \
        sensorbench/scripts/build_heldout7.py --per 10 --out data/items/items_heldout7.tar

Local only: no network, no paid calls. Upload the tar to the private dataset repo under items/.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPLIT = "heldout_real"          # tar-internal label; eval.sh --split heldout_real --items_tar ...
SEED_BASE = 2_500_000           # SPLIT_SEED_BASE["fresh"] + 500_000: fresh, never a train seed


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=10, help="items per held-out template")
    ap.add_argument("--out", required=True, help="tar path to write")
    a = ap.parse_args(argv)

    from sensorbench.eval.run_eval import forbidden_train_templates
    from sensorbench.generator import oracle_alt
    from sensorbench.generator.schemas import SPLIT_SEED_BASE
    from sensorbench.generator.templates.llm import NEW_ALT
    from sensorbench.generator.v2 import HELDOUT_V2, _close, generate_v2, task_id
    from sensorbench.scripts.package_items import pack

    held7 = sorted(t for t in forbidden_train_templates() if not t.startswith("opsd."))
    assert held7 == sorted(HELDOUT_V2), f"heldout7 mismatch: {held7} vs {sorted(HELDOUT_V2)}"
    assert SEED_BASE == SPLIT_SEED_BASE["fresh"] + 500_000

    per_template: dict[str, list[int]] = {}
    skipped = 0
    with tempfile.TemporaryDirectory(prefix="sb_heldout7_") as td:
        src = Path(td)
        rows: list[dict] = []
        seed = SEED_BASE
        for t in held7:
            got = 0
            while got < a.per:
                try:
                    task = generate_v2(t, seed, SPLIT)
                except RuntimeError:
                    skipped += 1
                    seed += 1
                    continue
                alt = NEW_ALT.get(t) or oracle_alt.ALT.get(t)
                if alt is not None and not _close(alt(task.files, task.params), task.value):
                    raise SystemExit(f"second oracle disagrees: {t} seed={seed}")
                tid = task_id(task)
                d = src / "files" / SPLIT / tid
                d.mkdir(parents=True, exist_ok=True)
                for name, text in task.files.items():
                    (d / name).write_text(text, newline="\n")
                rows.append(task.row(SPLIT, tid))
                per_template.setdefault(t, []).append(seed)
                got += 1
                seed += 1
        jl = src / f"{SPLIT}.jsonl"
        with jl.open("w", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        out = Path(a.out)
        ids = pack(src, SPLIT, out)

    import hashlib
    res = {
        "split_label": SPLIT,
        "templates": {t: {"n": len(v), "seeds": [v[0], v[-1]]} for t, v in per_template.items()},
        "rows": len(ids),
        "degenerate_skips": skipped,
        "seed_range": [SEED_BASE, seed - 1],
        "tar": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
