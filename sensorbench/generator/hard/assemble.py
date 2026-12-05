"""Turn kept session records into item rows, files tars, the sidecar of reference solutions, and the report.

An item has the existing eval schema (id, prompt, answer, files, context, family, template, tier, seed, schema_id)
plus: turns (2-3 of {question, gold}), kind, difficulty, source_dataset, and provenance. The top-level prompt and
answer mirror turns[0]. The bundle files are rebuilt from (seed, dataset, pool, difficulty) by bundles.build_bundle,
which is deterministic, so the raw records do not carry the CSV text.
"""
from __future__ import annotations

import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from . import bundles as B
from .kinds import KINDS

TIER = {1: "easy", 2: "medium", 3: "hard"}
SCHEMA_ID = "hard_v1"
DATASET_FILE_NOTE = "The files are CSV with a header row. "


def item_id(rec: dict) -> str:
    return rec["bundle_id"].replace("hb-", f"{rec['kind'].lower()}-", 1)


def preamble(bundle: B.Bundle) -> str:
    notes = " ".join(bundle.notes)
    names = ", ".join(f"`{n}`" for n in bundle.files)
    return f"{DATASET_FILE_NOTE}You are given {names}. {notes}".strip() + " "


def make_item(rec: dict, bundle: B.Bundle, side_dir: str) -> tuple[dict, dict]:
    """Returns (item row, sidecar row). Item turns[0].question carries the file preamble."""
    iid = item_id(rec)
    turns, pre = [], preamble(bundle)
    for i, t in enumerate(rec["session_turns"]):
        q = (pre + t["question"]) if i == 0 else t["question"]
        turns.append({"question": q, "gold": t["gold"], "margin": t.get("margin")})
    top = turns[0]
    files = {name: f"{side_dir}/{iid}/{name}" for name in bundle.files}
    item = {
        "id": iid, "kind": rec["kind"], "difficulty": rec["difficulty"], "tier": TIER[rec["difficulty"]],
        "family": "hard", "template": f"hard.{rec['kind']}", "schema_id": SCHEMA_ID, "seed": rec["seed"],
        "source_dataset": bundle.dataset, "files": files, "prompt": top["question"], "answer": top["gold"],
        "turns": turns, "context": {"task_id": iid},
        "provenance": {"bundle_id": bundle.bundle_id, "assets": bundle.assets, "window": list(bundle.window),
                       "pool": bundle.pool, "license": bundle.license, "injections": bundle.injections,
                       "notes": bundle.notes, "n_turns": len(turns), "gen_model": rec.get("gen_model"),
                       "check_model": rec.get("check_model"), "turn_agreement": rec.get("turn_agreement"),
                       "margins": [t["margin"] for t in turns]},
    }
    side = {"id": iid, "solutions_gen": [t["solution"] for t in rec["session_turns"]],
            "solutions_check": rec.get("solutions_check", [])}
    return item, side


def write_side(out: Path, name: str, rows: list[dict], files_by_item: dict, sides: list[dict], subdir: str) -> dict:
    """Write <name>.jsonl (items), <name>_solutions.jsonl (sidecar, not for the harness), and a files tar."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.jsonl", "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    with open(out / f"{name}_solutions.jsonl", "w", newline="\n") as f:
        for s in sides:
            f.write(json.dumps(s, sort_keys=True) + "\n")
    tar_path = out / f"{name}_files.tar"
    with tarfile.open(tar_path, "w") as tf:
        for iid, files in files_by_item.items():
            for fname, text in files.items():
                data = text.encode()
                info = tarfile.TarInfo(name=f"files/{subdir}/{iid}/{fname}")
                info.size = len(data)
                info.mtime = 0
                tf.addfile(info, io.BytesIO(data))
    return {"jsonl": str(out / f"{name}.jsonl"), "tar": str(tar_path), "rows": len(rows)}


def summarize(records: list[dict]) -> dict:
    """Counts per kind x difficulty, drop reasons (first token before the turn index), agreement per turn."""
    per_cell = defaultdict(Counter)
    reasons = Counter()
    agree_turns = Counter()
    for r in records:
        cell = f"{r['kind']} d{r['difficulty']}"
        per_cell[cell][r["status"]] += 1
        if r["status"] == "dropped":
            key = r["reason"] or "unknown"
            reasons[key.split("_t")[0] if key.startswith(("gold_t", "disagree_t")) else key] += 1
            if r["reason"] and r["reason"].startswith("disagree_t"):
                reasons["disagree (any turn)"] += 1
        for i, ok in enumerate(r.get("turn_agreement") or [], 1):
            agree_turns[(f"turn{i}", ok)] += 1
    return {"per_cell": {k: dict(v) for k, v in sorted(per_cell.items())}, "drops": dict(reasons),
            "turn_agreement": {f"{t}:{'agree' if ok else 'disagree'}": n for (t, ok), n in sorted(agree_turns.items())}}


def example_block(item: dict, side: dict) -> str:
    lines = [f"### {item['id']} ({item['kind']}, difficulty {item['difficulty']}, {item['source_dataset']})", ""]
    for i, t in enumerate(item["turns"], 1):
        lines.append(f"**Turn {i} question:** {t['question']}")
        lines.append(f"**Gold:** `{json.dumps(t['gold'], default=str)}`")
        lines.append("")
        lines.append("Solution (generator):")
        lines.append("```python\n" + side["solutions_gen"][i - 1].strip() + "\n```")
        if side["solutions_check"]:
            lines.append("Solution (checker):")
            lines.append("```python\n" + side["solutions_check"][i - 1].strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


def kind_names() -> dict:
    return {k: v.name for k, v in KINDS.items()}
