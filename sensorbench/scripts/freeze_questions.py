"""Freeze the SensorBench question set (v1): pools P1-P4, reuse check, leakage and dedupe, RL/SFT split.

One-time build, read-only on every source. Writes data/frozen_questions/v1/ (gitignored data) and prints a summary.
Each question is regenerated with the CURRENT generator; a stored item whose prompt or answer no longer matches is
replaced by the current version and listed in report.md.

Run (no torch, no uv sync):
  uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 \
      python sensorbench/scripts/freeze_questions.py [--workers 4]

P3 (data/new_types/items.jsonl) is NOT read here. It is merged later with sensorbench/scripts/add_pool.py.
"""
from __future__ import annotations

import argparse
import collections
import ast
import hashlib
import io
import json
import re
import random
import shutil
import sys
import tarfile
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from sensorbench.generator import build as B1  # noqa: E402
from sensorbench.generator import oracle_alt  # noqa: E402
from sensorbench.generator import v2 as V2  # noqa: E402
from sensorbench.generator.real import build as RB  # noqa: E402

SFT_FINAL = ROOT / "data/final_mix/final/sft_final_t16_final1p.jsonl"
DROP_LISTS = [ROOT / "data/final_mix/final/drop_final1p.txt", ROOT / "data/wc_audit/drop_ids.txt"]
SELFTEACH = ROOT / "data/selfteach2/items.jsonl"
REAL_TRAIN = ROOT / "data/real_items/train_real/train_real.jsonl"
AUDIT_SETS = ROOT / "data/audit/sets.json"
EVAL_TARS = [ROOT / f"data/items/eval40_batch{i}.tar" for i in range(1, 9)] + [
    ROOT / "data/items/items_heldout7.tar", ROOT / "data/items/items_eval_real.tar"]
OUT = ROOT / "data/frozen_questions/v1"
WORK = OUT / "_work"  # regenerated eval splits for the leakage check (gitignored with data/)
RAW_EVAL = ROOT.parent / "runs/eval40/raw"
EVAL_SEED_FLOOR = 1_000_000
TOPUP_SEED_START = 900_000  # < 1e6 (train seeds) and disjoint from the seeds already used
TARGET_ALL = 120
TARGET_WEAK = 250
WEAK_BELOW = 0.70
RL_TOTAL = 1500
RL_REAL_SHARE = 0.30
RL_SEED = 0
HELDOUT_NOTE = "held-out templates are never trained on (sensorbench.eval.run_eval.forbidden_train_templates)"


# ---------------------------------------------------------------- helpers
def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def files_sha(files: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode("utf-8") + b"\0" + files[name].encode("utf-8") + b"\0")
    return h.hexdigest()


def prompt_tokens(text: str) -> frozenset:
    """Token set of a prompt, for the near-duplicate check (Jaccard)."""
    return frozenset(re.findall(r"[a-z0-9_.]+", text.lower()))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def user_text(row: dict) -> str:
    for m in row["prompt"]:
        if m.get("role") == "user":
            return m["content"]
    return ""


def id_seed(item_id: str) -> int:
    return int(item_id.rsplit("-", 1)[1])


def held_out_templates() -> set[str]:
    from sensorbench.eval.run_eval import forbidden_train_templates
    return set(forbidden_train_templates())


def drop_ids() -> set[str]:
    out = set()
    for p in DROP_LISTS:
        for line in p.read_text().splitlines():
            if line.strip():
                out.add(line.split("\t")[0].strip())
    return out


# ---------------------------------------------------------------- generator access
def synth_task(template: str, seed: int, schema_id: str):
    return V2.generate_v2(template, seed, "train", schema_id=schema_id, paraphrased=True)


def second_oracle_ok(task) -> bool:
    """Where a stdlib second oracle exists, the pandas answer must agree with it (same rule as build_eval_v2)."""
    alt = V2.NEW_ALT.get(task.template) or oracle_alt.ALT.get(task.template)
    if alt is None:
        return True
    return V2._close(alt(task.files, task.params), task.value)


def _match_teacher(row: dict):
    """Find the (schema, generator) that reproduces a stored teacher prompt. Runs in a worker process."""
    t, seed, text = row["template"], id_seed(row["id"]), user_text(row)
    for sid in V2.V2_TRAIN_SCHEMA_IDS:
        try:
            task = synth_task(t, seed, sid)
        except Exception:
            continue
        if task.prompt == text:
            return row["id"], sid
    if t in B1.TRAIN_TEMPLATES:
        try:
            task = B1.generate(t, seed, "train")
            if task.prompt == text:
                return row["id"], "v1"
        except Exception:
            pass
    return row["id"], None


def _regen_teacher(args):
    item_id, t, seed, sid = args
    if sid == "v1":
        task = B1.generate(t, seed, "train")
        row = synth_row_from_task(task, tid=B1.task_id(task))
    else:
        task = synth_task(t, seed, sid)
        row = synth_row_from_task(task)
    return item_id, row, second_oracle_ok(task)


def item_from_row(row: dict, pool: str, source: str, split: str, replaced: str | None = None) -> dict:
    files = row.pop("_files_text")
    return {"id": row["id"], "pool": pool, "source": source, "split": split, "template": row["template"],
            "family": row["family"], "tier": row["tier"], "schema_id": row.get("schema_id"),
            "seed": int(row["seed"]), "real": pool == "P2", "prompt": row["prompt"], "answer": row["answer"],
            "context": row.get("context"), "provenance": row.get("provenance"), "files_text": files,
            "replaced": replaced, "prompt_sha": sha_text(row["prompt"]), "files_sha": files_sha(files)}


def synth_row_from_task(task, split: str = "train", tid: str | None = None) -> dict:
    row = task.row(split, tid or V2.task_id(task))
    row["_files_text"] = dict(task.files)
    row["prompt"] = task.prompt
    return row


# ---------------------------------------------------------------- pools
def build_p1(workers: int, log: list, stats: collections.Counter) -> list[dict]:
    drops = drop_ids()
    rows = read_jsonl(SFT_FINAL)
    teacher = [r for r in rows if r["family"] != "replay" and not r["family"].startswith("real_")
               and (str(r["generated_with"]).startswith("deepseek-ai/") or r["generated_with"] == "C")]
    stats["p1_teacher_rows_in_final"] = len(teacher)
    teacher = [r for r in teacher if r["id"] not in drops]
    stats["p1_teacher_dropped_by_audit"] = stats["p1_teacher_rows_in_final"] - len(teacher)
    print(f"[P1] teacher/C rows {len(teacher)} after audit drops", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        matches = list(ex.map(_match_teacher, teacher, chunksize=16))
    matched = {i: sid for i, sid in matches if sid is not None}
    stats["p1_teacher_reproduced"] = len(matched)
    stats["p1_teacher_not_reproduced"] = len(teacher) - len(matched)
    print(f"[P1] teacher prompts reproduced by generator: {len(matched)} / {len(teacher)}", flush=True)

    items: list[dict] = []
    jobs = [(r["id"], r["template"], id_seed(r["id"]), matched[r["id"]]) for r in teacher if r["id"] in matched]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for item_id, row, oracle_ok in ex.map(_regen_teacher, jobs, chunksize=16):
            if not oracle_ok:
                stats["p1_teacher_dropped_second_oracle"] += 1
                log.append({"id": item_id, "pool": "P1", "event": "dropped_second_oracle_disagrees"})
                continue
            items.append(item_from_row(row, "P1", "teacher_C_sft", "train"))
    # teacher rows: the stored prompt is reproduced, so nothing is replaced here

    # selfteach2 synthetic items: keep if prompt+answer still match, else replace with the current version
    selfs = [x for x in read_jsonl(SELFTEACH) if not x["family"].startswith("real_")]
    stats["p1_selftech2_synth_rows"] = len(selfs)
    replaced_self = 0
    for x in selfs:
        if x["id"] in drops:
            stats["p1_dropped_by_audit_selfteach"] += 1
            continue
        try:
            task = synth_task(x["template"], x["seed"], x["schema_id"])
        except Exception as e:  # pragma: no cover - reported
            log.append({"id": x["id"], "pool": "P1", "event": "regen_failed", "detail": repr(e)[:200]})
            stats["p1_selftech2_regen_failed"] += 1
            continue
        if not second_oracle_ok(task):
            log.append({"id": x["id"], "pool": "P1", "event": "dropped_second_oracle_disagrees"})
            stats["p1_dropped_second_oracle"] += 1
            continue
        row = synth_row_from_task(task)
        same_prompt = task.prompt == x["prompt"]
        same_answer = row["answer"] == x["answer"]  # rounded answer as stored (row() rounds floats)
        if same_prompt and same_answer:
            items.append(item_from_row(row, "P1", "selfteach2", "train"))
        else:
            reason = " and ".join(r for r, c in [("wording changed", not same_prompt),
                                                 ("answer changed", not same_answer)] if c)
            replaced_self += 1
            log.append({"id": x["id"], "pool": "P1", "template": x["template"], "event": "replaced",
                        "reason": reason.strip()})
            items.append(item_from_row(row, "P1", "selfteach2", "train", replaced=reason.strip()))
    stats["p1_selfteach2_replaced"] = replaced_self
    print(f"[P1] selfteach2 synthetic kept/replaced: {len(selfs)} / {replaced_self} replaced", flush=True)
    return items


def build_p2(log: list, stats: collections.Counter) -> list[dict]:
    drops = drop_ids()
    items: list[dict] = []
    seen_ids: set[str] = set()
    sources = [("real_train", REAL_TRAIN, "train_real"), ("real_selfteach2", SELFTEACH, "train_real")]
    for source, path, split in sources:
        rows = read_jsonl(path)
        if source == "real_selfteach2":
            rows = [x for x in rows if x["family"].startswith("real_")]
        stats[f"p2_{source}_rows"] = len(rows)
        for x in rows:
            if x["id"] in seen_ids:
                stats["p2_duplicate_id_dropped"] += 1
                log.append({"id": x["id"], "pool": "P2", "event": "dropped_duplicate_id", "source": source})
                continue
            if x["id"] in drops:
                stats["p2_dropped_by_audit"] += 1
                continue
            try:
                task = RB.generate(x["template"], x["seed"], split)
            except Exception as e:
                stats["p2_regen_failed"] += 1
                log.append({"id": x["id"], "pool": "P2", "event": "regen_failed", "detail": repr(e)[:200]})
                continue
            row = task.row(split, RB.task_id(task))
            files = dict(task.files)
            same_prompt = task.prompt == x["prompt"]
            same_answer = row["answer"]["value"] == x["answer"]["value"]
            row["prompt"], row["_files_text"] = task.prompt, files
            row["id"] = RB.task_id(task)
            if row["id"] != x["id"]:
                log.append({"id": x["id"], "pool": "P2", "event": "id_changed", "new_id": row["id"]})
            seen_ids.add(row["id"])
            if same_prompt and same_answer:
                items.append(item_from_row(row, "P2", source, split))
            else:
                reason = " and ".join(r for r, c in [("wording changed", not same_prompt),
                                                     ("answer changed", not same_answer)] if c)
                stats["p2_replaced"] += 1
                log.append({"id": x["id"], "pool": "P2", "template": x["template"], "event": "replaced",
                            "reason": reason})
                items.append(item_from_row(row, "P2", source, split, replaced=reason))
    print(f"[P2] real items: {len(items)} kept (replaced {stats['p2_replaced']})", flush=True)
    return items


def topup_p1(items: list[dict], weak: set[str], log: list, stats: collections.Counter) -> list[dict]:
    """ONE-TIME top-up from the generator, train split, train schemas only, seeds < 1e6."""
    trained = sorted(t for t in V2.ALL_V2 if t not in V2.HELDOUT_V2)
    have = collections.Counter(i["template"] for i in items if not i["real"])
    seen_files = {i["files_sha"] for i in items}
    seen_prompt = {i["prompt_sha"] for i in items}
    added: list[dict] = []
    for t in trained:
        target = TARGET_WEAK if t in weak else TARGET_ALL
        need = max(0, target - have[t])
        seed = TOPUP_SEED_START
        salt = zlib.crc32(t.encode())
        n_schema = len(V2.V2_TRAIN_SCHEMA_IDS)
        got = 0
        while got < need:
            if seed >= 1_000_000:
                raise SystemExit(f"top-up for {t} ran out of seeds below 1e6")
            sid = V2.V2_TRAIN_SCHEMA_IDS[(seed + salt) % n_schema]
            seed += 1
            try:
                task = synth_task(t, seed - 1, sid)
            except RuntimeError:
                stats["topup_degenerate_skips"] += 1
                continue
            if not second_oracle_ok(task):
                stats["topup_second_oracle_rejects"] += 1
                continue
            row = synth_row_from_task(task)
            item = item_from_row(row, "P1", "topup", "train")
            if item["files_sha"] in seen_files or item["prompt_sha"] in seen_prompt:
                stats["topup_duplicate_skips"] += 1
                continue
            seen_files.add(item["files_sha"])
            seen_prompt.add(item["prompt_sha"])
            added.append(item)
            got += 1
        have[t] += got
        stats[f"topup_added_{t}"] = got
    stats["topup_added_total"] = len(added)
    print(f"[P1] top-up added {len(added)} items", flush=True)
    return added


def weak_types(raw_dir: Path) -> dict[str, tuple[int, int]]:
    tot, ok = collections.Counter(), collections.Counter()
    for f in sorted(raw_dir.glob("e40_final075_*")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tot[r["template"]] += 1
            ok[r["template"]] += (r.get("objective") or 0) >= 1.0
    return {t: (ok[t], tot[t]) for t in tot if ok[t] / tot[t] < WEAK_BELOW}


# ---------------------------------------------------------------- leakage
def eval_keys(log: list) -> dict:
    """Gather every eval/held-out item we can see: tars, audit sets, and the regenerated eval/fresh/unseen splits."""
    keys = {"ids": set(), "tseed": set(), "files": set(), "pf": set(), "sources": collections.Counter(),
            "prompts": []}  # (item id, prompt tokens) for the near-duplicate check

    def add(src: str, item_id: str, template: str, seed, prompt: str, files: dict | None):
        keys["ids"].add(item_id)
        keys["prompts"].append((item_id, prompt_tokens(prompt)))
        keys["tseed"].add((template, int(seed) if seed is not None else None))
        if seed is not None and int(seed) < EVAL_SEED_FLOOR:
            log.append({"id": item_id, "event": "eval_source_seed_below_floor", "source": src})
        if files:
            fs = files_sha(files)
            keys["files"].add(fs)
            keys["pf"].add((sha_text(prompt), fs))
        keys["sources"][src] += 1

    for tar_path in EVAL_TARS:
        if not tar_path.exists():
            log.append({"event": "eval_tar_missing", "path": str(tar_path)})
            continue
        with tarfile.open(tar_path) as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            for name, m in list(members.items()):
                if not name.endswith(".jsonl"):
                    continue
                for line in tf.extractfile(m).read().decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    files = {}
                    for fname, rel in (r.get("files") or {}).items():
                        mem = next((members[c] for c in (rel, "files/" + rel) if c in members), None)
                        if mem is None:
                            files = None
                            break
                        files[fname] = tf.extractfile(mem).read().decode("utf-8")
                    add(tar_path.name, r["id"], r.get("template", ""), r.get("seed"), r.get("prompt", ""), files)

    sets = json.loads(AUDIT_SETS.read_text())["sets"]
    for name, spec in sets.items():
        jl = ROOT / spec["items"]
        if not jl.exists():
            log.append({"event": "audit_set_missing", "set": name})
            continue
        base = ROOT / spec["data_root"]
        for r in read_jsonl(jl):
            files = {}
            raw_files = r.get("files") or {}
            if isinstance(raw_files, str):
                raw_files = ast.literal_eval(raw_files)
            for fname, rel in raw_files.items():
                cand = [base / rel, base.parent / rel, ROOT / rel]
                hit = next((c for c in cand if c.exists()), None)
                if hit is None:
                    files = None
                    break
                files[fname] = hit.read_text()
            seed = r.get("seed")
            if isinstance(seed, str):
                seed = int(seed)
            add(f"audit:{name}", r["id"], r.get("template") or r.get("audit_template") or "", seed,
                str(r.get("prompt", "")), files)

    # regenerated splits (not stored as files in the repo): eval_v1, fresh, fresh_v1, unseen
    WORK.mkdir(parents=True, exist_ok=True)
    regen = [("eval_v1", lambda d: B1.build_split("eval_v1", 600, 0, d)),
             ("fresh", lambda d: V2.build_eval_v2("fresh", 200, 0, d)),
             ("fresh_v1", lambda d: B1.build_split("fresh_v1", 600, 0, d)),
             ("unseen", lambda d: V2.build_unseen(120, 0, d))]
    for split, fn in regen:
        d = WORK / f"regen_{split}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        fn(d)
        for r in read_jsonl(d / f"{split}.jsonl"):
            files = {}
            for fname in r["files"]:
                files[fname] = (d / "files" / split / r["id"] / fname).read_text()
            add(f"regen:{split}", r["id"], r["template"], r.get("seed"), r["prompt"], files)
    keys["sources"] = dict(keys["sources"])
    return keys


def opsd_ids(items: list[dict]) -> set[str]:
    return {i["id"] for i in items if str(i["id"]).startswith("op-") or i["template"].startswith("opsd.")
            or (i.get("provenance") or {}).get("dataset") == "opsd" or i.get("schema_id") == "real_opsd"}


def leakage_filter(items: list[dict], keys: dict, banned: set[str], stats: collections.Counter, log: list) -> list[dict]:
    kept = []
    opsd = opsd_ids(items)
    for it in items:
        why = None
        if it["id"] in keys["ids"]:
            why = "id"
        elif (it["template"], it["seed"]) in keys["tseed"]:
            why = "template_seed"
        elif it["files_sha"] in keys["files"]:
            why = "files_sha"
        elif (it["prompt_sha"], it["files_sha"]) in keys["pf"]:
            why = "prompt_files_sha"
        elif it["template"] in banned:
            why = "held_out_template"
        elif it["id"] in opsd:
            why = "opsd_source"
        elif it["seed"] >= EVAL_SEED_FLOOR and not it["real"]:
            why = "eval_seed_range"
        if why:
            stats[f"leak_{why}"] += 1
            log.append({"id": it["id"], "template": it["template"], "event": "dropped_leakage", "check": why})
        else:
            kept.append(it)
    return kept


def dedupe(items: list[dict], stats: collections.Counter, log: list) -> list[dict]:
    seen_id, seen_tf, out = set(), set(), []
    for it in items:
        key_tf = (it["template"], it["files_sha"])
        if it["id"] in seen_id:
            why = "duplicate_id"
        elif key_tf in seen_tf:
            why = "duplicate_template_files"
        else:
            why = None
        if why:
            stats[f"dedupe_{why}"] += 1
            log.append({"id": it["id"], "template": it["template"], "event": "dropped_dedupe", "check": why})
            continue
        seen_id.add(it["id"])
        seen_tf.add(key_tf)
        out.append(it)
    return out


# ---------------------------------------------------------------- split
def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of `total` over the strata in `counts`."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    alloc = {k: int(x) for k, x in raw.items()}
    rest = total - sum(alloc.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - alloc[k]), k))[:rest]:
        alloc[k] += 1
    return {k: min(v, counts[k]) for k, v in alloc.items()}


def rl_split(items: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(RL_SEED)
    real = [i for i in items if i["real"]]
    syn = [i for i in items if not i["real"]]
    n_real = round(RL_TOTAL * RL_REAL_SHARE)
    n_syn = RL_TOTAL - n_real
    picked: set[str] = set()
    for group, quota in ((real, n_real), (syn, n_syn)):
        by_t = collections.defaultdict(list)
        for it in sorted(group, key=lambda i: i["id"]):
            by_t[it["template"]].append(it)
        counts = {k: len(v) for k, v in by_t.items()}
        alloc = allocate(counts, quota)
        for k in sorted(by_t):
            for it in rng.sample(by_t[k], alloc.get(k, 0)):
                picked.add(it["id"])
    rl = [i for i in items if i["id"] in picked]
    sft = [i for i in items if i["id"] not in picked]
    return sft, rl


# ---------------------------------------------------------------- output
def add_items_to_tar(tf: tarfile.TarFile, items: list[dict]) -> None:
    """Add each item's files as items/<id>/<name> (the paths public_row() points to)."""
    for it in items:
        for name in sorted(it["files_text"]):
            data = it["files_text"][name].encode("utf-8")
            info = tarfile.TarInfo(name=f"items/{it['id']}/{name}")
            info.size = len(data)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))


def write_tar(path: Path, items: list[dict]) -> None:
    with tarfile.open(path, "w") as tf:
        add_items_to_tar(tf, items)


def public_row(it: dict) -> dict:
    files = {name: f"items/{it['id']}/{name}" for name in it["files_text"]}
    return {k: it[k] for k in ("id", "pool", "source", "split", "template", "family", "tier", "schema_id", "seed",
                                "real", "replaced", "prompt", "answer", "context", "prompt_sha", "files_sha")} | {
        "files": files}


def count(items: list[dict]) -> dict:
    return {"total": len(items),
            "by_template": dict(sorted(collections.Counter(i["template"] for i in items).items())),
            "by_family": dict(sorted(collections.Counter(i["family"] for i in items).items())),
            "by_tier": dict(sorted(collections.Counter(i["tier"] for i in items).items())),
            "real": sum(1 for i in items if i["real"]),
            "real_share": round(sum(1 for i in items if i["real"]) / max(1, len(items)), 4)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    t0 = time.time()
    stats: collections.Counter = collections.Counter()
    log: list = []
    banned = held_out_templates()

    weak_map = weak_types(RAW_EVAL)
    weak = {t for t in weak_map if t not in V2.HELDOUT_V2}
    stats["weak_trained_types"] = len(weak)
    print(f"[weak] {len(weak_map)} types below 70% on final075; trained among them: {len(weak)}", flush=True)

    print("[leak] collecting eval/held-out keys", flush=True)
    keys = eval_keys(log)
    stats["eval_keys_ids"] = len(keys["ids"])
    # leakage runs before the top-up, so the per-type floors hold on the final pool
    p1 = leakage_filter(dedupe(build_p1(a.workers, log, stats), stats, log), keys, banned, stats, log)
    p2 = leakage_filter(build_p2(log, stats), keys, banned, stats, log)
    p1 = dedupe(p1, stats, log)
    p1 += leakage_filter(topup_p1(p1, weak, log, stats), keys, banned, stats, log)
    p1_p2 = dedupe(p1 + p2, stats, log)

    sft, rl = rl_split(p1_p2)
    replay_rows = [r for r in read_jsonl(SFT_FINAL) if r["family"] == "replay"]
    print(f"[split] SFT {len(sft)}  RL {len(rl)}  replay ids {len(replay_rows)}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file() and f.name not in ("README.md",):
            f.unlink()
    (out / "pools" / "P3_new_kinds").mkdir(parents=True, exist_ok=True)

    with open(out / "sft_pool.jsonl", "w") as f:
        for it in sorted(sft, key=lambda i: i["id"]):
            f.write(json.dumps(public_row(it), sort_keys=True) + "\n")
    with open(out / "rl_pool.jsonl", "w") as f:
        for it in sorted(rl, key=lambda i: i["id"]):
            f.write(json.dumps(public_row(it), sort_keys=True) + "\n")
    with open(out / "general_replay_ids.txt", "w") as f:
        for r in sorted(replay_rows, key=lambda r: r["id"]):
            f.write(f"{r['id']}\t{sha_text(json.dumps(r['prompt'], sort_keys=True))}\n")
    write_tar(out / "files_sft.tar", sorted(sft, key=lambda i: i["id"]))
    write_tar(out / "files_rl.tar", sorted(rl, key=lambda i: i["id"]))

    manifest_counts = {"sft": count(sft), "rl": count(rl), "p1": count([i for i in p1_p2 if i["pool"] == "P1"]),
                       "p2": count([i for i in p1_p2 if i["pool"] == "P2"]),
                       "p4_replay_ids": len(replay_rows), "p3": "slot (not merged)"}
    replaced = [e for e in log if e.get("event") == "replaced"]
    report = build_report(stats, manifest_counts, replaced, log, keys, weak_map, sft, rl)
    (out / "report.md").write_text(report)

    man = {"name": "frozen_questions_v1", "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "stats": dict(stats), "counts": manifest_counts, "weak_types": {k: list(v) for k, v in weak_map.items()},
           "held_out_templates": sorted(banned), "leakage": {"eval_sources": keys["sources"],
           "eval_ids": len(keys["ids"]), "eval_template_seed": len(keys["tseed"]),
           "eval_files_sha": len(keys["files"])},
           "sft_ids": sorted(i["id"] for i in sft), "rl_ids": sorted(i["id"] for i in rl),
           "prompt_sha": {i["id"]: i["prompt_sha"] for i in sft + rl},
           "replaced": replaced, "files": {}}
    for name in ["sft_pool.jsonl", "rl_pool.jsonl", "general_replay_ids.txt", "files_sft.tar", "files_rl.tar",
                 "report.md"]:
        p = out / name
        man["files"][name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    (out / "FROZEN").write_text("frozen_questions_v1: question set frozen; no new questions after this marker.\n")
    (out / "pools" / "P3_new_kinds" / "README.md").write_text(P3_README)
    if log:
        (out / "changes.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in log))
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


def build_report(stats, counts, replaced, log, keys, weak_map, sft, rl) -> str:
    def cnt(k):
        return stats.get(k, 0)
    lines = ["# Frozen question set v1", "",
             "One-time freeze. No new questions after this point; later steps only generate or check answers and traces on these items.",
             "", "## Pools", "",
             f"- P1 synthetic train: {counts['p1']['total']} items (real share 0)",
             f"- P2 real train: {counts['p2']['total']} items",
             "- P3 new kinds: slot only (data/new_types/ not merged; see pools/P3_new_kinds/README.md)",
             f"- P4 general replay: {counts['p4_replay_ids']} ids (general_replay_ids.txt)", "",
             "## Split", "",
             f"- SFT pool: {counts['sft']['total']} items (real {counts['sft']['real']}, share {counts['sft']['real_share']})",
             f"- RL pool: {counts['rl']['total']} items (real {counts['rl']['real']}, share {counts['rl']['real_share']})", "",
             "## Reuse check (regenerated with current generator)", "",
             f"- teacher/C rows in final1p: {cnt('p1_teacher_rows_in_final')}; dropped by audit lists: {cnt('p1_teacher_dropped_by_audit')}",
             f"- teacher prompts reproduced by generator: {cnt('p1_teacher_reproduced')}; not reproduced (dropped): {cnt('p1_teacher_not_reproduced')}",
             f"- selfteach2 synthetic items replaced (wording/answer changed): {cnt('p1_selfteach2_replaced')}",
             f"- real items replaced (wording/answer changed): {cnt('p2_replaced')}; regeneration failures: {cnt('p2_regen_failed')}",
             f"- second-oracle rejects: {cnt('p1_dropped_second_oracle')} (selfteach2), {cnt('topup_second_oracle_rejects')} (top-up)", "",
             "## Leakage and duplicates", "",
             f"- eval-side ids/template-seed/file-hash keys from {len(keys['sources'])} sources: ids {len(keys['ids'])}, files {len(keys['files'])}",
             "- dropped (leakage): " + (", ".join(f"{k.removeprefix('leak_')}={v}" for k, v in sorted(stats.items()) if k.startswith("leak_")) or "none"),
             "- dropped (dedupe): " + (", ".join(f"{k.removeprefix('dedupe_')}={v}" for k, v in sorted(stats.items()) if k.startswith("dedupe_")) or "none"),
             "- held-out templates in any pool: " + str(sum(1 for i in sft + rl if i["template"] in held_out_templates())),
             "", "## Replaced questions", ""]
    lines += [f"- {e['id']} ({e.get('template', '')}): {e['reason']}" for e in replaced[:200]]
    if len(replaced) > 200:
        lines.append(f"- ... {len(replaced) - 200} more in changes.jsonl")
    lines += ["", "## Per-type counts (SFT / RL)", "", "| template | SFT | RL | weak (final075 acc) |", "|---|---|---|---|"]
    sft_c = collections.Counter(i["template"] for i in sft)
    rl_c = collections.Counter(i["template"] for i in rl)
    for t in sorted(set(sft_c) | set(rl_c)):
        w = weak_map.get(t)
        lines.append(f"| {t} | {sft_c[t]} | {rl_c[t]} | {'%d/%d' % w if w else ''} |")
    lines += ["", f"Detail: manifest.json. Held-out note: {HELDOUT_NOTE}."]
    return "\n".join(lines) + "\n"


P3_README = """# P3: new kinds (slot, not merged)

data/new_types/items.jsonl is produced by another agent and is NOT read by freeze_questions.py.
When that task is reviewed and accepted, merge it with:

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 \\
        python sensorbench/scripts/add_pool.py --pool data/new_types/items.jsonl --name P3_new_kinds

add_pool.py runs the same leakage and duplicate checks as the freeze and writes the pool here.
It does not change sft_pool.jsonl or the manifest sft_ids; a new SFT or RL merge is a separate, reviewed step.
"""


if __name__ == "__main__":
    main()
