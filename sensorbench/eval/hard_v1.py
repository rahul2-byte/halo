"""eval-hard-v1: a tougher eval drawn from our own generators (real data + held-out types + trained types in their
hard parameter regimes). Deterministic; CPU only; no API calls.

    python -m sensorbench.eval.hard_v1 build --out DIR       # items + files + build/verify/leakage reports + tar

Hard regime (objective, from the generated item, see `features`): for every template we draw a pool of candidate
items from fresh seeds and keep the ones ranking highest on the mean percentile of six measured features (data rows,
number of files, columns incl. distractors, missing/sentinel cell fraction, distinct UTC offsets, question length).
Real-data templates are also forced to the generator's hard window (21-42 days instead of their native tier).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pickle
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.env import grade_final  # noqa: E402
from sensorbench.eval import leakage  # noqa: E402
from sensorbench.generator import oracle_alt  # noqa: E402
from sensorbench.generator.real import build as RB  # noqa: E402
from sensorbench.generator.real import oracles as RO  # noqa: E402
from sensorbench.generator.real.templates import TEMPLATES as REAL_TEMPLATES  # noqa: E402
from sensorbench.generator.real.templates import OracleMismatch  # noqa: E402
from sensorbench.generator.templates.llm import NEW_ALT  # noqa: E402
from sensorbench.generator.v2 import (  # noqa: E402
    HELDOUT_V2, TRAIN_V2, V2_HELDOUT_SCHEMA_IDS, _close, generate_v2, task_id as syn_task_id,
)

NAME = "eval_hard_v1"
SPLIT_LABEL = "eval"                 # on-disk layout: eval.jsonl + files/eval/<id>/ (the run_eval / Modal layout)
SEED_FLOOR = 7_000_000               # every seed here is >= this; every other generator split base is < 5e6
SEED_STRIDE = 10_000                 # template k draws seeds SEED_FLOOR + k*SEED_STRIDE + j
WEAK = ("ratio.time_weighted_mean_ratio", "missing.interpolation_completeness_gain_asset",
        "timezones.mixed_offset_nearest_join", "bins.dominant_decile_label")
OPSD = ("opsd.capacity_factor", "opsd.local_peak_hour")
QUOTA_REAL, QUOTA_WEAK, QUOTA_HELD, QUOTA_TRAINED = 8, 13, 8, 4
CAND_FACTOR, CAND_MIN = 6, 24        # candidates per template = max(CAND_MIN, CAND_FACTOR * quota)
FEATURES = ("rows", "files", "cols", "missing_frac", "utc_offsets", "prompt_chars")
MISSING_TOKENS = {"", "NA", "nan", "NaN", "-999", "-999.0", "-1", "-1.0", "-9999", "null", "None"}
OFFSET_RE = re.compile(r"[+-]\d\d:?\d\d\b|Z\b")
REF_MARK = "__REF_RESULT__"


# ------------------------------------------------------------------ composition
def composition() -> dict[str, tuple[str, int]]:
    """template -> (stratum, quota). Strata: real (14 real-data templates incl. the 2 OPSD held-out ones),
    held-out (7 synthetic held-out types; the 4 weakest get more items), trained-hard (33 trained types)."""
    comp = {t: ("real", QUOTA_REAL) for t in sorted(REAL_TEMPLATES)}
    comp.update({t: ("held-out", QUOTA_WEAK if t in WEAK else QUOTA_HELD) for t in sorted(HELDOUT_V2)})
    comp.update({t: ("trained-hard", QUOTA_TRAINED) for t in sorted(TRAIN_V2)})
    return comp


def template_index(t: str) -> int:
    return sorted(composition()).index(t)


SUBSET_N = 200
SUBSET_STRATA = ("real", "held-out", "trained-hard")


def subset_ids(rows: list[dict], n: int = SUBSET_N) -> list[str]:
    """Fixed stratified subset for the paid big-model runs: n split as evenly as possible over the 3 strata (first
    strata get the remainder), and inside a stratum a round-robin over its templates (sorted), each template's items
    in hardness order (index desc, then id). Deterministic in the rows."""
    per = {s: n // len(SUBSET_STRATA) + (i < n % len(SUBSET_STRATA)) for i, s in enumerate(SUBSET_STRATA)}
    out = []
    for s in SUBSET_STRATA:
        by_t = defaultdict(list)
        for r in rows:
            if r["stratum"] == s:
                by_t[r["template"]].append(r)
        queues = [sorted(v, key=lambda r: (-r["hard"]["index"], r["id"])) for _, v in sorted(by_t.items())]
        take, k = [], 0
        while len(take) < per[s] and any(queues):
            q = queues[k % len(queues)]
            if q:
                take.append(q.pop(0)["id"])
            k += 1
        if len(take) < per[s]:
            raise ValueError(f"stratum {s}: only {len(take)} items for a subset share of {per[s]}")
        out += take
    return out


# ------------------------------------------------------------------ hardness
def features(files: dict, prompt: str) -> dict:
    rows = cells = miss = 0
    cols, offsets = 0, set()
    for text in files.values():
        lines = text.splitlines()
        if not lines:
            continue
        header = lines[0].split(",")
        cols = max(cols, len(header))
        body = lines[1:]
        rows += len(body)
        for ln in body[:3000]:
            parts = ln.split(",")
            cells += len(parts)
            miss += sum(1 for p in parts if p.strip() in MISSING_TOKENS)
            offsets.update(OFFSET_RE.findall(ln))
    return {"rows": rows, "files": len(files), "cols": cols, "missing_frac": round(miss / cells, 5) if cells else 0.0,
            "utc_offsets": len(offsets), "prompt_chars": len(prompt)}


def hardness(feats: list[dict]) -> list[float]:
    """Mean within-pool percentile rank (ties averaged) over FEATURES; 1.0 = hardest on every feature."""
    n = len(feats)
    if n == 1:
        return [0.5]
    score = [0.0] * n
    for f in FEATURES:
        vals = [x[f] for x in feats]
        order = sorted(range(n), key=lambda i: vals[i])
        rank = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            r = (i + j) / 2 / (n - 1)
            for k in range(i, j + 1):
                rank[order[k]] = r
            i = j + 1
        score = [s + r for s, r in zip(score, rank, strict=True)]
    return [round(s / len(FEATURES), 5) for s in score]


# ------------------------------------------------------------------ candidates
@dataclasses.dataclass
class Cand:
    template: str
    seed: int
    id: str
    task: object
    split: str                 # generator split the item was drawn from
    schema_id: str | None
    real: bool
    feats: dict = dataclasses.field(default_factory=dict)
    h: float = 0.0


def _two_oracles_agree(t: str, task) -> bool:
    alt = NEW_ALT.get(t) or oracle_alt.ALT.get(t)
    return alt is None or _close(alt(task.files, task.params), task.value)


def syn_candidates(t: str, n: int, drops: Counter) -> list[Cand]:
    out, k = [], template_index(t)
    pool = V2_HELDOUT_SCHEMA_IDS
    for j in range(n):
        seed = SEED_FLOOR + k * SEED_STRIDE + j
        sid = pool[(j + k) % len(pool)]
        try:
            task = generate_v2(t, seed, "fresh", schema_id=sid, paraphrased=False)
        except RuntimeError:
            drops[(t, "degenerate")] += 1
            continue
        if not _two_oracles_agree(t, task):
            drops[(t, "oracle_disagree")] += 1
            continue
        out.append(Cand(t, seed, syn_task_id(task), task, "fresh", sid, False))
    return out


def real_split(t: str) -> str:
    return "heldout_real" if t in OPSD else "eval_real"


def generate_real_hard(t: str, seed: int, split: str):
    """RB.generate with the template forced to the hard window (21-42 days); same rng recipe."""
    tpl = dataclasses.replace(REAL_TEMPLATES[t], tier="hard")
    for attempt in range(RB.MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, zlib.crc32(t.encode()), attempt])
        task = tpl.build(tpl, rng, split)
        if task is not None:
            task.seed = seed
            task.prompt += window_note(task.prov)
            return task
    raise RuntimeError(f"no valid item for {t} seed={seed}")


def window_note(prov: dict) -> str:
    """Factual slice description appended to every real-data question. Several real templates name only the asset
    (or nothing), so without it the same question text recurs across windows and pools."""
    return (f" The files are a slice of the {prov['dataset'].upper()} dataset cut from {str(prov['start'])[:19]} "
            f"(inclusive) to {str(prov['end'])[:19]} (exclusive), in the time basis described above.")


def real_candidates(t: str, n: int, drops: Counter) -> list[Cand]:
    out, k, split = [], template_index(t), real_split(t)
    for j in range(n):
        seed = SEED_FLOOR + k * SEED_STRIDE + j
        try:
            task = generate_real_hard(t, seed, split)
        except OracleMismatch:
            drops[(t, "oracle_disagree")] += 1
            continue
        except RuntimeError:
            drops[(t, "degenerate")] += 1
            continue
        out.append(Cand(t, seed, RB.task_id(task), task, split, task.schema_id, True))
    return out


def select(cands: list[Cand], quota: int, index: leakage.PoolIndex | None = None, drops: Counter | None = None) -> list[Cand]:
    """Score the pool, then take the hardest `quota` distinct-question items (ties -> lower seed). With `index`, a
    candidate that hits any pool key (id, template+seed, question text, file hashes) is skipped and counted."""
    feats = [features(c.task.files, c.task.prompt) for c in cands]
    for c, f, h in zip(cands, feats, hardness(feats), strict=True):
        c.feats, c.h = f, h
    seen, out = set(), []
    for c in sorted(cands, key=lambda c: (-c.h, c.seed)):
        q = leakage.norm_text(c.task.prompt)
        if q in seen:
            continue
        if index is not None:
            probe = {"id": c.id, "template": c.template, "seed": c.seed, "prompt": c.task.prompt}
            res = leakage.check_pools([probe], index, {c.id: c.task.files})
            if res["n_hits"]:
                if drops is not None:
                    for key in res["hits"]:
                        drops[(c.template, f"pool_overlap_{key}")] += 1
                continue
        seen.add(q)
        out.append(c)
        if len(out) == quota:
            break
    return out


# ------------------------------------------------------------------ rows / files
def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return str(v)


def row_of(c: Cand, stratum: str, pool_feats: list[dict]) -> dict:
    task = c.task
    native_tier = REAL_TEMPLATES[c.template].tier if c.real else task.tier
    row = task.row(SPLIT_LABEL, c.id)
    params = json.loads(json.dumps(task.params, default=_plain, sort_keys=True))
    med = {f: float(np.median([x[f] for x in pool_feats])) for f in FEATURES}
    row.update({
        "set": NAME, "stratum": stratum, "real": c.real, "native_tier": native_tier,
        "heldout_template": c.template in HELDOUT_V2 or c.template in OPSD, "gen_split": c.split,
        "params": params, "params_sha": leakage.params_hash(params), "files_sha": leakage.files_hash(task.files),
        "hard": {"index": c.h, "features": c.feats, "pool_median": med, "pool_n": len(pool_feats)},
    })
    if c.real:
        row["provenance"] = task.prov
        row["dataset"] = task.prov.get("dataset")
    else:
        row["dataset"] = "synthetic"
    return row


def write_item(out: Path, row: dict, task) -> None:
    d = out / "files" / SPLIT_LABEL / row["id"]
    d.mkdir(parents=True, exist_ok=True)
    for name, text in task.files.items():
        (d / name).write_text(text, newline="\n")


# ------------------------------------------------------------------ verification (unique gold + sandbox reference)
def _bundle() -> dict[str, bytes]:
    """The generator source tree, shipped into the sandbox so the reference solution runs there on the item's CSVs."""
    pkg = ROOT / "sensorbench"
    files = {"sensorbench/__init__.py": (pkg / "__init__.py").read_bytes()}
    for p in sorted((pkg / "generator").rglob("*.py")):
        files[str(p.relative_to(ROOT))] = p.read_bytes()
    return files


REF_PROGRAM = """
import json, os, pickle, sys
sys.path.insert(0, os.getcwd())
spec = json.load(open("__ref_spec.json"))
params = pickle.load(open("__ref_params.pkl", "rb"))
files = {n: open(n, newline="").read() for n in spec["files"]}
if spec["real"]:
    from sensorbench.generator.real.oracles import STD as REF
    fn = REF[spec["template"]]
else:
    from sensorbench.generator.templates.llm import NEW_ALT
    from sensorbench.generator.oracle_alt import ALT
    fn = NEW_ALT.get(spec["template"]) or ALT.get(spec["template"])
    if fn is None:  # no stdlib second oracle for this type: run the pandas oracle instead
        from sensorbench.generator.oracle import solve
        fn = lambda f, p: solve(spec["template"], f, p)
v = fn(files, params)
try:
    import numpy as np
    if isinstance(v, np.generic):
        v = v.item()
except ImportError:
    pass
if isinstance(v, (list, tuple, set)):
    v = sorted(str(x) for x in v)
print(MARK + json.dumps({"value": v, "unit": spec["unit"]}, default=str))
""".replace("MARK", repr(REF_MARK))


def reference_kind(row: dict) -> str:
    if row["real"]:
        return "stdlib second oracle (real/oracles.STD)"
    t = row["template"]
    return "stdlib second oracle" if (t in NEW_ALT or t in oracle_alt.ALT) else "pandas oracle only (no second oracle)"


def reference_in_sandbox(sandbox, row: dict, task, bundle: dict, timeout: float = 120.0) -> tuple[float, str]:
    """Run the independent (stdlib) reference solution in the sandbox on the item's CSVs. Returns (score, detail):
    score is the grader's verdict of the reference answer against the stored gold."""
    spec = {"template": row["template"], "real": row["real"], "files": sorted(task.files),
            "unit": row["answer"].get("unit")}
    files = {n: t.encode("utf-8") for n, t in task.files.items()}
    files.update(bundle)
    files["__ref_spec.json"] = json.dumps(spec).encode()
    files["__ref_params.pkl"] = pickle.dumps(task.params)
    session = sandbox.open_session(files)
    try:
        res = session.run(REF_PROGRAM, timeout=timeout)
    finally:
        session.close()
    line = next((ln for ln in reversed(res.stdout.splitlines()) if ln.startswith(REF_MARK)), None)
    if line is None:
        return 0.0, f"no result rc={res.returncode} {res.render()[-300:]!r}"
    final = "FINAL_ANSWER: " + line[len(REF_MARK):]
    return float(grade_final(final, row["answer"])), line[len(REF_MARK):][:200]


def gold_checks(row: dict, task, regen) -> list[str]:
    """Problems with the gold answer: non-finite, empty, not reproducible from (template, seed), pandas vs stdlib
    oracle disagreement. Empty list = unique gold."""
    bad = []
    v = task.value
    if isinstance(v, float) and not math.isfinite(v):
        bad.append("non_finite")
    if v is None or v == "" or (isinstance(v, list) and not v):
        bad.append("empty")
    again = regen()
    if leakage.files_hash(again.files) != row["files_sha"] or again.prompt != task.prompt or again.value != task.value:
        bad.append("not_reproducible")
    if row["real"]:
        if not RO.agree(RO.PD[row["template"]](task.files, task.params), RO.STD[row["template"]](task.files, task.params)):
            bad.append("oracle_disagree")
    elif not _two_oracles_agree(row["template"], task):
        bad.append("oracle_disagree")
    if row["template"] == "bdg2.peak_hour" and RO.peak_hour_margin(task.files, task.params) < 1e-4:
        bad.append("argmax_tie")
    if row["template"] == "beijing.worst_day" and RO.worst_day_margin(task.files, task.params) < 1e-6:
        bad.append("argmax_tie")
    if row["template"] == "opsd.local_peak_hour" and RO.local_peak_margin(task.files, task.params) < 1e-4:
        bad.append("argmax_tie")
    return bad


# ------------------------------------------------------------------ build
def build(out: Path, sandbox_backend: str = "auto", verify: bool = True, pools: bool = True,
          templates: list[str] | None = None) -> dict:
    from sensorbench.sandbox import make_sandbox  # noqa: PLC0415  heavy; only the verify step needs it
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    comp = composition()
    if templates:
        comp = {t: comp[t] for t in templates}
    drops: Counter = Counter()
    index = leakage.build_index() if pools else None
    picked: list[tuple[Cand, str, list[dict]]] = []
    for t, (stratum, quota) in comp.items():
        n = max(CAND_MIN, CAND_FACTOR * quota)
        cands = real_candidates(t, n, drops) if stratum == "real" else syn_candidates(t, n, drops)
        sel = select(cands, quota, index, drops)
        if len(sel) < quota:
            drops[(t, "short_of_quota")] += quota - len(sel)
        picked += [(c, stratum, [x.feats for x in cands]) for c in sel]
        print(f"[hard_v1] {t}: {len(cands)} candidates -> {len(sel)}/{quota}", flush=True)

    rows, tasks = [], {}
    for c, stratum, pool_feats in picked:
        r = row_of(c, stratum, pool_feats)
        rows.append(r)
        tasks[r["id"]] = c
    verify_log, dropped = [], []
    if verify:
        sb = make_sandbox(sandbox_backend)
        bundle = _bundle()
        try:
            for r in rows:
                c = tasks[r["id"]]
                regen = ((lambda c=c: generate_real_hard(c.template, c.seed, c.split)) if c.real else
                         (lambda c=c: generate_v2(c.template, c.seed, "fresh", schema_id=c.schema_id)))
                bad = gold_checks(r, c.task, regen)
                score, detail = reference_in_sandbox(sb, r, c.task, bundle)
                if score < 1.0:
                    bad.append("sandbox_reference_mismatch")
                verify_log.append({"id": r["id"], "template": r["template"], "problems": bad, "ref_score": score,
                                   "ref_kind": reference_kind(r),
                                   "ref_output": detail, "gold": r["answer"]["value"]})
                if bad:
                    dropped.append({"id": r["id"], "template": r["template"], "why": bad})
        finally:
            sb.close()
    drop_ids = {d["id"] for d in dropped}
    rows = [r for r in rows if r["id"] not in drop_ids]
    for r in rows:
        write_item(out, r, tasks[r["id"]].task)
    with open(out / f"{SPLIT_LABEL}.jsonl", "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    files_by_id = {r["id"]: tasks[r["id"]].task.files for r in rows}
    leak = {"skipped": True}
    if pools:
        leak = leakage.check_pools(rows, index, files_by_id)
        leak["internal_duplicates"] = leakage.internal_duplicates(rows)
        leak["seed_floor_ok"] = all(r["seed"] >= SEED_FLOOR for r in rows)
    report = {
        "set": NAME, "n_items": len(rows), "secs": round(time.time() - t0, 1),
        "per_stratum": dict(Counter(r["stratum"] for r in rows)),
        "per_template": dict(sorted(Counter(r["template"] for r in rows).items())),
        "generation_drops": {f"{t}|{why}": n for (t, why), n in sorted(drops.items()) if n},
        "verify": {"ran": verify, "checked": len(verify_log), "dropped": dropped,
                   "ref_all_pass": all(v["ref_score"] >= 1.0 for v in verify_log)},
        "leakage": {k: v for k, v in leak.items() if k != "pools_read"},
        "pools_read": leak.get("pools_read", {}),
        "items_sha256": hashlib.sha256((out / f"{SPLIT_LABEL}.jsonl").read_bytes()).hexdigest(),
    }
    sub = subset_ids(rows) if not templates else []
    (out / "subset200_ids.txt").write_text("".join(i + "\n" for i in sub))
    report["subset200"] = {"n": len(sub), "per_stratum": dict(Counter(next(r["stratum"] for r in rows if r["id"] == i) for i in sub))}
    (out / "build_report.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "verify_log.jsonl").write_text("".join(json.dumps(v, default=str) + "\n" for v in verify_log))
    if pools and (leak["n_hits"] or leak["internal_duplicates"] or not leak["seed_floor_ok"]):
        raise SystemExit(f"LEAKAGE: {json.dumps(report['leakage'], default=str)[:2000]}")
    return report


def pack(out: Path, tar_path: Path) -> str:
    from sensorbench.scripts.package_items import pack as _pack  # noqa: PLC0415
    _pack(out, SPLIT_LABEL, tar_path)
    return hashlib.sha256(tar_path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--tar", default=None, help="also write the deterministic items tar here")
    b.add_argument("--sandbox", default="auto")
    b.add_argument("--no-verify", action="store_true")
    b.add_argument("--templates", default="", help="comma list (debug: build only these)")
    a = ap.parse_args(argv)
    rep = build(Path(a.out), a.sandbox, verify=not a.no_verify,
                templates=[t for t in a.templates.split(",") if t] or None)
    if a.tar:
        rep["tar_sha256"] = pack(Path(a.out), Path(a.tar))
        (Path(a.out) / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("per_template", "pools_read")}, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
