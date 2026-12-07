"""Fresh SFT training items for the TRAINED eval-hard-v1 templates (SFT round 3). CPU only; no API or GPU calls.

    python -m sensorbench.scripts.sft_r3_items weights --traj <rl_c1 merged_trajectories.jsonl> --out data/sft_r3/weighted_templates.json
    python -m sensorbench.scripts.sft_r3_items build --out data/sft_r3/items --quota-per-template 27 \
        --weighted-templates data/sft_r3/weighted_templates.json

Same machinery as eval-hard-v1 (hard_v1.select, row_of, gold_checks, reference_in_sandbox, generate_real_hard), but
drawn from fresh TRAIN seeds for the trained templates only. Output: <out>/train.jsonl, <out>/files/train/<id>/,
<out>/build_report.json and <out>/../leakage_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../halo-private
WHITE = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensorbench.eval import hard_v1 as H  # noqa: E402
from sensorbench.eval import leakage  # noqa: E402
from sensorbench.eval.run_eval import forbidden_train_templates  # noqa: E402
from sensorbench.generator.real import build as RB  # noqa: E402
from sensorbench.generator.real import sources as RS  # noqa: E402
from sensorbench.generator.real.templates import TEMPLATES as REAL_TEMPLATES  # noqa: E402
from sensorbench.generator.real.templates import OracleMismatch  # noqa: E402
from sensorbench.generator.v2 import TRAIN_V2, V2_TRAIN_SCHEMA_IDS, generate_v2, task_id as syn_task_id  # noqa: E402

NAME = "sft_r3"
SPLIT_LABEL = "train"
# Fresh train seed base. eval-hard-v1 draws 7,000,000..7,530,024 (hard_v1.SEED_FLOOR) and the generator's own split
# bases are < 4e6, so seeds >= 8e6 are disjoint from every pool (leakage.check_pools checks this per item).
SEED_FLOOR = 8_000_000
SEED_STRIDE = 10_000
HELDOUT_7 = ("joins.region_median", "anomaly.episode_count", "timezones.mixed_offset_nearest_join",
             "missing.interpolation_completeness_gain_asset", "quality.longest_sentinel_aware_gap",
             "bins.dominant_decile_label", "ratio.time_weighted_mean_ratio")
QUOTA_DEFAULT = 27
WEIGHT_FACTOR_DEFAULT = 1.5
WEIGHTED_CRITERIA = ("failed_once", "tool_calls_above_mean", "tool_error")
RL_C1_TRAJ = WHITE / "runs" / "eval_hard_v1" / "modal" / "rl_c1" / "merged_trajectories.jsonl"
MIN_TOOL_CALL_GAP = 1.0


# ------------------------------------------------------------------ template sets
def trained_templates() -> dict[str, str]:
    """template -> kind ('synthetic' | 'real') for every TRAINED template: TRAIN_V2 plus the non-held-out real ids.
    opsd.* (heldout_real) is never in here."""
    out = {t: "synthetic" for t in TRAIN_V2}
    out.update({t: "real" for t in REAL_TEMPLATES if not REAL_TEMPLATES[t].heldout})
    return out


def assert_no_heldout(rows: list[dict]) -> None:
    """Held-out guard: refuses any row whose template is a held-out one (forbidden_train_templates + the 7 ids).
    Raises SystemExit so a build cannot write a train set that contains a held-out type."""
    banned = forbidden_train_templates() | set(HELDOUT_7)
    bad = sorted({r["template"] for r in rows if r["template"] in banned})
    if bad:
        raise SystemExit(f"HELDOUT TEMPLATE IN TRAIN SET: {bad}")


def check_train_file(path: Path) -> list[dict]:
    """Reads a train.jsonl and applies the held-out guard to its rows. Returns the rows."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert_no_heldout(rows)
    return rows


def missing_real_assets() -> list[str]:
    """Raw real-data files the train_real split reads (bdg2, beijing, pleia). Missing ones are named, never faked."""
    raw = RS.RAW
    missing = [str(raw / f) for f in ("bdg2_electricity.csv", "bdg2_metadata.csv", "bdg2_weather.csv")
               if not (raw / f).exists()]
    if not any((raw / "beijing").rglob("PRSA_Data_*.csv")):
        missing.append(str(raw / "beijing" / "PRSA_Data_*.csv"))
    base = next((raw / "pleia").rglob("processed_data"), None) if (raw / "pleia").exists() else None
    if base is None:
        missing.append(str(raw / "pleia" / "**" / "processed_data"))
    else:
        for name in [f"cons{b}-60T.csv" for b in "ABC"] + [f"temp-sensor{b}-60T.csv" for b in "ABC"] + [
                "data-weather-60T.csv"]:
            if not (base / name).exists():
                missing.append(str(base / name))
    return missing


# ------------------------------------------------------------------ weights (from rl_c1 eval-hard-v1 trajectories)
def weights_report(traj: Path, trained: set[str]) -> dict:
    """Streams the rl_c1 episodes and reads only template, objective, n_tool_calls, n_errors. A template is weighted when
    rl_c1 failed it at least once (objective < 1), or its mean tool calls exceed the all-episode mean by >= 1, or any of
    its episodes had a tool error."""
    per = defaultdict(lambda: {"n_episodes": 0, "n_failed": 0, "tool_calls_sum": 0, "n_tool_error_episodes": 0})
    total_calls = total_eps = 0
    with traj.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d = per[r["template"]]
            tc = int(r.get("n_tool_calls") or 0)
            d["n_episodes"] += 1
            d["n_failed"] += int(float(r.get("objective") or 0.0) < 1.0)
            d["tool_calls_sum"] += tc
            d["n_tool_error_episodes"] += int(int(r.get("n_errors") or 0) > 0)
            total_calls += tc
            total_eps += 1
    all_mean = total_calls / total_eps if total_eps else 0.0
    templates = {}
    for t in sorted(per):
        d = per[t]
        mean = d["tool_calls_sum"] / d["n_episodes"]
        reasons = []
        if d["n_failed"] >= 1:
            reasons.append("failed_once")
        if mean - all_mean >= MIN_TOOL_CALL_GAP:
            reasons.append("tool_calls_above_mean")
        if d["n_tool_error_episodes"] >= 1:
            reasons.append("tool_error")
        templates[t] = {**d, "mean_tool_calls": round(mean, 4), "weighted": bool(reasons), "reasons": reasons,
                        "trained": t in trained}
    weighted = [t for t in templates if templates[t]["weighted"]]
    return {"source": str(traj), "n_episodes": total_eps, "all_episode_mean_tool_calls": round(all_mean, 4),
            "rule": {"failed_once": "objective < 1 in >= 1 episode", "tool_calls_above_mean":
                     f"template mean tool calls - all-episode mean >= {MIN_TOOL_CALL_GAP}",
                     "tool_error": "n_errors >= 1 in >= 1 episode"},
            "n_templates": len(templates), "weighted": weighted,
            "weighted_trained": [t for t in weighted if t in trained],
            "templates": templates}


def load_weighted(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return set(json.loads(path.read_text())["weighted"])


def quota_plan(templates: list[str], weighted: set[str], avg: int, factor: float) -> dict[str, int]:
    """Unweighted templates get base quota b, weighted ones round(b * factor), with b chosen so the total is about
    avg * len(templates) (the ~1,200 target when avg is 27). Same plan for every run that uses the same roster."""
    n_w = sum(1 for t in templates if t in weighted)
    base = avg * len(templates) / (len(templates) + (factor - 1) * n_w)
    b = max(1, round(base))
    return {t: (round(b * factor) if t in weighted else b) for t in templates}


# ------------------------------------------------------------------ candidates (train seeds / train splits)
def syn_train_candidates(t: str, k: int, n: int, drops: Counter) -> list[H.Cand]:
    out = []
    for j in range(n):
        seed = SEED_FLOOR + k * SEED_STRIDE + j
        sid = V2_TRAIN_SCHEMA_IDS[(j + k) % len(V2_TRAIN_SCHEMA_IDS)]
        try:
            task = generate_v2(t, seed, "train", schema_id=sid, paraphrased=False)
        except RuntimeError:
            drops[(t, "degenerate")] += 1
            continue
        if not H._two_oracles_agree(t, task):
            drops[(t, "oracle_disagree")] += 1
            continue
        out.append(H.Cand(t, seed, syn_task_id(task), task, "train", sid, False))
    return out


def real_train_candidates(t: str, k: int, n: int, drops: Counter) -> list[H.Cand]:
    out = []
    for j in range(n):
        seed = SEED_FLOOR + k * SEED_STRIDE + j
        try:
            task = H.generate_real_hard(t, seed, "train_real")
        except OracleMismatch:
            drops[(t, "oracle_disagree")] += 1
            continue
        except RuntimeError:
            drops[(t, "degenerate")] += 1
            continue
        out.append(H.Cand(t, seed, RB.task_id(task), task, "train_real", task.schema_id, True))
    return out


def row_for_train(c: H.Cand, pool_feats: list[dict]) -> dict:
    row = H.row_of(c, "trained-hard", pool_feats)
    row["set"] = NAME
    row["split"] = SPLIT_LABEL
    row["files"] = {name: f"{SPLIT_LABEL}/{c.id}/{name}" for name in c.task.files}
    return row


def write_item(out: Path, row: dict, task) -> None:
    d = out / "files" / SPLIT_LABEL / row["id"]
    d.mkdir(parents=True, exist_ok=True)
    for name, text in task.files.items():
        (d / name).write_text(text, newline="\n")


# ------------------------------------------------------------------ build
def build(out: Path, quota: int, weighted: set[str], weight_factor: float, only: list[str] | None,
          sandbox_backend: str = "auto") -> dict:
    from sensorbench.sandbox import make_sandbox  # noqa: PLC0415  heavy; only the verify step needs it
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    all_trained = trained_templates()
    order = {t: i for i, t in enumerate(sorted(all_trained))}   # seed index is fixed by the full trained roster
    assert_no_heldout([{"template": t} for t in all_trained])
    missing = missing_real_assets()
    trained = dict(all_trained)
    if missing:  # never fake a real asset: the real templates are skipped and the report names what is missing
        print(f"[sft_r3] real assets missing, skipping the real templates: {missing}", flush=True)
        trained = {t: k for t, k in trained.items() if k == "synthetic"}
    if only:
        unknown = [t for t in only if t not in all_trained]
        if unknown:
            raise SystemExit(f"not trained templates: {unknown}")
        trained = {t: all_trained[t] for t in only if t in trained}

    drops: Counter = Counter()
    plan = quota_plan(sorted(trained), weighted, quota, weight_factor)   # roster-wide plan; --templates only filters
    index = leakage.build_index()
    picked: list[tuple[H.Cand, list[dict]]] = []
    per_template: dict[str, dict] = {}
    for t, kind in trained.items():
        q = plan[t]
        n = max(H.CAND_MIN, H.CAND_FACTOR * q)
        k = order[t]
        cands = syn_train_candidates(t, k, n, drops) if kind == "synthetic" else real_train_candidates(t, k, n, drops)
        sel = H.select(cands, q, index, drops)
        if len(sel) < q:
            drops[(t, "short_of_quota")] += q - len(sel)
        pool_feats = [c.feats for c in cands]
        picked += [(c, pool_feats) for c in sel]
        per_template[t] = {"kind": kind, "quota": q, "weighted": t in weighted, "candidates": len(cands),
                           "selected": len(sel)}
        print(f"[sft_r3] {t} ({kind}): {len(cands)} candidates -> {len(sel)}/{q}", flush=True)

    rows, tasks = [], {}
    for c, pool_feats in picked:
        r = row_for_train(c, pool_feats)
        rows.append(r)
        tasks[r["id"]] = c

    verify_log, dropped = [], []
    sb = make_sandbox(sandbox_backend)
    bundle = H._bundle()
    try:
        for r in rows:
            c = tasks[r["id"]]
            regen = ((lambda c=c: H.generate_real_hard(c.template, c.seed, c.split)) if c.real else
                     (lambda c=c: generate_v2(c.template, c.seed, "train", schema_id=c.schema_id)))
            bad = H.gold_checks(r, c.task, regen)
            score, detail = H.reference_in_sandbox(sb, r, c.task, bundle)
            if score < 1.0:
                bad.append("sandbox_reference_mismatch")
            verify_log.append({"id": r["id"], "template": r["template"], "problems": bad, "ref_score": score,
                               "ref_kind": H.reference_kind(r), "ref_output": detail, "gold": r["answer"]["value"]})
            if bad:
                dropped.append({"id": r["id"], "template": r["template"], "why": bad})
                for why in bad:
                    drops[(r["template"], f"verify_{why}")] += 1
    finally:
        sb.close()
    drop_ids = {d["id"] for d in dropped}
    kept = [r for r in rows if r["id"] not in drop_ids]
    assert_no_heldout(kept)
    for r in kept:
        write_item(out, r, tasks[r["id"]].task)
    with open(out / f"{SPLIT_LABEL}.jsonl", "w", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    files_by_id = {r["id"]: tasks[r["id"]].task.files for r in kept}
    leak = leakage.check_pools(kept, index, files_by_id)
    leak["internal_duplicates"] = leakage.internal_duplicates(kept)
    leak["seed_floor_ok"] = all(r["seed"] >= SEED_FLOOR for r in kept)
    (out.parent / "leakage_report.json").write_text(json.dumps(leak, indent=1, default=str))

    per_class = Counter("synthetic" if r["real"] is False else "real" for r in kept)
    per_tpl_kept = Counter(r["template"] for r in kept)
    for t in per_template:
        per_template[t]["kept"] = per_tpl_kept.get(t, 0)
    report = {
        "set": NAME, "split": SPLIT_LABEL, "n_items": len(kept), "secs": round(time.time() - t0, 1),
        "seed_floor": SEED_FLOOR, "seed_stride": SEED_STRIDE, "quota_per_template": quota,
        "weight_factor": weight_factor, "weighted_templates_applied": sorted(t for t in per_template if t in weighted),
        "quota_plan_total": sum(plan[t] for t in trained),
        "real_assets_missing": missing,
        "trained_templates": {"total": len(trained), "synthetic": sum(1 for k in trained.values() if k == "synthetic"),
                              "real": sum(1 for k in trained.values() if k == "real"),
                              "real_in_roster": sum(1 for k in all_trained.values() if k == "real")},
        "items_per_class": dict(per_class),
        "items_per_template": dict(sorted(per_tpl_kept.items())),
        "per_template": per_template,
        "drops": {f"{t}|{why}": n for (t, why), n in sorted(drops.items()) if n},
        "verify": {"checked": len(verify_log), "dropped": dropped,
                   "ref_all_pass": all(v["ref_score"] >= 1.0 for v in verify_log)},
        "leakage": {"n_hits": leak["n_hits"], "hits": leak["hits"], "internal_duplicates": leak["internal_duplicates"],
                    "seed_floor_ok": leak["seed_floor_ok"], "pools_read": len(leak["pools_read"]),
                    "pools_missing": leak["pools_missing"], "report": str(out.parent / "leakage_report.json")},
        "heldout_check": {"forbidden_templates": len(forbidden_train_templates() | set(HELDOUT_7)),
                          "rows_checked": len(kept), "heldout_rows": 0, "passed": True},
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "verify_log.jsonl").write_text("".join(json.dumps(v, default=str) + "\n" for v in verify_log))
    if leak["n_hits"] or leak["internal_duplicates"] or not leak["seed_floor_ok"]:
        raise SystemExit(f"LEAKAGE: {json.dumps(report['leakage'], default=str)[:2000]}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights", help="weighted-template list from rl_c1 eval-hard-v1 trajectories")
    w.add_argument("--traj", default=str(RL_C1_TRAJ))
    w.add_argument("--out", default=str(ROOT / "data" / "sft_r3" / "weighted_templates.json"))
    b = sub.add_parser("build", help="fresh trained-template SFT items")
    b.add_argument("--out", default=str(ROOT / "data" / "sft_r3" / "items"))
    b.add_argument("--quota-per-template", dest="quota", type=int, default=QUOTA_DEFAULT,
                   help="average items per trained template; the plan keeps the total near avg x templates")
    b.add_argument("--weighted-templates", dest="weighted", default=None,
                   help="JSON from the weights subcommand; weighted templates get --weight-factor x the base quota")
    b.add_argument("--weight-factor", dest="weight_factor", type=float, default=WEIGHT_FACTOR_DEFAULT)
    b.add_argument("--templates", default="", help="comma list (smoke only): build just these trained templates")
    b.add_argument("--sandbox", default="auto")
    a = ap.parse_args(argv)
    if a.cmd == "weights":
        rep = weights_report(Path(a.traj), set(trained_templates()))
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({k: v for k, v in rep.items() if k != "templates"}, indent=1)[:3000])
        return 0
    only = [t for t in a.templates.split(",") if t] or None
    rep = build(Path(a.out), a.quota, load_weighted(Path(a.weighted)) if a.weighted else set(), a.weight_factor,
                only, a.sandbox)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("per_template", "verify")}, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
