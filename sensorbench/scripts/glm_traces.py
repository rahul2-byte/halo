"""Item set + trace selection for the efficient-style teacher round (GLM-5.3-Flash, DeepSeek-V4-Pro retry).

  build-items           the teacher-round item list: (a) every SensorBench item id behind the teacher/C rows of the
                        final SFT mix (sampled stratified by template when (a)+(b) exceeds --max-total) + (b) the
                        fresh selfteach2 items. Writes one items jsonl per source data root under --out/items plus a
                        manifest. The training-leak guard is applied here as a HARD ERROR (held-out templates, eval/
                        unseen/eval_real ids, eval seed floor) - the same guard build_sft_mix.py `final` enforces.
  subsample             keep a seeded, template-stratified share of each items group (spend-cap sizing)
  prepare-selfteach2    untar the selfteach2 shards into a data root whose files/ holds every item CSV.
  select                read the teacher_attempts.jsonl files of the teacher runs: keep only traces graded correct by
                        the sandbox grader whose FINAL_ANSWER passes check_answer_grounding, up to --max-paths DISTINCT
                        correct traces per item (fewest tool calls first, then fewest tokens), and write them in the
                        row schema build_sft_mix.py `final` reads (prompt/tools/id/template/family/tier/
                        generated_with/path_index). Writes sft_traces.jsonl + selection_report.json.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.scripts.glm_traces \
        build-items --out data/glm_traces --max-total 5000
    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.scripts.glm_traces \
        prepare-selfteach2 --out data/glm_traces/selfteach2_root
    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.scripts.glm_traces \
        select --attempts 'data/glm_traces/runs/*/teacher_attempts.jsonl' --items 'data/glm_traces/items/*.jsonl' \
        --out data/glm_traces/sft_traces.jsonl --report data/glm_traces/selection_report.json

No network, no paid calls. Item ids are mapped to their data root via the teacher trace file that produced their
final-mix row (the same id can exist in several train files with different CSVs).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench import prompts  # noqa: E402
from sensorbench.eval.run_eval import forbidden_train_templates  # noqa: E402
from sensorbench.grader import episode_stats  # noqa: E402
from sensorbench.scripts import teacher_traces as tt  # noqa: E402
from sensorbench.scripts.build_sft_mix import ROW_KEYS, all_ids, downsample, eval_seed_floor, id_seed  # noqa: E402
from sensorbench.scripts.check_answer_grounding import check_row  # noqa: E402

GENERAL_SKILLS_PREFIXES = ("argilla/", "smoltalk/", "openai/gsm8k", "meta-math/MetaMathQA")
DEFAULT_FINAL_MIX = "data/final_mix/final/sft_final_t16_final1p.jsonl"
DEFAULT_SELFTEACH2_ITEMS = "data/selfteach2/items.jsonl"
DEFAULT_SELFTEACH2_SHARDS = "data/selfteach2/shards"
# (a) origin trace file -> (item train.jsonl, data root with files/). Which trace file produced a final-mix row decides
# the data root; ORIGIN_GROUP maps it to the run group (one teacher_traces.py run per group).
TRACE_ORIGIN = {
    "v3": ("data/sensorbench_v3/teacher_out/sft_traces.jsonl", "data/sensorbench_v3/train.jsonl", "data/sensorbench_v3"),
    "v2": ("data/sensorbench_v2/teacher_out/sft_traces.jsonl", "data/sensorbench_v2/train.jsonl", "data/sensorbench_v2"),
    "v1old": ("data/sensorbench_v2/sft/old_converted.jsonl", "data/sensorbench/train.jsonl", "data/sensorbench"),
    "v1": ("data/sensorbench/sft_traces.jsonl", "data/sensorbench/train.jsonl", "data/sensorbench"),
    "real": ("data/real_items/teacher_out/sft_traces.jsonl", "data/real_items/train_real/train_real.jsonl", "data/real_items/train_real"),
    "selfdistill": ("data/sensorbench_v2/selfdistill/sft_selfdistill.jsonl", "data/sensorbench_v2/train.jsonl", "data/sensorbench_v2"),
}
ORIGIN_GROUP = {"v3": "v3", "v2": "v2", "v1old": "v1", "v1": "v1", "real": "real", "selfdistill": "v2"}
GROUPS = ("v1", "v2", "v3", "real", "selfteach2")
EXCLUDE_ALL = ("data/real/built/eval_real.jsonl", "data/real/built/heldout_real.jsonl")


def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def teacher_item_ids(final_mix: Path) -> dict[str, dict]:
    """(a): id -> final-mix row for every row whose generated_with is a teacher model or 'C' (not a general-skills
    source such as argilla/smoltalk/gsm8k/MetaMathQA)."""
    out: dict[str, dict] = {}
    for r in read_jsonl(final_mix):
        if not str(r.get("generated_with") or "").startswith(GENERAL_SKILLS_PREFIXES):
            out[str(r["id"])] = r
    return out


def origin_groups(a_ids: set[str], trace_origin: dict | None = None) -> dict[str, set[str]]:
    """(a) id -> group (data root) via the trace file that produced its final-mix row."""
    trace_origin = trace_origin or TRACE_ORIGIN
    id2origin: dict[str, str] = {}
    for origin, (trace_path, _, _) in trace_origin.items():
        for r in read_jsonl(ROOT / trace_path):
            i = str(r.get("id"))
            if i in a_ids and i not in id2origin:
                id2origin[i] = origin
    missing = a_ids - set(id2origin)
    if missing:
        raise SystemExit(f"{len(missing)} final-mix ids not in any teacher trace file, e.g. {sorted(missing)[:3]}")
    groups = {g: set() for g in GROUPS if g != "selfteach2"}
    for i, o in id2origin.items():
        groups[ORIGIN_GROUP[o]].add(i)
    return groups


def guard_items(items: list[dict], src: str) -> None:
    """HARD ERROR on held-out templates, OPSD sources, eval/unseen/eval_real/heldout_real ids and ids in the eval seed
    range (same guard as build_sft_mix.guard_leakage, minus the real-source check which does not apply to items)."""
    banned = forbidden_train_templates()
    floor, _ = eval_seed_floor()
    excl = all_ids([ROOT / p for p in EXCLUDE_ALL if (ROOT / p).exists()])
    bad: dict[str, list[str]] = {}
    for r in items:
        i, t = str(r.get("id")), str(r.get("template") or "")
        seed = id_seed(i)
        why = ("heldout_template" if t in banned else "opsd_source" if t.startswith("opsd.") or i.startswith("op-")
               else "eval_id" if i in excl else "eval_seed_range" if seed is not None and seed >= floor else None)
        if why:
            bad.setdefault(why, []).append(i)
    if bad:
        raise SystemExit(f"LEAKAGE in items {src}: " + "; ".join(f"{k}: {len(v)} rows, e.g. {sorted(set(v))[:3]}" for k, v in sorted(bad.items())))


def build_items(out_dir: Path, final_mix: Path, selfteach2_items: Path, max_total: int = 5000, seed: int = 0,
                trace_origin: dict | None = None) -> dict:
    """Write per-group items jsonl ((a) sampled stratified by template to fit max_total together with all of (b),
    plus selfteach2.jsonl) and a manifest. Returns the manifest."""
    trace_origin = trace_origin or TRACE_ORIGIN
    out_dir = Path(out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    a_rows = teacher_item_ids(Path(final_mix))
    groups = origin_groups(set(a_rows), trace_origin)
    group_items: dict[str, list[dict]] = {}
    group_root: dict[str, str] = {}
    for origin, (_trace_path, items_path, data_root) in trace_origin.items():
        g = ORIGIN_GROUP[origin]
        if g in group_items:
            continue
        recs = {str(r["id"]): r for r in read_jsonl(ROOT / items_path)}
        ids = groups.get(g, set())
        missing = ids - set(recs)
        if missing:
            raise SystemExit(f"group {g}: {len(missing)} ids missing from {items_path}, e.g. {sorted(missing)[:3]}")
        group_items[g] = [recs[i] for i in sorted(ids)]
        group_root[g] = data_root
    st2 = read_jsonl(Path(selfteach2_items))
    a_all = [it for g in ("v1", "v2", "v3", "real") for it in group_items.get(g, [])]
    guard_items(a_all, "(a) final-mix ids")
    guard_items(st2, "(b) selfteach2")
    n_b = len(st2)
    n_a = max(0, max_total - n_b)
    a_sample = downsample(a_all, n_a, seed) if n_a < len(a_all) else list(a_all)
    sampled_ids = {str(r["id"]) for r in a_sample}
    per_group: dict[str, list[dict]] = {g: [it for it in group_items.get(g, []) if str(it["id"]) in sampled_ids]
                                        for g in ("v1", "v2", "v3", "real")}
    per_group["selfteach2"] = list(st2)
    for g, rows in per_group.items():
        write_jsonl(out_dir / "items" / f"{g}.jsonl", rows)
    man = {
        "final_mix": str(final_mix), "max_total": max_total, "seed": seed,
        "a_total": len(a_all), "a_sampled": len(a_sample), "b_total": n_b,
        "per_group": {g: len(rows) for g, rows in per_group.items()},
        "data_roots": {**group_root, "selfteach2": "<prepared by prepare-selfteach2>"},
        "per_template_sampled": dict(sorted(Counter(str(r.get("template")) for r in a_sample).items())),
        "n_templates": len({str(r.get("template")) for r in a_all}),
    }
    (out_dir / "items_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def subsample_items(rows: list[dict], fraction: float, seed: int = 0) -> list[dict]:
    """Keep round(fraction * n) items of each template (at least one per template), chosen with a seeded RNG;
    rows come back in their input order. Used when the full item set exceeds the teacher spend cap."""
    by_template: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_template[str(r.get("template"))].append(r)
    rng = random.Random(seed)
    keep: set[str] = set()
    for t in sorted(by_template):
        group = by_template[t]
        k = min(len(group), max(1, round(fraction * len(group))))
        keep.update(str(r["id"]) for r in rng.sample(group, k))
    return [r for r in rows if str(r["id"]) in keep]


def subsample(items_dir: Path, out_dir: Path, fraction: float, seed: int = 0) -> dict:
    """Write out_dir/<group>.jsonl for every group in items_dir, each stratified by template."""
    out_dir = Path(out_dir)
    counts = {}
    for g in GROUPS:
        src = Path(items_dir) / f"{g}.jsonl"
        rows = read_jsonl(src)
        sub = subsample_items(rows, fraction, seed)
        write_jsonl(out_dir / f"{g}.jsonl", sub)
        counts[g] = {"total": len(rows), "sampled": len(sub)}
    man = {"fraction": fraction, "seed": seed, "groups": counts,
           "sampled_total": sum(c["sampled"] for c in counts.values())}
    (out_dir / "subsample_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def prepare_selfteach2(out_root: Path, shards_dir: Path, items: Path) -> dict:
    """Untar every shard into out_root (shards carry files/train/... and files/train_real/...); verify every item's
    files resolve under out_root/files. Returns a small summary."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    shards = sorted(Path(shards_dir).glob("*.tar"))
    if not shards:
        raise SystemExit(f"no shards in {shards_dir}")
    for tar in shards:
        with tarfile.open(tar) as t:
            t.extractall(out_root, filter="data")
    missing = []
    rows = read_jsonl(items)
    for r in rows:
        f = r.get("files")
        f = json.loads(f) if isinstance(f, str) else f
        for _name, rel in (f or {}).items():
            if rel and not (out_root / "files" / rel).exists():
                missing.append(rel)
    if missing:
        raise SystemExit(f"{len(missing)} item files missing under {out_root}/files, e.g. {missing[:3]}")
    return {"out_root": str(out_root), "shards": len(shards), "items": len(rows), "missing": 0}


def is_correct(rec: dict) -> bool:
    """Graded correct by the sandbox grader (run_episode's grade_final) with at least one tool call."""
    return bool(rec.get("completed")) and float(rec.get("objective") or 0.0) >= 1.0 and int(rec.get("n_tool_calls") or 0) >= 1


def is_forced_final(rec: dict) -> bool:
    if rec.get("forced_final"):
        return True
    msgs = rec.get("messages") or []
    return any(m.get("role") == "user" and m.get("content") == prompts.FORCE_FINAL_MESSAGE for m in msgs[1:])


def turn_reasoning_max(rec: dict) -> float:
    """Largest single-turn reasoning in tokens. The API reports reasoning tokens per episode only, so each turn gets
    its share of the episode total in proportion to its reasoning text length (an estimate, not a per-call count)."""
    turns = [len(m.get("reasoning") or "") for m in rec.get("messages") or [] if m.get("role") == "assistant"]
    total_chars = sum(turns)
    if not total_chars:
        return 0.0
    total_tok = int(rec.get("reasoning_tokens") or 0)
    return max(total_tok * c / total_chars for c in turns)


def select(attempt_paths: list[Path], item_paths: list[Path], out_path: Path, report_path: Path,
           max_paths: int = 2, stateful: bool = True, sci_libs: bool = True,
           max_turn_reasoning: int = 2000, max_total_reasoning: int = 6000) -> dict:
    """Keep up to max_paths DISTINCT correct+grounded traces per item, fewest completion tokens (reasoning + visible,
    all turns), then fewest tool calls, then fewest code errors. Drops a trace whose total reasoning exceeds
    max_total_reasoning or whose estimated per-turn reasoning exceeds max_turn_reasoning. Writes build_sft_mix
    ROW_KEYS rows (+path_index) and returns the selection report."""
    items_by_id: dict[str, dict] = {}
    for p in item_paths:
        for r in read_jsonl(p):
            items_by_id[str(r["id"])] = r
    attempts: list[dict] = []
    for p in attempt_paths:
        attempts += read_jsonl(p)
    per_item: dict[str, list[dict]] = defaultdict(list)
    attempted: set[str] = set()
    solved: set[str] = set()
    drops = Counter()
    for rec in attempts:
        i = str(rec.get("id"))
        if i not in items_by_id:
            drops["unknown_id"] += 1
            continue
        attempted.add(i)
        if not is_correct(rec):
            drops["wrong_or_incomplete"] += 1
            continue
        solved.add(i)
        if is_forced_final(rec):
            drops["forced_final"] += 1
            continue
        row = tt.sft_row(items_by_id[i], rec["messages"], str(rec.get("model")), stateful, sci_libs, rec.get("path_index"))
        if not check_row(row)["grounded"]:
            drops["ungrounded_final_answer"] += 1
            continue
        cand = dict(rec)
        cand["row"] = row
        cand["fp"] = tt.messages_fingerprint(rec["messages"])
        if int(rec.get("reasoning_tokens") or 0) > max_total_reasoning:
            drops["reasoning_total"] += 1
            continue
        if turn_reasoning_max(rec) > max_turn_reasoning:
            drops["reasoning_turn"] += 1
            continue
        cand["tokens"] = int(rec.get("completion_tokens") or 0)
        cand["n_errors"] = episode_stats(rec["messages"])["n_errors"]
        per_item[i].append(cand)

    kept: list[tuple[str, dict, dict]] = []
    for i, cands in per_item.items():
        # gold standard: fewest tool calls, then fewest code errors, then fewest tokens
        cands.sort(key=lambda c: (c["tokens"], int(c.get("n_tool_calls") or 0), int(c.get("n_errors") or 0)))
        chosen: list[dict] = []
        for c in cands:
            if len(chosen) >= max_paths:
                break
            if all(tt.fingerprints_differ(c["fp"], o["fp"]) for o in chosen):
                chosen.append(c)
        for k, c in enumerate(chosen, 1):
            row = {key: c["row"].get(key) for key in ROW_KEYS}
            row["path_index"] = k
            kept.append((i, c, row))
    kept.sort(key=lambda x: x[0])
    write_jsonl(out_path, [row for _, _, row in kept])
    write_jsonl(Path(out_path).parent / "kept_attempts.jsonl",
                [{**c, "path_index": k} for k, (_, c, _) in enumerate(kept, 1)])

    all_msgs = [m for _, c, _ in kept for m in c["messages"]]
    stats = episode_stats(all_msgs)
    kept_calls = [int(c.get("n_tool_calls") or 0) for _, c, _ in kept]
    kept_tok = [c["tokens"] for _, c, _ in kept]
    kept_reason = [int(c.get("reasoning_tokens") or 0) for _, c, _ in kept]
    per_template_attempted = Counter(str(items_by_id[i].get("template")) for i in attempted)
    per_template_solved = Counter(str(items_by_id[i].get("template")) for i in solved)
    unsolved = sorted(attempted - solved)
    report = {
        "attempt_files": [str(p) for p in attempt_paths],
        "attempts": len(attempts), "items_attempted": len(attempted), "items_solved": len(solved),
        "unsolved_items": unsolved,
        "per_template": {t: {"items_attempted": per_template_attempted.get(t, 0),
                             "items_solved": per_template_solved.get(t, 0),
                             "pass_rate": round(per_template_solved.get(t, 0) / per_template_attempted[t], 4)
                             if per_template_attempted.get(t) else None}
                         for t in sorted(set(per_template_attempted) | set(per_template_solved))},
        "drops": dict(drops),
        "kept_rows": len(kept), "items_kept": len({i for i, _, _ in kept}),
        "max_paths": max_paths,
        "kept_stats": {
            "mean_tool_calls": round(sum(kept_calls) / len(kept_calls), 3) if kept_calls else 0,
            "mean_errors": round(stats["n_errors"] / len(kept), 3) if kept else 0,
            "mean_tokens": round(sum(kept_tok) / len(kept_tok), 1) if kept_tok else 0,
            "mean_prompt_tokens": round(sum(int(c.get("prompt_tokens") or 0) for _, c, _ in kept) / len(kept), 1) if kept else 0,
            "mean_completion_tokens": round(sum(int(c.get("completion_tokens") or 0) for _, c, _ in kept) / len(kept), 1) if kept else 0,
            "mean_reasoning_tokens": round(sum(kept_reason) / len(kept_reason), 1) if kept_reason else 0,
            "total_reasoning_tokens": sum(kept_reason),
        },
        "kept_per_model": dict(Counter(str(c.get("model")) for _, c, _ in kept)),
        "assistant_turns_with_reasoning": sum(1 for m in all_msgs if m.get("role") == "assistant" and m.get("reasoning")),
        "out": str(out_path),
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------------------------- trace stats / diff report
INSPECT_MARKERS = ("head(", "tail(", ".dtypes", ".shape", ".columns", "describe(", ".info(", "nunique(", "unique(",
                   "isna(", "isnull(", ".keys(")
COMPUTE_MARKERS = ("mean(", "sum(", "std(", "var(", "groupby(", "agg(", "corr(", "cov(", "value_counts(", "idxmax(",
                   "idxmin(", "argmax(", "argmin(", "quantile(", "count(", "min(", "max(", "rolling(", "resample(",
                   "cumsum(", ".diff(", ".shift(", "merge(", "apply(", "abs(", "round(", "clip(", "rank(")


def tool_codes(messages: list[dict]) -> list[str]:
    out = []
    for m in messages or []:
        for tc in m.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"])
            except Exception:  # noqa: BLE001
                continue
            if isinstance(args, dict) and isinstance(args.get("code"), str):
                out.append(args["code"])
    return out


def first_call_inspects_only(messages: list[dict]) -> bool:
    """Heuristic: the first run_python call only inspects the data (head/dtypes/shape/columns/...) and computes
    nothing (no mean/sum/groupby/... marker)."""
    codes = tool_codes(messages)
    if not codes:
        return False
    c = codes[0]
    return any(k in c for k in INSPECT_MARKERS) and not any(k in c for k in COMPUTE_MARKERS)


def episode_view(messages: list[dict], rec: dict | None = None, max_turns: int = 16) -> dict:
    """One episode -> the stats the data-diff report needs. `rec` (a teacher attempt) supplies exact
    reasoning_tokens; otherwise the saved `reasoning` fields are estimated at chars/3.5."""
    st = episode_stats(messages)
    assistants = [m for m in messages if m.get("role") == "assistant"]
    n_turns = max(1, len(assistants))
    reasoning_turns = sum(1 for m in assistants if m.get("reasoning"))
    reasoning_chars = sum(len(m.get("reasoning") or "") for m in assistants)
    rt = rec.get("reasoning_tokens") if rec else None
    reasoning_tokens = int(rt) if rt is not None else (round(reasoning_chars / 3.5) if reasoning_chars else 0)
    final = next((m for m in reversed(messages) if m.get("role") == "assistant"), {})
    forced = any(m.get("role") == "user" and m.get("content") == prompts.FORCE_FINAL_MESSAGE for m in (messages or [])[1:])
    return {
        "n_tool_calls": st["n_tool_calls"], "n_errors": st["n_errors"],
        "n_turns": len(assistants), "reasoning_turns": reasoning_turns, "reasoning_tokens": reasoning_tokens,
        "reasoning_present": bool(reasoning_turns or reasoning_tokens),
        "reasoning_tokens_per_turn": reasoning_tokens / n_turns,
        "final_answer_chars": len(final.get("content") or ""),
        "visible_content_tokens": round(sum(len(m.get("content") or "") for m in assistants) / 3.5),
        "first_call_inspects_only": first_call_inspects_only(messages),
        "hit_turn_limit": bool(forced or st["n_tool_calls"] >= max_turns),
        "forced_final": forced,
        "prompt_tokens": int((rec or {}).get("prompt_tokens") or 0),
        "completion_tokens": int((rec or {}).get("completion_tokens") or 0),
        "objective": (rec or {}).get("objective"),
    }


def _p90(vals: list[float]) -> float:
    v = sorted(vals)
    return round(v[min(len(v) - 1, round(0.9 * (len(v) - 1)))], 2) if v else 0.0


def trace_stats(episodes: list[dict], source: str, accuracy: dict | None = None) -> dict:
    """Aggregate episode_view dicts into the per-source stats block of the diff report."""
    n = len(episodes)
    calls = [e["n_tool_calls"] for e in episodes]
    errors = [e["n_errors"] for e in episodes]
    rpt = [e["reasoning_tokens_per_turn"] for e in episodes]
    return {
        "source": source, "n_traces": n,
        "reasoning_present": any(e["reasoning_present"] for e in episodes),
        "reasoning_turn_share": round(sum(1 for e in episodes if e["reasoning_turns"]) / n, 4) if n else 0,
        "mean_reasoning_tokens_per_turn": round(sum(rpt) / n, 1) if n else 0,
        "p90_reasoning_tokens_per_turn": _p90(rpt),
        "mean_tool_calls": round(sum(calls) / n, 3) if n else 0,
        "mean_errors_per_trace": round(sum(errors) / n, 3) if n else 0,
        "code_error_rate": round(sum(errors) / sum(calls), 4) if sum(calls) else 0,
        "mean_final_answer_chars": round(sum(e["final_answer_chars"] for e in episodes) / n, 1) if n else 0,
        "mean_visible_content_tokens": round(sum(e["visible_content_tokens"] for e in episodes) / n, 1) if n else 0,
        "pct_first_call_inspects_only": round(100 * sum(1 for e in episodes if e["first_call_inspects_only"]) / n, 1) if n else 0,
        "pct_hit_turn_limit": round(100 * sum(1 for e in episodes if e["hit_turn_limit"]) / n, 1) if n else 0,
        "accuracy_per_template": accuracy or {},
    }


def accuracy_per_template(attempts: list[dict]) -> dict:
    """items_solved / items_attempted per template from teacher attempts (any correct attempt solves the item)."""
    att: dict[str, set[str]] = defaultdict(set)
    sol: dict[str, set[str]] = defaultdict(set)
    for rec in attempts:
        i, t = str(rec.get("id")), str(rec.get("template"))
        att[t].add(i)
        if is_correct(rec):
            sol[t].add(i)
    return {t: {"attempted": len(att[t]), "solved": len(sol[t]), "rate": round(len(sol[t]) / len(att[t]), 4)}
            for t in sorted(att)}


def _truncate(s: str, limit: int) -> str:
    return s if len(s) <= limit else s[:limit] + f"... [{len(s) - limit} chars truncated]"


def _example_block(title: str, messages: list[dict], rec: dict | None, max_chars: int = 900) -> list[str]:
    lines = [f"#### {title}", ""]
    for m in messages:
        if m.get("role") == "assistant":
            tc = m.get("tool_calls") or []
            if m.get("reasoning"):
                lines.append(f"- assistant reasoning ({len(m['reasoning'])} chars): `{_truncate(m['reasoning'], 200)}`")
            if m.get("content"):
                lines.append(f"- assistant: `{_truncate(m['content'], 300)}`")
            for c in tc:
                try:
                    code = json.loads(c["function"]["arguments"]).get("code", "")
                except Exception:  # noqa: BLE001
                    code = c["function"]["arguments"]
                lines.append(f"- run_python ({len(code)} chars):")
                lines += ["```", _truncate(code, max_chars), "```"]
        elif m.get("role") == "tool":
            lines.append(f"- tool: `{_truncate(str(m.get('content')), 300)}`")
        elif m.get("role") == "user" and m is not (messages[1] if len(messages) > 1 else None):
            lines.append(f"- user: `{_truncate(str(m.get('content')), 200)}`")
    if rec is not None:
        lines.append(f"- graded objective: {rec.get('objective')}, tool calls: {rec.get('n_tool_calls')}, "
                     f"errors: {episode_stats(messages)['n_errors']}, tokens: {rec.get('prompt_tokens')}+{rec.get('completion_tokens')}, "
                     f"reasoning tokens: {rec.get('reasoning_tokens')}")
    return lines


def diff_report(old_mix: Path, old_attempts: list[Path], new_attempts: list[Path], kept: Path, kept_attempts: Path,
                out: Path, max_turns: int = 16, n_examples: int = 3) -> dict:
    """runs/data_diff.md: per-source trace stats (old DSV4.1-Flash / old C / GLM / DSV4-Pro / kept set), per-template
    pass rates, unsolved items, old-vs-new comparison on shared items, side-by-side examples and safety flags."""
    old_rows = read_jsonl(old_mix)
    old_by_src: dict[str, list[dict]] = defaultdict(list)
    for r in old_rows:
        gw = str(r.get("generated_with") or "")
        if gw.startswith(GENERAL_SKILLS_PREFIXES):
            continue
        old_by_src[gw].append(r)
    old_att = [rec for p in old_attempts for rec in read_jsonl(p)]
    new_att = [rec for p in new_attempts for rec in read_jsonl(p)]
    glm_att = [r for r in new_att if "GLM" in str(r.get("model"))]
    dsv4_att = [r for r in new_att if "V4-Pro" in str(r.get("model"))]
    kept_rows = read_jsonl(kept)
    kept_att = read_jsonl(kept_attempts)

    def rows_to_episodes(rows):
        return [episode_view(r["prompt"], None, max_turns) for r in rows]

    def attempts_to_episodes(atts):
        return [episode_view(r["messages"], r, max_turns) for r in atts if r.get("messages")]

    sources: dict[str, dict] = {}
    for gw, rows in sorted(old_by_src.items()):
        label = "old C (self-distill)" if gw == "C" else f"old {gw}"
        sources[label] = trace_stats(rows_to_episodes(rows), label)
    sources["GLM-5.3-Flash (new, all samples)"] = trace_stats(attempts_to_episodes(glm_att), "GLM-5.3-Flash (new, all samples)",
                                                             accuracy_per_template(glm_att))
    sources["DeepSeek-V4-Pro-0813 (new, all samples)"] = trace_stats(attempts_to_episodes(dsv4_att), "DeepSeek-V4-Pro-0813 (new, all samples)",
                                                                    accuracy_per_template(dsv4_att))
    sources["kept set (gold standard)"] = trace_stats(attempts_to_episodes(kept_att), "kept set (gold standard)",
                                                      accuracy_per_template(kept_att))
    # old-source accuracy per template from the old teacher attempts (old mix rows are correct-only by construction)
    if old_att:
        acc = accuracy_per_template(old_att)
        for label in sources:
            if label.startswith("old ") and label != "old C (self-distill)":
                sources[label]["accuracy_per_template"] = acc

    # old vs new on shared items
    old_kept_ids = {str(r["id"]) for r in old_rows if not str(r.get("generated_with") or "").startswith(GENERAL_SKILLS_PREFIXES)}
    shared = old_kept_ids & {str(r["id"]) for r in kept_rows}
    old_shared = [episode_view(r["prompt"], None, max_turns) for r in old_rows
                  if str(r["id"]) in shared and not str(r.get("generated_with") or "").startswith(GENERAL_SKILLS_PREFIXES)]
    new_shared = [episode_view(r["messages"], r, max_turns) for r in kept_att if str(r["id"]) in shared]
    shared_cmp = {
        "items_with_both": len(shared),
        "old": trace_stats(old_shared, "old (shared items)") if old_shared else {},
        "new": trace_stats(new_shared, "new kept (shared items)") if new_shared else {},
    }

    # unsolved items + per-template GLM pass rate
    glm_unsolved = sorted({str(r["id"]) for r in glm_att} - {str(r["id"]) for r in glm_att if is_correct(r)})
    glm_pass = accuracy_per_template(glm_att)

    # safety flags on the kept set: unfixed code error (last tool result still an error) / ungrounded final answer
    flags = []
    kept_by_id = {str(r["id"]): r for r in kept_rows}
    for rec in kept_att:
        row = kept_by_id.get(str(rec.get("id")))
        msgs = rec.get("messages") or []
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if tool_msgs and str(tool_msgs[-1].get("content", "")).startswith("Error:"):
            flags.append({"id": rec.get("id"), "flag": "unfixed_code_error_last_call"})
        if row is not None and not check_row(row)["grounded"]:
            flags.append({"id": rec.get("id"), "flag": "ungrounded_final_answer"})

    # 3 side-by-side examples: items with both an old and a new kept trace
    examples = []
    old_by_id = {str(r["id"]): r for r in old_rows if not str(r.get("generated_with") or "").startswith(GENERAL_SKILLS_PREFIXES)}
    new_by_id: dict[str, dict] = {}
    for rec in kept_att:
        new_by_id.setdefault(str(rec["id"]), rec)
    cand = sorted(shared)[:50]
    for i in cand:
        if len(examples) >= n_examples:
            break
        if i in old_by_id and i in new_by_id:
            examples.append((i, old_by_id[i], new_by_id[i]))

    lines = ["# Data diff report — efficient-style teacher traces", "",
             f"Old traces: `{old_mix}` (rows with `generated_with` = teacher or C). New traces: GLM-5.3-Flash (Nebius, "
             "3 samples/item) and DeepSeek-V4-Pro-0813 (Baseten, 1 sample/item), t16libs settings. Kept set: "
             f"`{kept}` (correct + grounded, fewest tool calls / errors / tokens, up to 2 distinct per item).", "",
             "Visible-content and reasoning tokens are estimated at chars/3.5 when only the saved text is available; "
             "attempts carry exact API `reasoning_tokens`.", "",
             "## Per-source trace stats", "",
             "| source | traces | reasoning | mean reas. tok/turn | p90 reas. tok/turn | mean tool calls | errors/trace | code-error rate | final-answer chars | visible content tok | % first call inspects only | % hit turn limit |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, s in sources.items():
        lines.append(f"| {label} | {s['n_traces']} | {'yes' if s['reasoning_present'] else 'no'} | "
                     f"{s['mean_reasoning_tokens_per_turn']} | {s['p90_reasoning_tokens_per_turn']} | {s['mean_tool_calls']} | "
                     f"{s['mean_errors_per_trace']} | {s['code_error_rate']} | {s['mean_final_answer_chars']} | "
                     f"{s['mean_visible_content_tokens']} | {s['pct_first_call_inspects_only']}% | {s['pct_hit_turn_limit']}% |")
    lines += ["", "## Old vs new on items that have both", "",
              f"Items with an old and a new kept trace: {shared_cmp['items_with_both']}", ""]
    if shared_cmp["old"] and shared_cmp["new"]:
        o, nw = shared_cmp["old"], shared_cmp["new"]
        lines += ["| metric | old (shared) | new kept (shared) |", "|---|---|---|",
                  f"| mean tool calls | {o['mean_tool_calls']} | {nw['mean_tool_calls']} |",
                  f"| code-error rate | {o['code_error_rate']} | {nw['code_error_rate']} |",
                  f"| % first call inspects only | {o['pct_first_call_inspects_only']}% | {nw['pct_first_call_inspects_only']}% |",
                  f"| % hit turn limit | {o['pct_hit_turn_limit']}% | {nw['pct_hit_turn_limit']}% |",
                  f"| mean visible content tokens | {o['mean_visible_content_tokens']} | {nw['mean_visible_content_tokens']} |"]
    lines += ["", "## Per-template pass rate (GLM-5.3-Flash, 3 samples/item)", "",
              "| template | items attempted | items solved | pass rate |", "|---|---|---|---|"]
    for t, v in sorted(glm_pass.items()):
        lines.append(f"| {t} | {v['attempted']} | {v['solved']} | {v['rate']} |")
    lines += ["", f"Items no teacher solved (GLM, 0 of 3 correct): {len(glm_unsolved)}", ""]
    if glm_unsolved:
        lines.append("`" + "`, `".join(glm_unsolved[:200]) + "`" + (" ..." if len(glm_unsolved) > 200 else ""))
    lines += ["", f"## Safety flags on the kept set: {len(flags)}", ""]
    for f in flags[:50]:
        lines.append(f"- {f['id']}: {f['flag']}")
    lines += ["", f"## {len(examples)} side-by-side examples (old vs new, truncated)", ""]
    for i, old_row, new_rec in examples:
        lines += [f"### {i}", ""]
        lines += _example_block("old trace", old_row["prompt"], None)
        lines += ["", "--- new trace ---", ""]
        lines += _example_block("new trace", new_rec["messages"], new_rec)
        lines += [""]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return {"out": str(out), "sources": {k: {kk: vv for kk, vv in v.items() if kk != "accuracy_per_template"} for k, v in sources.items()},
            "shared_items": len(shared), "flags": flags, "examples": [e[0] for e in examples]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-items")
    b.add_argument("--out", default=str(ROOT / "data" / "glm_traces"))
    b.add_argument("--final-mix", default=str(ROOT / DEFAULT_FINAL_MIX))
    b.add_argument("--selfteach2-items", default=str(ROOT / DEFAULT_SELFTEACH2_ITEMS))
    b.add_argument("--max-total", type=int, default=5000, help="cap for (a)+(b); (a) is sampled stratified by template to fit")
    b.add_argument("--seed", type=int, default=0)
    sb = sub.add_parser("subsample")
    sb.add_argument("--items-dir", default=str(ROOT / "data" / "glm_traces" / "items"))
    sb.add_argument("--out", default=str(ROOT / "data" / "glm_traces" / "items_sample"))
    sb.add_argument("--fraction", type=float, required=True, help="share of each template kept, per group")
    sb.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("prepare-selfteach2")
    p.add_argument("--out", default=str(ROOT / "data" / "glm_traces" / "selfteach2_root"))
    p.add_argument("--shards", default=str(ROOT / DEFAULT_SELFTEACH2_SHARDS))
    p.add_argument("--items", default=str(ROOT / DEFAULT_SELFTEACH2_ITEMS))
    s = sub.add_parser("select")
    s.add_argument("--attempts", nargs="+", required=True, help="teacher_attempts.jsonl files")
    s.add_argument("--items", nargs="+", required=True, help="items jsonl files (one per run group)")
    s.add_argument("--out", default=str(ROOT / "data" / "glm_traces" / "sft_traces.jsonl"))
    s.add_argument("--report", default=str(ROOT / "data" / "glm_traces" / "selection_report.json"))
    s.add_argument("--max-paths", type=int, default=2)
    s.add_argument("--stateless", action="store_true", help="traces were generated without the stateful sandbox")
    s.add_argument("--no-sci-libs", action="store_true", help="traces were generated without the sci-libs tool description")
    d = sub.add_parser("diff-report")
    d.add_argument("--old-mix", default=str(ROOT / DEFAULT_FINAL_MIX))
    d.add_argument("--old-attempts", nargs="*", default=[str(ROOT / p) for p in (
        "data/sensorbench/teacher_attempts.jsonl", "data/sensorbench_v2/teacher_out/teacher_attempts.jsonl",
        "data/sensorbench_v3/teacher_out/teacher_attempts.jsonl", "data/real_items/teacher_out/teacher_attempts.jsonl")])
    d.add_argument("--new-attempts", nargs="+", required=True, help="teacher_attempts.jsonl of the GLM and DeepSeek-V4-Pro runs")
    d.add_argument("--kept", default=str(ROOT / "data" / "glm_traces" / "sft_traces.jsonl"))
    d.add_argument("--kept-attempts", default=str(ROOT / "data" / "glm_traces" / "kept_attempts.jsonl"))
    d.add_argument("--out", default=str(ROOT.parent / "runs" / "data_diff.md"))
    d.add_argument("--max-turns", type=int, default=16)
    d.add_argument("--examples", type=int, default=3)
    args = ap.parse_args(argv)
    if args.cmd == "subsample":
        res = subsample(Path(args.items_dir), Path(args.out), args.fraction, args.seed)
    elif args.cmd == "build-items":
        res = build_items(Path(args.out), Path(args.final_mix), Path(args.selfteach2_items), args.max_total, args.seed)
    elif args.cmd == "prepare-selfteach2":
        res = prepare_selfteach2(Path(args.out), Path(args.shards), Path(args.items))
    elif args.cmd == "diff-report":
        res = diff_report(Path(args.old_mix), [Path(p) for p in args.old_attempts], [Path(p) for p in args.new_attempts],
                          Path(args.kept), Path(args.kept_attempts), Path(args.out), args.max_turns, args.examples)
    else:
        res = select([Path(p) for p in args.attempts], [Path(p) for p in args.items], Path(args.out), Path(args.report),
                     max_paths=args.max_paths, stateful=not args.stateless, sci_libs=not args.no_sci_libs)
    printable = {k: v for k, v in res.items() if k != "per_template"} if args.cmd == "select" else res
    print(json.dumps(printable, indent=1))
    return res


if __name__ == "__main__":
    main()
