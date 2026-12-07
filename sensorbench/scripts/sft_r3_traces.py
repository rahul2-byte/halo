"""SFT r3 teacher traces: Qwen3.8-27B (thinking on) on the r3 training items, through the eval harness.

    python -m sensorbench.scripts.sft_r3_traces smoke [--print-only]   # 20 items; writes runs/sft_r3/api_config.json
    python -m sensorbench.scripts.sft_r3_traces run                    # full pass (seed 0), then weighted pass (seed 1)
    python -m sensorbench.scripts.sft_r3_traces filter                 # data/sft_r3/traces_qwen38.jsonl + filter_report.json
    python -m sensorbench.scripts.sft_r3_traces stats                  # runs/sft_r3_traces.md + runs/sft_r3/stats.json

Episodes come from compare_models (the eval's agent loop) with --keep-reasoning, so assistant messages carry
`reasoning`. Every spend is capped in the new ledger runs/sft_r3/api_ledger.jsonl (global cap CAP_USD).
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private
WHITE = ROOT.parent  # runs/ sits beside halo-private
sys.path.insert(0, str(ROOT))

from sensorbench.eval import run_hard_api  # noqa: E402
from sensorbench.eval.run_eval import forbidden_train_templates  # noqa: E402
from sensorbench.scripts import compare_models, teacher_traces  # noqa: E402

MODEL = "qwen38_27b"
TEACHER = "Qwen/Qwen3.8-27B"
# The user's hard cap is $12. compare_models' Budget reserves nothing for in-flight requests, so up to `concurrency`
# requests can finish past the check (about $0.03 each at 8,192 completion tokens); a $0.50 margin keeps the total under $12.
CAP_USD = 11.5
CHECK_TOKENS = ("assert", "isclose", "allclose")
INSPECT_MARKERS = ("head(", "info(", "columns", "dtypes", "describe(")
INSPECT_CALLS = frozenset({"print", "head", "tail", "info", "describe", "read_csv", "read_excel", "read_parquet",
                           "listdir", "len", "isna", "sum", "unique", "nunique"})
DROP_REASONS = ("incorrect", "forced_final", "no_reasoning", "resent_failing_code", "errors_gt1",
                "no_approach_change", "no_verification")
TEMPLATE_YIELD_FLAG = 0.5

DATA = ROOT / "data" / "sft_r3"
ITEMS = DATA / "items"
TRAIN = ITEMS / "train.jsonl"
WEIGHTED_TEMPLATES = DATA / "weighted_templates.json"
ALL_IDS = DATA / "all_ids.txt"
WEIGHTED_IDS = DATA / "weighted_ids.txt"
TRACES = DATA / "traces_qwen38.jsonl"
FILTER_REPORT = DATA / "filter_report.json"
RUNS = WHITE / "runs" / "sft_r3"
API_CONFIG = RUNS / "api_config.json"
W1_CONFIG = RUNS / "api_w1_config.json"
OUT_ROOT = RUNS / "api"
OUT_W1 = RUNS / "api_w1"
LEDGER = RUNS / "api_ledger.jsonl"
STATS_JSON = RUNS / "stats.json"
STATS_MD = WHITE / "runs" / "sft_r3_traces.md"
Q35_ROWS = ROOT / "data" / "final_mix" / "q35" / "sft_final_t16_q35v3.jsonl"
QWEN_EVAL = WHITE / "runs" / "eval_hard_v1" / "api" / MODEL / "trajectories.jsonl"
RL_C1 = WHITE / "runs" / "eval_hard_v1" / "modal" / "rl_c1" / "merged_trajectories.jsonl"

KEEP_MSG_KEYS = {"system": ("role", "content"), "user": ("role", "content"),
                 "assistant": ("role", "content", "tool_calls", "reasoning"),
                 "tool": ("role", "tool_call_id", "name", "content")}


# --------------------------------------------------------------------------------------------------------------
# cap logic (pure; unit-tested in sensorbench/tests/test_sft_r3_traces.py)
# --------------------------------------------------------------------------------------------------------------
def cap_fits(spent_usd: float, projected_usd: float, cap_usd: float = CAP_USD) -> bool:
    """True when the spend already in the ledger plus the projected remaining spend stays within the cap."""
    return spent_usd + projected_usd <= cap_usd + 1e-9


def full_run_projection(smoke: dict) -> float:
    """USD still to spend on a full run: the smoke projection (covers all episodes) minus what the smoke already spent."""
    return max(0.0, smoke["projected_usd"] - smoke["usd_spent"])


def weighted_pass_headroom(spent_usd: float, cap_usd: float = CAP_USD) -> float:
    """The weighted pass may spend at most this much more (rounded down to 4 decimals)."""
    return max(0.0, math.floor((cap_usd - spent_usd) * 10000) / 10000)


PARTIAL_PASS_SHARE = 0.85  # the second pass may use this share of the headroom (the rest is the in-flight margin)


def within_budget(items: list[dict], templates: set[str], usd_per_episode: float, budget_usd: float) -> list[str]:
    """Ids of the weighted items for a second sample, interleaved across templates so each gets some, within budget_usd."""
    per_template: dict[str, list[str]] = defaultdict(list)
    for it in items:
        if it.get("template") in templates:
            per_template[it["template"]].append(it["id"])
    lanes = [per_template[t] for t in sorted(per_template)]
    out: list[str] = []
    for i in range(max((len(x) for x in lanes), default=0)):
        for lane in lanes:
            if i < len(lane):
                out.append(lane[i])
    n = int(budget_usd // usd_per_episode) if usd_per_episode > 0 else 0
    return out[:max(0, n)]


def is_pass_complete(records: list[dict], n_items: int, budget_hit: bool, seed: int = 0) -> bool:
    """A pass finished when it hit no budget and every item has a non-failed episode for its seed."""
    if budget_hit:
        return False
    done = {r["id"] for r in records if r.get("seed", seed) == seed and not r.get("failure")}
    return len(done) >= n_items


# --------------------------------------------------------------------------------------------------------------
# config and argv (the eval's own argv_for, plus --keep-reasoning)
# --------------------------------------------------------------------------------------------------------------
def load_eval_config() -> dict:
    return json.loads(run_hard_api.CONFIG.read_text())


def build_config(eval_cfg: dict, *, seeds: str, ids_file: Path, out_root: Path, max_usd: float = CAP_USD) -> dict:
    """The eval config's qwen38_27b entry on the r3 items, in its own ledger, with one model whose cap is max_usd."""
    cfg = copy.deepcopy(eval_cfg)
    cfg["run"].update(items=str(TRAIN), data_root=str(ITEMS), ids_file=str(ids_file), out_root=str(out_root),
                      ledger=str(LEDGER), seeds=seeds, api_global_cap_usd=CAP_USD, keep_reasoning=True)
    # Limits measured from Nebius response headers (2026-12-07): x-ratelimit-limit-requests 1000, limit-tokens 1,000,000.
    # Pacing at rate_frac 0.75 of those, not of the eval config's assumed 600 / 400k.
    model = {**eval_cfg["models"][MODEL], "max_usd": max_usd, "keep_reasoning": True,
             "rpm_limit": 1000, "tpm_limit": 1_000_000, "concurrency": 8}
    cfg["models"] = {MODEL: model}
    return cfg


def compare_argv(cfg: dict, smoke: bool) -> list[str]:
    args = run_hard_api.argv_for(cfg, MODEL, smoke)  # --keep-reasoning comes from the model entry
    return args


# --------------------------------------------------------------------------------------------------------------
# filesystem steps
# --------------------------------------------------------------------------------------------------------------
def require_items() -> list[dict]:
    missing = [p for p in (TRAIN, ITEMS / "files" / "train") if not p.exists()]
    if missing:
        raise SystemExit(f"sft_r3 items missing: {[str(p) for p in missing]} (the item build writes data/sft_r3/items)")
    rows = compare_models.read_jsonl(TRAIN)
    heldout = heldout_set()
    bad = sorted({str(r.get("template")) for r in rows if is_heldout(r.get("template"), heldout)})
    if bad:
        raise SystemExit(f"HELDOUT TEMPLATE IN TRAIN ITEMS, refusing to spend: {bad}")
    return rows


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in ids))


def weighted_template_set(obj) -> set[str]:
    """weighted_templates.json: a list of template ids, or a {template: weight} map (weight > 0 selects it)."""
    if isinstance(obj, list):
        return {str(t) for t in obj}
    if isinstance(obj, dict) and "weighted_trained" in obj:  # the builder's file: trained templates only
        return {str(t) for t in obj["weighted_trained"]}
    if isinstance(obj, dict):
        return {k for k, v in obj.items() if float(v) > 0}
    raise SystemExit(f"{WEIGHTED_TEMPLATES}: expected a list or a {{template: weight}} object")


def cmd_smoke(print_only: bool) -> int:
    items = require_items()
    write_ids(ALL_IDS, [it["id"] for it in items])
    cfg = build_config(load_eval_config(), seeds="0", ids_file=ALL_IDS, out_root=OUT_ROOT)
    write_json(API_CONFIG, cfg)
    argv = compare_argv(cfg, smoke=True)
    print("compare_models " + shlex.join(argv), flush=True)
    if not print_only:
        compare_models.main(argv)
    return 0


def cmd_run() -> int:
    items = require_items()
    smoke_path = OUT_ROOT / MODEL / "smoke.json"
    if not smoke_path.exists():
        raise SystemExit(f"RUN REFUSED: no {smoke_path}; run the smoke first")
    smoke = json.loads(smoke_path.read_text())
    spent, need = compare_models.ledger_total(LEDGER), full_run_projection(smoke)
    if not cap_fits(spent, need):
        raise SystemExit(f"RUN REFUSED: ledger spend ${spent:.2f} + projected remaining ${need:.2f} > cap ${CAP_USD:.2f}")
    write_ids(ALL_IDS, [it["id"] for it in items])
    cfg = build_config(load_eval_config(), seeds="0", ids_file=ALL_IDS, out_root=OUT_ROOT)
    write_json(API_CONFIG, cfg)
    compare_models.main(compare_argv(cfg, smoke=False))
    return run_weighted_pass(items)


def run_weighted_pass(items: list[dict]) -> int:
    """Seed 1 on the weighted templates, only if pass 1 finished and the projected cost fits the remaining cap."""
    records = compare_models.read_jsonl(OUT_ROOT / MODEL / "records.jsonl")
    result_path = OUT_ROOT / MODEL / "result.json"
    budget_hit = json.loads(result_path.read_text())["budget"]["budget_hit"] if result_path.exists() else True
    spent = compare_models.ledger_total(LEDGER)
    if not is_pass_complete(records, len(items), budget_hit) or spent >= CAP_USD - 1e-9:
        print(f"[sft_r3] weighted pass skipped: pass 1 finished={not budget_hit} spend ${spent:.2f}", flush=True)
        return 0
    if not WEIGHTED_TEMPLATES.exists():
        raise SystemExit(f"missing {WEIGHTED_TEMPLATES}")
    templates = weighted_template_set(json.loads(WEIGHTED_TEMPLATES.read_text()))
    ok = [r for r in records if r.get("seed", 0) == 0 and not r.get("failure")]
    usd_per_episode = sum(r.get("usd", 0.0) for r in ok) / len(ok)
    weighted = within_budget(items, templates, usd_per_episode, (CAP_USD - spent) * PARTIAL_PASS_SHARE)
    print(f"[sft_r3] weighted pass: {len(weighted)} of {sum(it.get('template') in templates for it in items)} "
          f"weighted items fit ${(CAP_USD - spent) * PARTIAL_PASS_SHARE:.2f} (measured ${usd_per_episode:.5f}/episode)",
          flush=True)
    if not weighted or not cap_fits(spent, usd_per_episode * len(weighted)):
        print(f"[sft_r3] weighted pass skipped: no weighted items fit headroom ${CAP_USD - spent:.2f}", flush=True)
        return 0
    write_ids(WEIGHTED_IDS, weighted)
    cfg = build_config(load_eval_config(), seeds="1", ids_file=WEIGHTED_IDS, out_root=OUT_W1,
                       max_usd=weighted_pass_headroom(spent))
    write_json(W1_CONFIG, cfg)
    # no smoke gate here: the projection above is the gate; the global cap in compare_models still applies
    compare_models.main(compare_argv(cfg, smoke=False) + ["--no-smoke-gate"])
    return 0


# --------------------------------------------------------------------------------------------------------------
# episode facts (pure)
# --------------------------------------------------------------------------------------------------------------
def norm_code(code: str) -> str:
    return " ".join(code.split())


def call_code(tool_call: dict) -> str:
    try:
        args = json.loads(tool_call["function"]["arguments"])
    except (KeyError, TypeError, ValueError):
        return ""
    code = args.get("code") if isinstance(args, dict) else None
    return code if isinstance(code, str) else ""


def call_names(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"<syntax>"}
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            names.add(f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else "<dynamic>")
    return names


def is_inspect_call(code: str) -> bool:
    """First-call inspection: an inspection marker (head, info, columns, dtypes, describe) and only inspection calls."""
    return any(m in code for m in INSPECT_MARKERS) and call_names(code) <= INSPECT_CALLS


def check_cell_index(calls: list[dict]) -> int | None:
    """The verification call: a later error-free call, after the first error-free computation, that asserts, compares
    (isclose/allclose) or recomputes with a different method (teacher_traces.fingerprints_differ)."""
    first = next((i for i, c in enumerate(calls)
                  if not c["error"] and teacher_traces.code_fingerprint(c["code"])), None)
    if first is None:
        return None
    fp0 = teacher_traces.code_fingerprint(calls[first]["code"])
    for i in range(first + 1, len(calls)):
        c = calls[i]
        if c["error"]:
            continue
        fp = teacher_traces.code_fingerprint(c["code"])
        if any(t in c["code"] for t in CHECK_TOKENS) or (fp and teacher_traces.fingerprints_differ(fp, fp0)):
            return i
    return None


def episode_view(messages: list[dict]) -> dict:
    """Tool calls in order (code, error flag), assistant reasoning texts and the final answer line."""
    results = {m.get("tool_call_id"): str(m.get("content") or "") for m in messages if m.get("role") == "tool"}
    calls, reasoning, final = [], [], ""
    for m in messages:
        if m.get("role") != "assistant":
            continue
        text = m.get("reasoning") or m.get("reasoning_content")
        if text:
            reasoning.append(text)
        for tc in m.get("tool_calls") or []:
            calls.append({"code": call_code(tc), "error": results.get(tc.get("id"), "").startswith("Error:")})
        if not m.get("tool_calls"):
            lines = [ln for ln in str(m.get("content") or "").splitlines() if ln.strip()]
            final = lines[-1] if lines else ""
    return {"calls": calls, "reasoning": reasoning, "final": final}


def is_correct(rec: dict) -> bool:
    return (not rec.get("failure") and bool(rec.get("completed")) and float(rec.get("objective") or 0) >= 1.0
            and int(rec.get("n_tool_calls") or 0) >= 1)


MIN_HELDOUT_SET = 9  # forbidden_train_templates(): 7 held-out v1/v2 ids + 2 opsd real ids; a smaller set means the import failed


def heldout_set() -> set[str]:
    """forbidden_train_templates(), refusing a set that is too small (the generator import failed and the fallback ran)."""
    out = forbidden_train_templates()
    if len(out) < MIN_HELDOUT_SET:
        raise SystemExit(f"held-out set has {len(out)} ids (< {MIN_HELDOUT_SET}): generator import failed")
    return out


def is_heldout(template, heldout: set[str]) -> bool:
    if template is None:
        raise SystemExit("episode or item without a template id")
    return str(template) in heldout or str(template).startswith("opsd.")


def resent_failing_code(calls: list[dict]) -> bool:
    failed: set[str] = set()
    for c in calls:
        key = norm_code(c["code"])
        if key in failed:
            return True
        if c["error"]:
            failed.add(key)
    return False


def episode_verdict(rec: dict) -> tuple[str | None, dict]:
    """The first filter rule (a to g) an episode fails, or None when it survives."""
    view = episode_view(rec.get("messages") or [])
    calls = view["calls"]
    if not is_correct(rec):
        return "incorrect", view
    if rec.get("forced_final"):
        return "forced_final", view
    if not all(m.get("reasoning") for m in rec.get("messages") or [] if m.get("role") == "assistant"):
        return "no_reasoning", view
    if resent_failing_code(calls):
        return "resent_failing_code", view
    errors = [i for i, c in enumerate(calls) if c["error"]]
    if len(errors) > 1:
        return "errors_gt1", view
    if len(errors) == 1:
        i = errors[0]
        if i + 1 >= len(calls) or not teacher_traces.fingerprints_differ(
                teacher_traces.code_fingerprint(calls[i]["code"]),
                teacher_traces.code_fingerprint(calls[i + 1]["code"])):
            return "no_approach_change", view
    direct = not errors and (len(calls) == 1 or (len(calls) == 2 and not is_inspect_call(calls[0]["code"])))
    if not direct and check_cell_index(calls) is None:
        return "no_verification", view
    return None, view


def episode_key(rec: dict, view: dict) -> tuple[int, int, int]:
    return (len(view["calls"]), sum(c["error"] for c in view["calls"]), int(rec.get("completion_tokens") or 0))


def clean_messages(messages: list[dict]) -> list[dict]:
    """Eval messages in the trace shape, with assistant `reasoning` kept (empty or missing reasoning is dropped)."""
    out = []
    for m in messages:
        keys = KEEP_MSG_KEYS.get(m.get("role"), ("role", "content"))
        out.append({k: m[k] for k in keys if m.get(k) is not None and not (k in ("tool_calls", "reasoning") and not m[k])})
    return out


def filter_episodes(episodes: list[dict], items: dict[str, dict], heldout: set[str]) -> tuple[list[dict], dict]:
    """Rules a to i. Returns one trace row per item that has a surviving episode, and the report."""
    drops: Counter = Counter()
    survivors: dict[str, list] = defaultdict(list)
    outside = 0
    for item in items.values():
        if is_heldout(item.get("template"), heldout):
            raise SystemExit(f"held-out template in train items: {item['id']} {item.get('template')}")
    for rec in episodes:
        if is_heldout(rec.get("template"), heldout):
            raise SystemExit(f"held-out template in eval episodes: {rec.get('id')} {rec.get('template')}")
        if rec.get("id") not in items:
            outside += 1
            continue
        reason, view = episode_verdict(rec)
        drops[reason or "kept"] += 1
        if reason is None:
            survivors[rec["id"]].append((episode_key(rec, view), rec))
    rows, per_template = [], defaultdict(lambda: {"items": 0, "rows": 0})
    for item_id, item in items.items():
        per_template[item["template"]]["items"] += 1
        if item_id not in survivors:
            continue
        _, best = min(survivors[item_id], key=lambda s: s[0])
        rows.append(teacher_traces.sft_row(item, clean_messages(best["messages"]), TEACHER,
                                           stateful=True, sci_libs=True))
        per_template[item["template"]]["rows"] += 1
    report = {
        "items": len(items), "episodes": len(episodes), "episodes_not_in_items": outside,
        "drops": {r: drops.get(r, 0) for r in DROP_REASONS}, "kept_episodes": drops.get("kept", 0),
        "rows": len(rows), "items_without_trace": len(items) - len(rows),
        "yield": round(len(rows) / len(items), 4) if items else None,
        "per_template": {t: {**v, "yield": round(v["rows"] / v["items"], 4)} for t, v in sorted(per_template.items())},
    }
    return rows, report


def cmd_filter() -> dict:
    items = {r["id"]: r for r in require_items()}
    episodes, sources = [], {}
    for path in (OUT_ROOT / MODEL / "trajectories.jsonl", OUT_W1 / MODEL / "trajectories.jsonl"):
        if path.exists():
            recs = compare_models.read_jsonl(path)
            sources[str(path)] = len(recs)
            episodes += recs
    if not episodes:
        raise SystemExit("no trajectories to filter: run the smoke/run first")
    rows, report = filter_episodes(episodes, items, heldout_set())
    report["sources"] = sources
    TRACES.parent.mkdir(parents=True, exist_ok=True)
    TRACES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_json(FILTER_REPORT, report)
    print(json.dumps({k: report[k] for k in ("items", "episodes", "kept_episodes", "rows", "yield", "drops")}))
    return report


# --------------------------------------------------------------------------------------------------------------
# stats: the same metrics on our traces and on the reference runs
# --------------------------------------------------------------------------------------------------------------
def episode_metrics(messages: list[dict], correct: bool, reasoning_tokens: int | None) -> dict:
    view = episode_view(messages)
    calls = view["calls"]
    cc = check_cell_index(calls)
    return {
        "correct": correct,
        "has_reasoning": bool(view["reasoning"]),
        "reasoning_chars": sum(len(t) for t in view["reasoning"]),
        "reasoning_tokens": reasoning_tokens,
        "tool_calls": len(calls),
        "errors": sum(c["error"] for c in calls),
        "check_cell": cc is not None,
        "first_inspect": bool(calls) and is_inspect_call(calls[0]["code"]),
        "answer_chars": len(view["final"]),
    }


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 2) if xs else None


def summarize_metrics(ms: list[dict]) -> dict:
    n = len(ms)
    calls = sum(m["tool_calls"] for m in ms)
    rtoks = [m["reasoning_tokens"] for m in ms if m["reasoning_tokens"] is not None]
    rchars = [m["reasoning_chars"] for m in ms if m["has_reasoning"]]
    return {
        "episodes": n,
        "correct_rate": round(sum(m["correct"] for m in ms) / n, 4) if n else None,
        "tool_calls_per_answer": round(calls / n, 3) if n else None,
        "code_error_rate": round(sum(m["errors"] for m in ms) / calls, 4) if calls else None,
        "check_cell_rate": round(sum(m["check_cell"] for m in ms) / n, 4) if n else None,
        "first_call_inspect_rate": round(sum(m["first_inspect"] for m in ms) / n, 4) if n else None,
        "reasoning_chars_mean": _mean(rchars),
        "reasoning_tokens_mean": _mean(rtoks) if rtoks and sum(rtoks) > 0 else None,
        "answer_chars_mean": _mean([m["answer_chars"] for m in ms]),
    }


def stream_rl_c1(path: Path, ids: set[str]) -> dict[str, dict]:
    """rl_c1 episodes on the given ids: seed 0, one per id, read line by line."""
    out: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id") in ids and r.get("seed", 0) == 0 and r["id"] not in out and not r.get("failure"):
                out[r["id"]] = r
    return out


def parity_report(rows: list[dict]) -> dict | None:
    if not rows or not Q35_ROWS.exists():
        return None
    ref = json.loads(Q35_ROWS.open().readline())
    ref_sys = ref["prompt"][0]["content"]
    ref_tools = json.loads(ref["tools"]) if isinstance(ref["tools"], str) else ref["tools"]
    sys_bad = sum(r["prompt"][0]["content"] != ref_sys for r in rows)
    tools_bad = sum(json.dumps(r["tools"], sort_keys=True) != json.dumps(ref_tools, sort_keys=True) for r in rows)
    return {"reference_row_id": ref["id"], "rows_checked": len(rows),
            "system_prompt_equal": sys_bad == 0, "system_mismatch_rows": sys_bad,
            "tools_equal": tools_bad == 0, "tools_mismatch_rows": tools_bad,
            "reference_reasoning_key": "reasoning_content", "our_reasoning_key": "reasoning"}


def render_markdown(stats: dict) -> str:
    def cell(v):
        return "n/a" if v is None else str(v)

    names = list(stats["sources"])
    metrics = ["episodes", "correct_rate", "tool_calls_per_answer", "code_error_rate", "check_cell_rate",
               "first_call_inspect_rate", "reasoning_chars_mean", "reasoning_tokens_mean", "answer_chars_mean"]
    lines = ["# SFT r3 traces: Qwen3.8-27B (thinking on)", "",
             f"Items: {stats['filter']['items']}; kept rows: {stats['filter']['rows']} "
             f"(yield {stats['filter']['yield']}). Spend cap ${CAP_USD:.2f} in runs/sft_r3/api_ledger.jsonl.", "",
             "## Metrics (per episode; the same functions for every column)", "",
             "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for m in metrics:
        lines.append(f"| {m} | " + " | ".join(cell(stats["sources"][n][m]) for n in names) + " |")
    lines += ["", f"Like-for-like: rl_c1 and Qwen3.8 on the same {stats['common_items']} eval-hard-v1 items (seed 0). "
              "The sft_r3 columns are the r3 train items, a different set. Qwen3.8's eval file stores no reasoning text.",
              "", "## Filter drops (episodes)", "", "| reason | episodes |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in stats["filter"]["drops"].items()]
    lines += ["", "## Per-template yield (rows / items; flagged below 50%)", "", "| template | items | rows | yield | flag |",
              "|---|---|---|---|---|"]
    for t, v in stats["filter"]["per_template"].items():
        flag = "LOW" if v["yield"] < TEMPLATE_YIELD_FLAG else ""
        lines.append(f"| {t} | {v['items']} | {v['rows']} | {v['yield']} | {flag} |")
    p = stats["parity"]
    lines += ["", "## Protocol parity with data/final_mix/q35/sft_final_t16_q35v3.jsonl", ""]
    if p is None:
        lines.append("No rows to compare.")
    else:
        lines.append(f"Checked {p['rows_checked']} rows against reference id {p['reference_row_id']}: system prompt "
                     f"equal={p['system_prompt_equal']} (mismatch rows {p['system_mismatch_rows']}), tools equal="
                     f"{p['tools_equal']} (mismatch rows {p['tools_mismatch_rows']}). Reasoning key: ours "
                     f"`{p['our_reasoning_key']}`, reference `{p['reference_reasoning_key']}` (renamed by "
                     "build_sft_mix.to_student at training time).")
    return "\n".join(lines) + "\n"


def cmd_stats() -> dict:
    if not TRACES.exists() or not FILTER_REPORT.exists():
        raise SystemExit("run the filter first")
    traces = compare_models.read_jsonl(TRACES)
    filt = json.loads(FILTER_REPORT.read_text())
    raw = []
    for path in (OUT_ROOT / MODEL / "trajectories.jsonl", OUT_W1 / MODEL / "trajectories.jsonl"):
        raw += [r for r in compare_models.read_jsonl(path) if r.get("messages") and not r.get("failure")]
    qwen = {r["id"]: r for r in compare_models.read_jsonl(QWEN_EVAL)
            if r.get("seed", 0) == 0 and r.get("messages") and not r.get("failure")}
    rl = stream_rl_c1(RL_C1, set(qwen))
    common = sorted(set(qwen) & set(rl))
    sources = {
        "sft_r3 kept traces": summarize_metrics([episode_metrics(r["prompt"], True, None) for r in traces]),
        "sft_r3 all sampled": summarize_metrics([episode_metrics(r["messages"], is_correct(r), r.get("reasoning_tokens"))
                                                 for r in raw]),
        "rl_c1 same items": summarize_metrics([episode_metrics(rl[i]["messages"], is_correct(rl[i]),
                                                               rl[i].get("reasoning_tokens")) for i in common]),
        "Qwen3.8 same items": summarize_metrics([episode_metrics(qwen[i]["messages"], is_correct(qwen[i]),
                                                                 qwen[i].get("reasoning_tokens")) for i in common]),
    }
    stats = {"sources": sources, "common_items": len(common), "filter": filt,
             "parity": parity_report(traces)}
    write_json(STATS_JSON, stats)
    STATS_MD.write_text(render_markdown(stats))
    print(json.dumps({"sources": {k: {m: v[m] for m in ("episodes", "correct_rate", "tool_calls_per_answer")}
                                  for k, v in sources.items()}, "common_items": len(common),
                      "parity": stats["parity"]}))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke").add_argument("--print-only", action="store_true")
    for name in ("run", "weighted", "filter", "stats"):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.cmd == "smoke":
        return cmd_smoke(a.print_only)
    if a.cmd == "run":
        return cmd_run()
    if a.cmd == "weighted":  # second pass alone, after a finished first pass (the cap check is inside run_weighted_pass)
        return run_weighted_pass(require_items())
    if a.cmd == "filter":
        cmd_filter()
        return 0
    cmd_stats()
    return 0


if __name__ == "__main__":
    sys.exit(main())
