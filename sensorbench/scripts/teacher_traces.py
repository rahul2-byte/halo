"""Teacher-trace generator for the SFT warm start (rejection sampling, TRAIN split only).

    uv run --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai python sensorbench/scripts/teacher_traces.py \
        --n 5 --max-requests 40            # tiny pilot

Runs a teacher model on Nebius Token Factory (OpenAI-compatible) through the same episode loop, system prompt, tool
schema, sandbox and grader as the student (sensorbench.env.run_episode). Keeps only correct episodes with >= 1 tool call.
Outputs (under --out, default data/sensorbench/):
  sft_traces.jsonl       accepted traces, Halo SFT format: {"prompt": [messages...], "tools": [schema], ids/meta}
  teacher_attempts.jsonl every attempt (resume skips ids already here, except budget-aborted ones)
  teacher_summary.json   accept rate per template, tokens, estimated cost
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench import prompts, spend_guard  # noqa: E402
from sensorbench.scripts import llm_models  # noqa: E402
from sensorbench.env import grade_final, run_episode, tool_schema  # noqa: E402
from sensorbench.eval.run_eval import add_turn_reminders, forbidden_train_templates  # noqa: E402
from sensorbench.grader import episode_stats, format_ok  # noqa: E402
from sensorbench.sandbox import SandboxInfraError, make_sandbox  # noqa: E402

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# USD per 1M tokens (input, output), from https://tokenfactory.nebius.com/api/public/models_info (2026-12-03)
PRICES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "MiniMaxAI/MiniMax-M3": (0.30, 1.20),
    "zai-org/GLM-5.3": (1.40, 4.40),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "nvidia/Nemotron-3-Ultra-550b-a55b": (1.00, 3.00),
}


SYSTEM_PROMPT_VARIANTS = prompts.PROMPT_VARIANTS


class BudgetExhausted(Exception):
    pass


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def msg_to_dict(msg) -> dict:
    calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
             for tc in (getattr(msg, "tool_calls", None) or [])]
    out = {"content": getattr(msg, "content", None) or "", "tool_calls": calls or None}
    # thinking models return their chain of thought separately (e.g. `reasoning_content`); keep it in its own
    # `reasoning` field so a non-thinking student can ignore it, and a thinking student can learn from it
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning:
        out["reasoning"] = reasoning
    return out


def reasoning_tokens_of(usage) -> int:
    d = getattr(usage, "completion_tokens_details", None)
    return int(getattr(d, "reasoning_tokens", 0) or 0) if d is not None else 0


class Budget:
    """Thread-safe request counter + token usage + USD estimate (hard stops on requests and on --max-usd)."""

    def __init__(self, max_requests: int, max_usd: float | None = None):
        self.max, self.requests, self.prompt_tokens, self.completion_tokens = max_requests, 0, 0, 0
        self.max_usd, self.usd = max_usd, 0.0
        self.lock = threading.Lock()

    def take(self) -> None:
        with self.lock:
            if self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd):
                raise BudgetExhausted()
            self.requests += 1

    def add(self, usage, usd: float = 0.0) -> None:
        with self.lock:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
            self.usd += usd

    @property
    def exhausted(self) -> bool:
        return self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd)


class Router:
    """Primary endpoint plus optional fallback. After `switch_after` consecutive 5xx/429/connection errors on the
    primary, every later request goes to the fallback (permanent for this run)."""

    def __init__(self, primary: tuple, fallback: tuple | None = None, switch_after: int = 3):
        self.eps, self.i, self.fails, self.switch_after, self.lock = [primary] + ([fallback] if fallback else []), 0, 0, switch_after, threading.Lock()

    def active(self) -> tuple:  # (client, provider, model)
        return self.eps[self.i]

    def ok(self) -> None:
        with self.lock:
            self.fails = 0

    def fail(self, ep: tuple) -> bool:
        """Record a failover-worthy error from `ep`; True if the router has just switched."""
        with self.lock:
            if ep is not self.eps[self.i]:
                return False
            self.fails += 1
            if self.fails >= self.switch_after and self.i + 1 < len(self.eps):
                self.i, self.fails = self.i + 1, 0
                print(f"[teacher] FAILOVER -> {self.eps[self.i][1]}:{self.eps[self.i][2]}", flush=True)
                return True
        return False


def failover_worthy(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return status is None or status == 429 or status >= 500


def make_policy(client, args, budget: Budget, seed: int, usage: dict, router: Router | None = None):
    router = router or Router((client, getattr(args, "provider", "nebius"), args.model))

    def policy(messages, tools):
        last = None
        for attempt in range(args.retries + 1):
            budget.take()  # every HTTP request (including retries) counts against the hard cap
            if args.pace > 0:
                time.sleep(args.pace)
            ep = router.active()
            cl, prov, model = ep
            try:
                kw = {"tools": tools} if tools else {}
                resp = cl.chat.completions.create(
                    model=model, messages=messages, **kw, temperature=args.temperature, top_p=args.top_p,
                    max_tokens=args.max_tokens, seed=seed, timeout=args.request_timeout)
                u = getattr(resp, "usage", None)
                tin, tout = getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0
                usd = llm_models.cost_usd(prov, model, tin, tout, llm_models.cached_tokens(u))
                override = getattr(args, "price_in", None), getattr(args, "price_out", None)
                if override[0] is not None and override[1] is not None:
                    usd = (tin * override[0] + tout * override[1]) / 1e6
                budget.add(u, usd)
                usage["prompt"] += tin
                usage["completion"] += tout
                usage["reasoning"] = usage.get("reasoning", 0) + reasoning_tokens_of(u)
                router.ok()
                return msg_to_dict(resp.choices[0].message)
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    raise
                last = exc
                if failover_worthy(exc) and router.fail(ep):
                    continue  # retry immediately on the fallback provider
                time.sleep(min(30, 2.0 * (2 ** attempt)))
        raise last  # type: ignore[misc]
    return policy


# ---- distinct-path fingerprint -------------------------------------------------------------------------------
# Rule: a path's fingerprint is the set of called function/method names (AST, all run_python code of the episode) minus
# boilerplate (I/O, printing, casts, dtype/parsing helpers). Two paths are "meaningfully different" iff their
# fingerprints differ in >= 2 names AND Jaccard similarity < 0.75. A new path is kept only if it differs from EVERY
# already-kept path of the same item.
BOILERPLATE = {
    "read_csv", "print", "float", "int", "str", "round", "len", "abs", "to_datetime", "isinstance", "format", "bool",
    "dropna", "copy", "astype", "to_numeric", "sorted", "list", "dict", "set", "tuple", "range", "enumerate", "zip",
    "head", "tail", "info", "describe", "unique", "nunique", "columns", "isin", "reset_index", "sort_values", "strip",
    "lower", "upper", "split", "join", "append", "items", "keys", "values", "to_string", "to_list", "tolist",
    "item", "loc", "iloc", "type", "repr", "id", "min", "max", "sum", "any", "all", "isna", "notna",
}
MIN_SYMDIFF, MAX_JACCARD = 2, 0.75


def code_fingerprint(code: str) -> frozenset:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return frozenset()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            n = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if n and n not in BOILERPLATE:
                names.add(n)
    return frozenset(names)


def messages_fingerprint(messages: list[dict]) -> frozenset:
    fp: set = set()
    for m in messages or []:
        for tc in m.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"])
            except Exception:  # noqa: BLE001
                continue
            if isinstance(args, dict) and isinstance(args.get("code"), str):
                fp |= code_fingerprint(args["code"])
    return frozenset(fp)


def fingerprints_differ(a: frozenset, b: frozenset) -> bool:
    if len(a ^ b) < MIN_SYMDIFF:
        return False
    union = a | b
    return not union or len(a & b) / len(union) < MAX_JACCARD


def approach_summary(fp: frozenset, limit: int = 8) -> str:
    return ", ".join(sorted(fp)[:limit]) or "the same operations as before"


def hint_text(kept_fps: list[frozenset]) -> str:
    prev = "; ".join(f"({i + 1}) {approach_summary(fp)}" for i, fp in enumerate(kept_fps))
    return ("\n\nSolve it with a genuinely different approach than the earlier solution(s), which used these main "
            f"pandas/numpy/scipy operations: {prev}. Use different functions or a different method (for example "
            "another library, a vectorised vs. explicit loop formulation, or another way to reach the same number), "
            "and still verify your result.")


def sft_row(item: dict, messages: list[dict], model: str, stateful: bool = False, sci_libs: bool = False,
            path_index: int | None = None) -> dict:
    row = {
        "prompt": messages,
        "tools": tool_schema(stateful, sci_libs),
        "id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
        "generated_with": model,
    }
    if path_index is not None:  # only multi-path runs (--paths > 1) add the key, so the single-path row format is unchanged
        row["path_index"] = path_index
    return row


def run_item(item: dict, client, args, budget: Budget, sandbox, idx: int, router: Router | None = None,
             hint: str = "", path_index: int = 1) -> dict:
    usage = {"prompt": 0, "completion": 0, "reasoning": 0}
    rec = {"id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
           "model": args.model, "path_index": path_index, "status": None, "objective": 0.0, "n_tool_calls": 0, "accepted": False, "error": None}
    messages = None
    reminder = bool(getattr(args, "turn_reminder", False))
    force_final = bool(getattr(args, "final_answer_on_limit", False))
    stateful = bool(getattr(args, "stateful_sandbox", False))
    max_turns = args.max_turns
    base_policy = make_policy(client, args, budget, idx + 7919 * (path_index - 1), usage, router)
    teacher_item = {**item, "prompt": item["prompt"] + hint} if hint else item  # hint only for the teacher call

    def policy(messages_, tools):  # the model sees exactly what the env shows: reminder lines in tool messages
        return base_policy(add_turn_reminders(messages_, max_turns, force_final) if reminder else messages_, tools)

    try:
        res = run_episode(policy, teacher_item, sandbox, args.data_root,
                          system_prompt=SYSTEM_PROMPT_VARIANTS[getattr(args, "prompt_variant", "default")],
                          max_turns=max_turns, stateful=stateful, sci_libs=bool(getattr(args, "sci_libs", False)))
        messages, completed, objective, stats = res.messages, res.completed, res.objective, res.stats
        rec["forced_final"] = False
        if force_final and not completed:
            messages = list(messages) + [{"role": "user", "content": prompts.FORCE_FINAL_MESSAGE}]
            reply = base_policy(add_turn_reminders(messages, max_turns, True) if reminder else messages, None)
            amsg = {"role": "assistant", "content": reply.get("content") or ""}
            if reply.get("reasoning"):
                amsg["reasoning"] = reply["reasoning"]
            messages.append(amsg)
            completed, rec["forced_final"] = True, True
            objective = grade_final(messages[-1]["content"], item.get("answer"))
            stats = {**episode_stats(messages), "format_ok": bool(format_ok(messages[-1]["content"]))}
        if reminder:
            messages = add_turn_reminders(messages, max_turns, force_final)
        if hint:  # the student must never see the hint: restore the original question in the saved transcript
            messages = [dict(m) for m in messages]
            assert messages[1]["role"] == "user" and messages[1]["content"] == teacher_item["prompt"]
            messages[1]["content"] = item["prompt"]
        rec["objective"] = float(objective)
        rec["n_tool_calls"] = int(stats.get("n_tool_calls", 0))
        rec["format_ok"] = bool(stats.get("format_ok"))
        rec["completed"] = bool(completed)
        rec["accepted"] = bool(completed and objective >= 1.0 and rec["n_tool_calls"] >= 1)
        rec["status"] = "accepted" if rec["accepted"] else ("wrong" if completed else "incomplete")
    except BudgetExhausted:
        rec["status"] = "budget"
    except SandboxInfraError as exc:
        rec["status"], rec["error"] = "sandbox", str(exc)[:300]
    except Exception as exc:  # noqa: BLE001
        rec["status"], rec["error"] = "api", f"{type(exc).__name__}: {exc}"[:300]
        if getattr(exc, "status_code", None) in (401, 403):
            rec["status"] = "auth"
    rec["prompt_tokens"], rec["completion_tokens"] = usage["prompt"], usage["completion"]
    rec["reasoning_tokens"] = usage.get("reasoning", 0)
    rec["messages"] = messages
    return rec


def read_ids(path: Path) -> set[str]:
    """Ids from a file with one id per line, or a jsonl whose rows have an ``id`` key."""
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            line = str(json.loads(line).get("id", "")).strip()
        if line:
            ids.add(line)
    return ids


def select_items(rows: list[dict], *, offset: int = 0, templates: set[str] | None = None,
                 exclude_ids: set[str] | None = None, n: int | None = None) -> list[dict]:
    """Skip the first ``offset`` rows, keep only ``templates`` (if given), drop ``exclude_ids`` and any held-out
    template, then take at most ``n``. Raises if ``templates`` names a held-out template."""
    banned = forbidden_train_templates()
    if templates and templates & banned:
        raise SystemExit(f"refusing held-out templates for train: {sorted(templates & banned)}")
    out = []
    for it in rows[offset:]:
        if it.get("template") in banned or (templates and it.get("template") not in templates):
            continue
        if exclude_ids and it["id"] in exclude_ids:
            continue
        out.append(it)
    return out[:n] if n is not None else out


def estimate_cost(n_items: int, price: tuple[float, float] | None, prior: dict | None, max_requests: int) -> dict:
    """Up-front estimate. Per-item tokens come from a prior teacher_summary.json if present, else a conservative guess.
    Real spend is bounded by max_requests regardless."""
    att = (prior or {}).get("attempted") or 0
    pt = (prior["prompt_tokens"] / att) if att else 25_000.0
    ct = (prior["completion_tokens"] / att) if att else 2_500.0
    per_item = (pt * price[0] + ct * price[1]) / 1e6 if price else None
    return {"items": n_items, "per_item_prompt_tokens": round(pt), "per_item_completion_tokens": round(ct),
            "per_item_usd": per_item, "est_usd": per_item * n_items if per_item is not None else None,
            "from_prior_summary": bool(att), "max_requests": max_requests}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def summarize(attempts: list[dict], model: str, price: tuple[float, float] | None) -> dict:
    per: dict[str, list[dict]] = defaultdict(list)
    for a in attempts:
        per[str(a.get("template"))].append(a)
    pt = sum(a.get("prompt_tokens", 0) for a in attempts)
    ct = sum(a.get("completion_tokens", 0) for a in attempts)
    acc = sum(1 for a in attempts if a.get("accepted"))
    cost = (pt * price[0] + ct * price[1]) / 1e6 if price else None
    n = len(attempts)
    return {
        "model": model, "attempted": n, "accepted": acc, "accept_rate": acc / n if n else None,
        "per_template": {t: {"attempted": len(v), "accepted": sum(1 for a in v if a.get("accepted")),
                             "accept_rate": sum(1 for a in v if a.get("accepted")) / len(v)} for t, v in sorted(per.items())},
        "status_counts": {s: sum(1 for a in attempts if a.get("status") == s) for s in sorted({a.get("status") for a in attempts})},
        "prompt_tokens": pt, "completion_tokens": ct, "price_per_M_in_out": price,
        "est_cost_usd": cost, "est_cost_per_item_usd": cost / n if cost is not None and n else None,
        "est_cost_per_accepted_usd": cost / acc if cost is not None and acc else None,
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="max number of items to attempt (after offset/filters)")
    ap.add_argument("--split", default="train", choices=["train"], help="train only (teacher traces are never made for eval)")
    ap.add_argument("--offset", type=int, default=0, help="skip the first K items of the train split (2000 = past the sft pool)")
    ap.add_argument("--templates", default="", help="comma-separated template ids: only items of these templates")
    ap.add_argument("--exclude-ids", default=None, help="file of ids to skip (one per line, or a jsonl with an id key)")
    ap.add_argument("--items", default=None, help="prebuilt train jsonl (e.g. the v2 train.jsonl) instead of building v1 here")
    ap.add_argument("--data-root", default=None, help="dir holding files/ for the items (default: --out, or the dir of --items)")
    ap.add_argument("--pool", type=int, default=None, help="v1 build: build this many train items before filtering (default: auto)")
    ap.add_argument("--prompt_variant", choices=sorted(prompts.PROMPT_VARIANTS), default="default")
    ap.add_argument("--turn_reminder", action="store_true", help="append '[tool calls left: N]' to tool results")
    ap.add_argument("--final_answer_on_limit", action="store_true", help="one more tools-disabled reply when the limit is hit")
    ap.add_argument("--sci_libs", action="store_true", help="tool description says scipy/statsmodels/scikit-learn are available (needs --stateful_sandbox)")
    ap.add_argument("--stateful_sandbox", action="store_true", help="persistent python session; records the stateful tool description")
    ap.add_argument("--seed", type=int, default=0, help="train-split build seed")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--provider", choices=sorted(llm_models.PROVIDERS), default="nebius")
    ap.add_argument("--base-url", default=None, help="override the provider's base URL")
    ap.add_argument("--fallback", choices=sorted(llm_models.PROVIDERS), default=None,
                    help="switch to this provider after repeated 5xx/429/connection errors from the primary")
    ap.add_argument("--fallback-model", default=None, help="model name on the fallback provider (default: same as --model)")
    ap.add_argument("--paths", type=int, default=1, help="K attempts per item; attempt k>1 gets a 'solve it differently' hint "
                    "(teacher call only; the saved prompt is the original); only correct AND distinct paths are kept")
    ap.add_argument("--max-usd", type=float, default=None, help="HARD stop once estimated spend reaches this many USD")
    ap.add_argument("--out", default=str(ROOT / "data" / "sensorbench"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-turns", "--max_turns", dest="max_turns", type=int, default=8)
    ap.add_argument("--max-requests", type=int, required=True, help="HARD cap on HTTP requests (incl. retries)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--pace", type=float, default=0.2, help="seconds slept before each request")
    ap.add_argument("--request-timeout", type=float, default=180)
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("--price-in", type=float, default=None, help="override USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="override USD per 1M output tokens")
    args = ap.parse_args(argv)
    sel_templates = {t.strip() for t in args.templates.split(",") if t.strip()}
    if sel_templates & forbidden_train_templates():  # refuse before any key check, build or spend
        sys.exit(f"refusing held-out templates for train: {sorted(sel_templates & forbidden_train_templates())}")
    exclude = read_ids(Path(args.exclude_ids)) if args.exclude_ids else set()

    from openai import OpenAI

    load_env(ROOT / ".env")
    def make_client(provider: str, base_url: str | None = None):
        cfg = llm_models.PROVIDERS[provider]
        k = os.environ.get(cfg["key"])
        if not k:
            sys.exit(f"{cfg['key']} missing (halo-private/.env)")
        hdr = {"Authorization": f"{cfg['auth_scheme']} {k}"} if cfg.get("auth_scheme") else None
        return OpenAI(base_url=base_url or cfg["url"], api_key=k, max_retries=0, default_headers=hdr)

    primary_client = make_client(args.provider, args.base_url)
    fb_ep = None
    if args.fallback:
        fb_ep = (make_client(args.fallback), args.fallback, args.fallback_model or args.model)
    router = Router((primary_client, args.provider, args.model), fb_ep)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.items:
        data_root = Path(args.data_root) if args.data_root else Path(args.items).resolve().parent
        rows = read_jsonl(Path(args.items))
    else:
        from sensorbench.generator.build import build_split  # needs pandas/numpy (pinned oracle stack)
        from sensorbench.generator.templates import TRAIN_TEMPLATES
        data_root = Path(args.data_root) if args.data_root else out
        data_root.mkdir(parents=True, exist_ok=True)
        ratio = -(-len(TRAIN_TEMPLATES) // len(sel_templates)) if sel_templates else 1
        pool = args.pool or (args.offset + (args.n + len(exclude)) * ratio + (len(TRAIN_TEMPLATES) if sel_templates else 0))
        build_split("train", pool, args.seed, data_root)  # deterministic, prefix-stable in n
        rows = read_jsonl(data_root / "train.jsonl")
    args.data_root = str(data_root)
    items = select_items(rows, offset=args.offset, templates=sel_templates or None, exclude_ids=exclude, n=args.n)
    assert all(it.get("split", "train") == "train" for it in items)

    attempts_path, traces_path = out / "teacher_attempts.jsonl", out / "sft_traces.jsonl"
    cnt: dict = defaultdict(int)
    for a in read_jsonl(attempts_path):
        if a.get("status") not in ("budget", "auth"):
            cnt[a["id"]] += 1
    done = {i for i, c in cnt.items() if c >= args.paths}
    todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
    print(f"[teacher] model={args.model} items={len(items)} todo={len(todo)} max_requests={args.max_requests}", flush=True)

    price = (args.price_in, args.price_out) if args.price_in is not None and args.price_out is not None else (PRICES.get(args.model) or llm_models.price_for(args.provider, args.model)[:2])
    prior_path = out / "teacher_summary.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    print(f"[teacher] settings: max_turns={args.max_turns} prompt_variant={args.prompt_variant} turn_reminder={args.turn_reminder} "
          f"final_answer_on_limit={args.final_answer_on_limit} stateful_sandbox={args.stateful_sandbox}", flush=True)
    est = estimate_cost(len(todo), price, prior, args.max_requests)
    print(f"[teacher] ESTIMATE: {json.dumps(est)}", flush=True)
    planned = args.max_usd if args.max_usd is not None else (est["est_usd"] or 0.0) * args.paths
    try:  # refuse the batch if it could push the provider past 80% of its credit
        left = spend_guard.check(args.provider, planned)
    except spend_guard.SpendLimitError as e:
        sys.exit(f"[teacher] SPEND GUARD refused: {e}")
    print(f"[teacher] spend guard ok: planned ${planned:.2f}, ${left:.2f} left before the 80% limit", flush=True)

    client = primary_client
    budget, sandbox = Budget(args.max_requests, args.max_usd), make_sandbox(args.sandbox)
    wlock = threading.Lock()
    new: list[dict] = []

    def work(pair):
        i, it = pair
        kept_fps: list[frozenset] = []
        for k in range(1, args.paths + 1):
            if budget.exhausted:
                return None
            hint = hint_text(kept_fps) if (k > 1 and kept_fps) else ""
            rec = run_item(it, client, args, budget, sandbox, i, router, hint, k)
            if rec["status"] == "budget":
                return None
            fp = messages_fingerprint(rec["messages"]) if rec["accepted"] else frozenset()
            rec["fingerprint"] = sorted(fp)
            rec["distinct"] = bool(rec["accepted"] and all(fingerprints_differ(fp, o) for o in kept_fps))
            if rec["accepted"] and not rec["distinct"]:
                rec["status"] = "duplicate_path"
            rec["accepted"] = rec["distinct"]
            if rec["distinct"]:
                kept_fps.append(fp)
            with wlock:
                new.append(rec)
                with open(attempts_path, "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
                if rec["accepted"]:
                    with open(traces_path, "a") as f:
                        f.write(json.dumps(sft_row(it, rec["messages"], rec["model"], args.stateful_sandbox, getattr(args, "sci_libs", False), k if args.paths > 1 else None), default=str) + "\n")
                print(f"[teacher] {it['id']} path={k} {rec['status']} tool_calls={rec['n_tool_calls']} "
                      f"tok={rec['prompt_tokens']}+{rec['completion_tokens']} req={budget.requests}/{budget.max} usd={budget.usd:.4f}", flush=True)
            if rec["status"] in ("auth",):
                return None
        return kept_fps

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        sandbox.close()

    summary = summarize(read_jsonl(attempts_path), args.model, price)
    summary["this_run"] = {"attempted": len(new), "requests_used": budget.requests, "max_requests": budget.max,
                           "budget_hit": budget.exhausted,
                           "usd_estimated": round(budget.usd, 5), "max_usd": args.max_usd, "paths": args.paths}
    (out / "teacher_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
