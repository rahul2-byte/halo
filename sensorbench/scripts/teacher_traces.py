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

from sensorbench import prompts  # noqa: E402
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
    return {"content": getattr(msg, "content", None) or "", "tool_calls": calls or None}


class Budget:
    """Thread-safe request counter + token usage."""

    def __init__(self, max_requests: int):
        self.max, self.requests, self.prompt_tokens, self.completion_tokens = max_requests, 0, 0, 0
        self.lock = threading.Lock()

    def take(self) -> None:
        with self.lock:
            if self.requests >= self.max:
                raise BudgetExhausted()
            self.requests += 1

    def add(self, usage) -> None:
        with self.lock:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0


def make_policy(client, args, budget: Budget, seed: int, usage: dict):
    def policy(messages, tools):
        last = None
        for attempt in range(args.retries + 1):
            budget.take()  # every HTTP request (including retries) counts against the hard cap
            if args.pace > 0:
                time.sleep(args.pace)
            try:
                kw = {"tools": tools} if tools else {}
                resp = client.chat.completions.create(
                    model=args.model, messages=messages, **kw, temperature=args.temperature, top_p=args.top_p,
                    max_tokens=args.max_tokens, seed=seed, timeout=args.request_timeout)
                u = getattr(resp, "usage", None)
                budget.add(u)
                usage["prompt"] += getattr(u, "prompt_tokens", 0) or 0
                usage["completion"] += getattr(u, "completion_tokens", 0) or 0
                return msg_to_dict(resp.choices[0].message)
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    raise
                last = exc
                time.sleep(min(30, 2.0 * (2 ** attempt)))
        raise last  # type: ignore[misc]
    return policy


def sft_row(item: dict, messages: list[dict], model: str, stateful: bool = False, sci_libs: bool = False) -> dict:
    return {
        "prompt": messages,
        "tools": tool_schema(stateful, sci_libs),
        "id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
        "generated_with": model,
    }


def run_item(item: dict, client, args, budget: Budget, sandbox, idx: int) -> dict:
    usage = {"prompt": 0, "completion": 0}
    rec = {"id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
           "model": args.model, "status": None, "objective": 0.0, "n_tool_calls": 0, "accepted": False, "error": None}
    messages = None
    reminder = bool(getattr(args, "turn_reminder", False))
    force_final = bool(getattr(args, "final_answer_on_limit", False))
    stateful = bool(getattr(args, "stateful_sandbox", False))
    max_turns = args.max_turns
    base_policy = make_policy(client, args, budget, idx, usage)

    def policy(messages_, tools):  # the model sees exactly what the env shows: reminder lines in tool messages
        return base_policy(add_turn_reminders(messages_, max_turns, force_final) if reminder else messages_, tools)

    try:
        res = run_episode(policy, item, sandbox, args.data_root,
                          system_prompt=SYSTEM_PROMPT_VARIANTS[getattr(args, "prompt_variant", "default")],
                          max_turns=max_turns, stateful=stateful, sci_libs=bool(getattr(args, "sci_libs", False)))
        messages, completed, objective, stats = res.messages, res.completed, res.objective, res.stats
        rec["forced_final"] = False
        if force_final and not completed:
            messages = list(messages) + [{"role": "user", "content": prompts.FORCE_FINAL_MESSAGE}]
            reply = base_policy(add_turn_reminders(messages, max_turns, True) if reminder else messages, None)
            messages.append({"role": "assistant", "content": reply.get("content") or ""})
            completed, rec["forced_final"] = True, True
            objective = grade_final(messages[-1]["content"], item.get("answer"))
            stats = {**episode_stats(messages), "format_ok": bool(format_ok(messages[-1]["content"]))}
        if reminder:
            messages = add_turn_reminders(messages, max_turns, force_final)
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
    ap.add_argument("--base-url", default=BASE_URL)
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
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        sys.exit("NEBIUS_API_KEY missing (halo-private/.env)")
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
    done = {a["id"] for a in read_jsonl(attempts_path) if a.get("status") not in ("budget", "auth")}
    todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
    print(f"[teacher] model={args.model} items={len(items)} todo={len(todo)} max_requests={args.max_requests}", flush=True)

    price = (args.price_in, args.price_out) if args.price_in is not None and args.price_out is not None else PRICES.get(args.model)
    prior_path = out / "teacher_summary.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    print(f"[teacher] settings: max_turns={args.max_turns} prompt_variant={args.prompt_variant} turn_reminder={args.turn_reminder} "
          f"final_answer_on_limit={args.final_answer_on_limit} stateful_sandbox={args.stateful_sandbox}", flush=True)
    print(f"[teacher] ESTIMATE: {json.dumps(estimate_cost(len(todo), price, prior, args.max_requests))}", flush=True)

    client = OpenAI(base_url=args.base_url, api_key=key, max_retries=0)
    budget, sandbox = Budget(args.max_requests), make_sandbox(args.sandbox)
    wlock = threading.Lock()
    new: list[dict] = []

    def work(pair):
        i, it = pair
        if budget.requests >= budget.max:
            return None
        rec = run_item(it, client, args, budget, sandbox, i)
        if rec["status"] == "budget":
            return None
        with wlock:
            new.append(rec)
            with open(attempts_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            if rec["accepted"]:
                with open(traces_path, "a") as f:
                    f.write(json.dumps(sft_row(it, rec["messages"], args.model, args.stateful_sandbox, getattr(args, "sci_libs", False)), default=str) + "\n")
            print(f"[teacher] {it['id']} {rec['status']} tool_calls={rec['n_tool_calls']} "
                  f"tok={rec['prompt_tokens']}+{rec['completion_tokens']} req={budget.requests}/{budget.max}", flush=True)
        return rec

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        sandbox.close()

    summary = summarize(read_jsonl(attempts_path), args.model, price)
    summary["this_run"] = {"attempted": len(new), "requests_used": budget.requests, "max_requests": budget.max,
                           "budget_hit": budget.requests >= budget.max}
    (out / "teacher_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
