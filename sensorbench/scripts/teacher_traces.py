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
from sensorbench.env import run_episode, tool_schema  # noqa: E402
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
                resp = client.chat.completions.create(
                    model=args.model, messages=messages, tools=tools, temperature=args.temperature, top_p=args.top_p,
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


def sft_row(item: dict, messages: list[dict], model: str) -> dict:
    return {
        "prompt": messages,
        "tools": tool_schema(),
        "id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
        "generated_with": model,
    }


def run_item(item: dict, client, args, budget: Budget, sandbox, idx: int) -> dict:
    usage = {"prompt": 0, "completion": 0}
    rec = {"id": item["id"], "template": item.get("template"), "family": item.get("family"), "tier": item.get("tier"),
           "model": args.model, "status": None, "objective": 0.0, "n_tool_calls": 0, "accepted": False, "error": None}
    messages = None
    try:
        res = run_episode(make_policy(client, args, budget, idx, usage), item, sandbox, args.data_root,
                          system_prompt=prompts.SYSTEM_PROMPT, max_turns=args.max_turns)
        messages = res.messages
        rec["objective"] = float(res.objective)
        rec["n_tool_calls"] = int(res.stats.get("n_tool_calls", 0))
        rec["format_ok"] = bool(res.stats.get("format_ok"))
        rec["completed"] = bool(res.completed)
        rec["accepted"] = bool(res.completed and res.objective >= 1.0 and rec["n_tool_calls"] >= 1)
        rec["status"] = "accepted" if rec["accepted"] else ("wrong" if res.completed else "incomplete")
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
    ap.add_argument("--n", type=int, required=True, help="number of train items to attempt (first n of the train split)")
    ap.add_argument("--seed", type=int, default=0, help="train-split build seed")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--out", default=str(ROOT / "data" / "sensorbench"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=8)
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

    from sensorbench.generator.build import build_split  # needs pandas/numpy (pinned oracle stack)
    from openai import OpenAI

    load_env(ROOT / ".env")
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        sys.exit("NEBIUS_API_KEY missing (halo-private/.env)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.data_root = str(out)
    build_split("train", args.n, args.seed, out)  # train split only; deterministic, prefix-stable in n
    items = read_jsonl(out / "train.jsonl")[: args.n]
    assert all(it.get("split", "train") == "train" for it in items)

    attempts_path, traces_path = out / "teacher_attempts.jsonl", out / "sft_traces.jsonl"
    done = {a["id"] for a in read_jsonl(attempts_path) if a.get("status") not in ("budget", "auth")}
    todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
    print(f"[teacher] model={args.model} items={len(items)} todo={len(todo)} max_requests={args.max_requests}", flush=True)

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
                    f.write(json.dumps(sft_row(it, rec["messages"], args.model), default=str) + "\n")
            print(f"[teacher] {it['id']} {rec['status']} tool_calls={rec['n_tool_calls']} "
                  f"tok={rec['prompt_tokens']}+{rec['completion_tokens']} req={budget.requests}/{budget.max}", flush=True)
        return rec

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        sandbox.close()

    price = (args.price_in, args.price_out) if args.price_in is not None and args.price_out is not None else PRICES.get(args.model)
    summary = summarize(read_jsonl(attempts_path), args.model, price)
    summary["this_run"] = {"attempted": len(new), "requests_used": budget.requests, "max_requests": budget.max,
                           "budget_hit": budget.requests >= budget.max}
    (out / "teacher_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
