"""Big-model comparison runner for the eval40 judged split (200 items, 40 types x 5).

Runs API models (Nebius Token Factory, OpenAI-compatible) through the EXACT agent setup our fine-tuned model was
evaluated with (t16libs: --max_turns 16 --stateful_sandbox --sci_libs --prompt_variant efficient_libs
--turn_reminder --final_answer_on_limit), the same grader (sensorbench.env run_episode / grade_final) and seed 0,
so the numbers compare like-for-like with runs/eval40/raw/*.

This is a SEPARATE script from teacher_traces.py on purpose: teacher_traces refuses eval templates (training-leak
guard for SFT data) and must keep refusing them. This script never writes training data: it refuses any --out
outside runs/bigmodel/ and any path containing "teacher_out" or a data/* directory. Eval outputs only ever land
under runs/bigmodel/.

    uv run --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai==3.63.0,scipy==1.17.0,statsmodels==0.14.6,scikit-learn==1.8.0 \
        python sensorbench/scripts/compare_models.py \
        --provider nebius --model deepseek-ai/DeepSeek-V4-Pro-0813 \
        --items ../../runs/bigmodel/items/all.jsonl --data-root ../../runs/bigmodel/items \
        --out ../../runs/bigmodel/DSV4Pro --n 5 --max-usd 2 --concurrency 4   # smoke

Outputs under --out (all inside runs/bigmodel/):
  records.jsonl       one line per episode (id, template, objective, tokens, usd, wall_s, failure, ...)
  trajectories.jsonl  full message transcripts (resume skips ids already in records.jsonl)
  result.json         conditions + build_summary() output (schema "bigmodel-compare/v1")
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../halo-private
WHITE = ROOT.parent                                 # .../white
sys.path.insert(0, str(ROOT))

from sensorbench import prompts, spend_guard  # noqa: E402
from sensorbench.scripts import llm_models  # noqa: E402
from sensorbench.env import grade_final, run_episode  # noqa: E402
from sensorbench.eval.run_eval import (  # noqa: E402
    add_turn_reminders,
    aggregate,
    heldout_templates,
    sandbox_selfcheck,
)
from sensorbench.grader import episode_stats, format_ok  # noqa: E402
from sensorbench.sandbox import SandboxInfraError, make_sandbox  # noqa: E402

BIGMODEL_ROOT = (WHITE / "runs" / "bigmodel").resolve()
SCHEMA = "bigmodel-compare/v1"

# USD per 1M tokens (input, output, cached input) for the compared models, from Nebius Token Factory
# https://tokenfactory.nebius.com/api/public/models_info (2026-12-06). Unknown models fall back to
# llm_models.price_for (conservative DEFAULT_PRICE).
PRICES = {
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30, 0.10),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50, 0.03),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96, 0.04),
}


def guard_out(out: Path) -> Path:
    """Eval outputs of API models must never leave runs/bigmodel/ (never data/*/teacher_out or any sft file)."""
    out = out.resolve()
    if out == BIGMODEL_ROOT or BIGMODEL_ROOT not in out.parents:
        raise SystemExit(f"refusing --out {out}: big-model comparison output must live under {BIGMODEL_ROOT}")
    for bad in ("teacher_out", "sft_traces", "teacher_attempts"):
        if bad in out.parts or bad in out.name:
            raise SystemExit(f"refusing --out {out}: {bad!r} is training data, never written here")
    if "data" in out.relative_to(WHITE).parts[:2]:  # .../data/...
        raise SystemExit(f"refusing --out {out}: never write under data/")
    return out


def price_tuple(provider: str, model: str, args) -> tuple[float, float, float]:
    if args.price_in is not None and args.price_out is not None:
        return args.price_in, args.price_out, args.price_cached if args.price_cached is not None else args.price_in
    if provider == "nebius" and model in PRICES:
        return PRICES[model]
    return llm_models.price_for(provider, model)


def cost_usd(price: tuple[float, float, float], tin: int, tout: int, cached: int) -> float:
    pi, po, pc = price
    cached = min(max(cached, 0), tin)
    return ((tin - cached) * pi + cached * pc + tout * po) / 1e6


class BudgetExhausted(Exception):
    pass


class Budget:
    """Thread-safe request counter + token usage + USD (hard stops on requests and on --max-usd)."""

    def __init__(self, max_requests: int, max_usd: float | None, price: tuple[float, float, float]):
        self.max, self.requests, self.max_usd, self.price = max_requests, 0, max_usd, price
        self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0
        self.usd = 0.0
        self.lock = threading.Lock()

    def take(self) -> None:
        with self.lock:
            if self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd):
                raise BudgetExhausted()
            self.requests += 1

    def add(self, usage) -> float:
        tin = int(getattr(usage, "prompt_tokens", 0) or 0)
        tout = int(getattr(usage, "completion_tokens", 0) or 0)
        cached = int(llm_models.cached_tokens(usage))
        usd = cost_usd(self.price, tin, tout, cached)
        with self.lock:
            self.prompt_tokens += tin
            self.completion_tokens += tout
            self.cached_tokens += cached
            self.usd += usd
        return usd

    @property
    def exhausted(self) -> bool:
        return self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd)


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


def make_policy(client, args, budget: Budget, seed: int, usage: dict):
    """One model call per policy invocation; retries 429/5xx/connection with backoff, hard-stops on budget."""

    def policy(messages, tools):
        last = None
        for attempt in range(args.retries + 1):
            budget.take()  # every HTTP request (including retries) counts against the hard caps
            if args.pace > 0:
                time.sleep(args.pace)
            try:
                kw = {"tools": tools} if tools else {}
                resp = client.chat.completions.create(
                    model=args.model, messages=messages, seed=seed, timeout=args.request_timeout,
                    temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, **kw)
                usd = budget.add(resp.usage)
                usage["prompt"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                usage["completion"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
                usage["usd"] += usd
                return msg_to_dict(resp.choices[0].message)
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    raise
                last = exc
                if status is not None and status not in (429,) and status < 500:
                    raise  # 4xx other than 429: retrying won't help
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
        raise last  # type: ignore[misc]
    return policy


def run_item(item: dict, idx: int, client, args, budget: Budget, sandbox, price) -> dict:
    """One episode through run_episode with the t16libs setup; mirrors run_eval.run_one (seed 0, forced final)."""
    usage = {"prompt": 0, "completion": 0, "usd": 0.0}
    rec = {"id": item["id"], "seed": args.seed, "template": item.get("template"), "family": item.get("family"),
           "tier": item.get("tier"), "schema_id": item.get("schema_id"), "model": args.model,
           "objective": 0.0, "completed": False, "format_ok": False, "n_tool_calls": 0, "n_errors": 0,
           "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "wall_s": 0.0, "failure": None, "error": None}
    reminder = args.turn_reminder
    force_final = args.final_answer_on_limit
    system_prompt = prompts.PROMPT_VARIANTS[args.prompt_variant]
    base_policy = make_policy(client, args, budget, args.seed * 100_003 + idx, usage)

    def policy(messages, tools):  # the model sees exactly what the env shows: reminder lines in tool messages
        return base_policy(add_turn_reminders(messages, args.max_turns, force_final) if reminder else messages, tools)

    t0 = time.time()
    messages = None
    try:
        res = run_episode(policy, item, sandbox, args.data_root, system_prompt=system_prompt,
                          max_turns=args.max_turns, stateful=args.stateful_sandbox, sci_libs=args.sci_libs)
        messages, completed, objective, stats = res.messages, res.completed, res.objective, res.stats
        forced = False
        if force_final and not completed:
            messages = list(messages) + [{"role": "user", "content": prompts.FORCE_FINAL_MESSAGE}]
            reply = base_policy(add_turn_reminders(messages, args.max_turns, True) if reminder else messages, None)
            messages.append({"role": "assistant", "content": reply.get("content") or ""})
            forced, completed = True, True
            objective = grade_final(messages[-1]["content"], item.get("answer"))
            stats = {**episode_stats(messages), "format_ok": bool(format_ok(messages[-1]["content"]))}
        if reminder:
            messages = add_turn_reminders(messages, args.max_turns, force_final)
        rec.update(objective=float(objective), completed=bool(completed), forced_final=forced,
                   format_ok=bool(stats.get("format_ok")), n_tool_calls=int(stats.get("n_tool_calls", 0)),
                   n_errors=int(stats.get("n_errors", 0)))
    except BudgetExhausted:
        rec["failure"], rec["error"] = "budget", "max-usd/max-requests reached"
    except SandboxInfraError as exc:
        rec["failure"], rec["error"] = "sandbox", str(exc)[:300]
    except Exception as exc:  # noqa: BLE001  API failure after retries
        rec["failure"], rec["error"] = "api", f"{type(exc).__name__}: {exc}"[:300]
        if getattr(exc, "status_code", None) in (401, 403):
            rec["failure"] = "auth"
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["prompt_tokens"], rec["completion_tokens"], rec["usd"] = usage["prompt"], usage["completion"], round(usage["usd"], 6)
    rec["messages"] = messages
    return rec


# --------------------------------------------------------------------------------------------------------------
# output schema (pure; unit-tested in sensorbench/tests/test_compare_models.py)
# --------------------------------------------------------------------------------------------------------------
def build_summary(records: list[dict], heldout: set[str], *, model: str, provider: str,
                  price: tuple[float, float, float], conditions: dict) -> dict:
    """Aggregate one model's episode records into the comparison schema (SCHEMA = "bigmodel-compare/v1")."""
    agg = aggregate(records, heldout)
    n = len(records)
    cost = sum(r.get("usd", 0.0) for r in records)
    prompt_tok = sum(r.get("prompt_tokens", 0) for r in records)
    completion_tok = sum(r.get("completion_tokens", 0) for r in records)
    no_answer = sum(1 for r in records if not r.get("completed"))
    wall = [r.get("wall_s", 0.0) for r in records]
    return {
        "schema": SCHEMA,
        "model": model,
        "provider": provider,
        "n_items": agg["n_items"],
        "n_episodes": n,
        "accuracy": agg["accuracy_mean"],
        "trained_accuracy": agg["seen_templates"]["accuracy"],
        "trained_n": agg["seen_templates"]["n"],
        "heldout_accuracy": agg["heldout_templates"]["accuracy"],
        "heldout_n": agg["heldout_templates"]["n"],
        "no_answer_rate": (no_answer / n) if n else None,
        "format_ok_rate": agg["format_ok_rate"],
        "mean_tool_calls": agg["avg_tool_calls"],
        "mean_wall_s": (sum(wall) / len(wall)) if wall else None,
        "prompt_tokens": prompt_tok,
        "completion_tokens": completion_tok,
        "cost_usd": round(cost, 6),
        "cost_per_1000_questions": round(cost / n * 1000, 4) if n else None,
        "price_per_M_in_out_cached": list(price),
        "failures": agg["failures"],
        "per_template": agg["per_template"],
        "conditions": conditions,
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=sorted(llm_models.PROVIDERS), default="nebius")
    ap.add_argument("--model", required=True, help="model id on the provider, e.g. deepseek-ai/DeepSeek-V4-Pro-0813")
    ap.add_argument("--base-url", default=None, help="override the provider's base URL")
    ap.add_argument("--items", required=True, help="jsonl of eval items (e.g. runs/bigmodel/items/all.jsonl)")
    ap.add_argument("--data-root", required=True, help="dir holding files/ for the items")
    ap.add_argument("--n", type=int, default=None, help="first N items (default all)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True, help="output dir; MUST be under runs/bigmodel/")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-turns", "--max_turns", dest="max_turns", type=int, default=16)
    ap.add_argument("--prompt-variant", dest="prompt_variant", choices=sorted(prompts.PROMPT_VARIANTS), default="efficient_libs")
    ap.add_argument("--turn-reminder", dest="turn_reminder", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--final-answer-on-limit", dest="final_answer_on_limit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stateful-sandbox", dest="stateful_sandbox", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sci-libs", dest="sci_libs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (0 = like-for-like with our seed-0 subset)")
    ap.add_argument("--temperature", type=float, default=0.7)   # run_eval DEFAULT_SAMPLING, as in our eval40 runs
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.8)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=2048)
    ap.add_argument("--retries", type=int, default=5, help="retries per request on 429/5xx/connection errors")
    ap.add_argument("--pace", type=float, default=0.1)
    ap.add_argument("--request-timeout", dest="request_timeout", type=float, default=300)
    ap.add_argument("--max-requests", dest="max_requests", type=int, default=20000, help="HARD cap on HTTP requests")
    ap.add_argument("--max-usd", dest="max_usd", type=float, default=12.0, help="HARD stop once spend reaches this USD")
    ap.add_argument("--price-in", dest="price_in", type=float, default=None)
    ap.add_argument("--price-out", dest="price_out", type=float, default=None)
    ap.add_argument("--price-cached", dest="price_cached", type=float, default=None)
    ap.add_argument("--sandbox", default="auto")
    args = ap.parse_args(argv)

    out = guard_out(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    args.data_root = str(Path(args.data_root).resolve())
    items = read_jsonl(Path(args.items))[args.offset:]
    items = items[:args.n] if args.n else items
    if not items:
        sys.exit("no items selected")
    price = price_tuple(args.provider, args.model, args)

    load_env(ROOT / ".env")
    cfg = llm_models.PROVIDERS[args.provider]
    key = os.environ.get(cfg["key"])
    if not key:
        sys.exit(f"{cfg['key']} missing (halo-private/.env)")
    from openai import OpenAI
    hdr = {"Authorization": f"{cfg['auth_scheme']} {key}"} if cfg.get("auth_scheme") else None
    client = OpenAI(base_url=args.base_url or cfg["url"], api_key=key, max_retries=0, default_headers=hdr)

    try:  # refuse the batch if it could push the provider past 80% of its credit
        left = spend_guard.check(args.provider, args.max_usd)
    except spend_guard.SpendLimitError as e:
        sys.exit(f"SPEND GUARD refused: {e}")
    print(f"[compare] spend guard ok: cap ${args.max_usd:.2f}, ${left:.2f} left before the 80% limit", flush=True)

    records_path = out / "records.jsonl"
    done = {r["id"] for r in read_jsonl(records_path)}
    todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
    print(f"[compare] model={args.model} provider={args.provider} items={len(items)} todo={len(todo)} "
          f"concurrency={args.concurrency} max_turns={args.max_turns} prompt_variant={args.prompt_variant} seed={args.seed} "
          f"price(in,out,cached)/M={price} max_usd={args.max_usd} max_requests={args.max_requests}", flush=True)

    sandbox = make_sandbox(args.sandbox)
    try:
        ok, msg = sandbox_selfcheck(sandbox, items, args.data_root)
        print(f"[compare] sandbox self-check {'OK' if ok else 'FAILED'}: {msg}", flush=True)
        if not ok:
            sys.exit(3)
        budget = Budget(args.max_requests, args.max_usd, price)
        wlock = threading.Lock()

        def work(pair):
            i, it = pair
            if budget.exhausted:
                return None
            rec = run_item(it, i, client, args, budget, sandbox, price)
            with wlock:
                with open(records_path, "a") as f:
                    f.write(json.dumps({k: v for k, v in rec.items() if k != "messages"}, default=str) + "\n")
                with open(out / "trajectories.jsonl", "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
                print(f"[compare] {rec['id']} obj={rec['objective']:.0f} completed={rec['completed']} "
                      f"tools={rec['n_tool_calls']} tok={rec['prompt_tokens']}+{rec['completion_tokens']} "
                      f"usd={rec['usd']:.4f} wall={rec['wall_s']:.0f}s fail={rec['failure']} "
                      f"req={budget.requests}/{budget.max} total_usd={budget.usd:.4f}", flush=True)
            return rec

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        sandbox.close()

    records = read_jsonl(records_path)
    records = [r for r in records if r["id"] in {it["id"] for it in items}]
    conditions = {"model": args.model, "provider": args.provider, "items": str(args.items), "n": len(items),
                  "offset": args.offset, "seed": args.seed, "max_turns": args.max_turns,
                  "prompt_variant": args.prompt_variant, "turn_reminder": args.turn_reminder,
                  "final_answer_on_limit": args.final_answer_on_limit, "stateful_sandbox": args.stateful_sandbox,
                  "sci_libs": args.sci_libs, "temperature": args.temperature, "top_p": args.top_p,
                  "max_tokens": args.max_tokens, "concurrency": args.concurrency,
                  "price_per_M_in_out_cached": list(price), "max_usd": args.max_usd, "max_requests": args.max_requests,
                  "requests_used": budget.requests, "budget_hit": budget.exhausted}
    summary = build_summary(records, heldout_templates("eval"), model=args.model, provider=args.provider,
                            price=price, conditions=conditions)
    summary["budget"] = {"requests_used": budget.requests, "prompt_tokens": budget.prompt_tokens,
                         "completion_tokens": budget.completion_tokens, "cached_tokens": budget.cached_tokens,
                         "usd": round(budget.usd, 6), "max_usd": args.max_usd, "budget_hit": budget.exhausted}
    (out / "result.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_template", "conditions")}, default=str))
    return summary


if __name__ == "__main__":
    main()
