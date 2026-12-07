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
EVAL_HARD_ROOT = (WHITE / "runs" / "eval_hard_v1").resolve()
SFT_R3_ROOT = (WHITE / "runs" / "sft_r3").resolve()
OUT_ROOTS = (BIGMODEL_ROOT, EVAL_HARD_ROOT, SFT_R3_ROOT)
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
    """Eval outputs of API models must stay under runs/bigmodel/ or runs/eval_hard_v1/ (never data/*/teacher_out or
    any sft file)."""
    out = out.resolve()
    if not any(r in out.parents for r in OUT_ROOTS):
        raise SystemExit(f"refusing --out {out}: big-model comparison output must live under one of "
                         f"{[str(r) for r in OUT_ROOTS]}")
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


class RatePacer:
    """Keeps request and token rates at `frac` of the provider limits over a sliding window (thread-safe).
    Tokens are reserved before the call (estimate) and corrected with the real usage after it."""

    def __init__(self, rpm: int, tpm: int, frac: float = 0.75, window_s: float = 60.0, clock=time.monotonic,
                 sleep=time.sleep):
        self.req_cap, self.tok_cap, self.window = int(rpm * frac), int(tpm * frac), window_s
        self.clock, self.sleep = clock, sleep
        self.events: list[list] = []          # [t, tokens]
        self.lock = threading.Lock()

    def _trim(self, now: float) -> None:
        self.events = [e for e in self.events if now - e[0] < self.window]

    def acquire(self, est_tokens: int) -> list:
        est_tokens = min(est_tokens, self.tok_cap)
        while True:
            with self.lock:
                now = self.clock()
                self._trim(now)
                used = sum(e[1] for e in self.events)
                if len(self.events) < self.req_cap and used + est_tokens <= self.tok_cap:
                    ev = [now, est_tokens]
                    self.events.append(ev)
                    return ev
                wait = self.window - (now - self.events[0][0]) if self.events else 0.05
            self.sleep(max(0.05, min(wait, 5.0)))

    def settle(self, ev: list, real_tokens: int) -> None:
        with self.lock:
            ev[1] = real_tokens


def est_tokens(messages, tools) -> int:
    """Conservative prompt-token estimate: 1 token per 3 characters of the JSON request body."""
    return len(json.dumps(messages, default=str)) // 3 + (len(json.dumps(tools)) // 3 if tools else 0)


class Budget:
    """Thread-safe request counter + token usage + USD (hard stops on requests and on --max-usd)."""

    def __init__(self, max_requests: int, max_usd: float | None, price: tuple[float, float, float]):
        self.max, self.requests, self.max_usd, self.price = max_requests, 0, max_usd, price
        self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0
        self.usd = 0.0
        self.lock = threading.Lock()

    def take(self, est_prompt_tokens: int = 0, max_completion_tokens: int = 0) -> None:
        """Count one request, refusing it if the cap is reached OR if its worst-case cost (estimated prompt at the
        uncached input price + every allowed completion token) would push spend past --max-usd."""
        worst = cost_usd(self.price, est_prompt_tokens, max_completion_tokens, 0)
        with self.lock:
            if self.requests >= self.max or (self.max_usd is not None and self.usd + worst > self.max_usd):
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


def msg_to_dict(msg, keep_reasoning: bool = False) -> dict:
    calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
             for tc in (getattr(msg, "tool_calls", None) or [])]
    out = {"content": getattr(msg, "content", None) or "", "tool_calls": calls or None}
    if keep_reasoning:
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if reasoning:
            out["reasoning"] = reasoning
    return out


def thinking_body(provider: str, thinking: str, reasoning_effort: str | None) -> dict:
    """extra_body that switches the provider's thinking mode explicitly ('default' sends nothing).
    vLLM/SGLang hosts (nebius, baseten) read chat_template_kwargs.enable_thinking; OpenRouter reads reasoning.enabled."""
    body: dict = {}
    if thinking in ("on", "off"):
        if provider == "openrouter":
            body["reasoning"] = {"enabled": thinking == "on"}
        else:
            body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    if reasoning_effort:
        if provider == "openrouter":
            body.setdefault("reasoning", {})["effort"] = reasoning_effort
        else:
            body["reasoning_effort"] = reasoning_effort
    return body


def reasoning_tokens_of(usage) -> int:
    details = getattr(usage, "completion_tokens_details", None)
    return int(getattr(details, "reasoning_tokens", 0) or 0)


def make_policy(client, args, budget: Budget, seed: int, usage: dict):
    """One model call per policy invocation; retries 429/5xx/connection with backoff, hard-stops on budget."""

    def policy(messages, tools):
        last = None
        for attempt in range(args.retries + 1):
            est = est_tokens(messages, tools)
            budget.take(est, args.max_tokens)  # every request (incl. retries) counts; worst-case projected cost checked
            pacer = getattr(args, "pacer", None)
            ev = pacer.acquire(est + args.max_tokens) if pacer is not None else None
            if args.pace > 0:
                time.sleep(args.pace)
            try:
                kw = {"tools": tools} if tools else {}
                if not getattr(args, "omit_sampling", False):
                    kw.update(temperature=args.temperature, top_p=args.top_p)
                body = getattr(args, "thinking_body", None) or thinking_body(
                    args.provider, getattr(args, "thinking", "default"), getattr(args, "reasoning_effort", None))
                if body:
                    kw["extra_body"] = body
                # the eval never sent reasoning back; --keep-reasoning only stores it, so strip it from the request
                wire = [{k: v for k, v in m.items() if k != "reasoning"} for m in messages]
                resp = client.chat.completions.create(
                    model=args.model, messages=wire, seed=seed, timeout=args.request_timeout,
                    max_tokens=args.max_tokens, **kw)
                usd = budget.add(resp.usage)
                if ev is not None:
                    pacer.settle(ev, int(getattr(resp.usage, "total_tokens", 0) or 0) or est)
                usage["prompt"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                usage["completion"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
                usage["usd"] += usd
                usage["reasoning"] = usage.get("reasoning", 0) + reasoning_tokens_of(resp.usage)
                msg = resp.choices[0].message
                out = msg_to_dict(msg, keep_reasoning=getattr(args, "keep_reasoning", False))
                if getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None):
                    usage["reasoning_seen"] = True
                out["finish_reason"] = getattr(resp.choices[0], "finish_reason", None)
                return out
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


def run_item(item: dict, idx: int, client, args, budget: Budget, sandbox, price, seed: int | None = None) -> dict:
    """One episode through run_episode with the t16libs setup; mirrors run_eval.run_one (forced final)."""
    seed = args.seed if seed is None else seed
    usage = {"prompt": 0, "completion": 0, "usd": 0.0, "reasoning": 0, "reasoning_seen": False}
    rec = {"id": item["id"], "seed": seed, "template": item.get("template"), "family": item.get("family"),
           "tier": item.get("tier"), "schema_id": item.get("schema_id"), "model": args.model,
           "objective": 0.0, "completed": False, "format_ok": False, "n_tool_calls": 0, "n_errors": 0,
           "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "wall_s": 0.0, "failure": None, "error": None}
    reminder = args.turn_reminder
    force_final = args.final_answer_on_limit
    system_prompt = prompts.PROMPT_VARIANTS[args.prompt_variant]
    base_policy = make_policy(client, args, budget, seed * 100_003 + idx, usage)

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
    rec["reasoning_tokens"], rec["reasoning_seen"] = usage["reasoning"], usage["reasoning_seen"]
    rec["thinking"] = getattr(args, "thinking", "default")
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


def projected_cost(records: list[dict], n_episodes_full: int) -> dict:
    """Measured USD per finished episode of `records` and the projected cost of `n_episodes_full` episodes."""
    eps = [r for r in records if not r.get("failure")]
    per = sum(r.get("usd", 0.0) for r in eps) / len(eps) if eps else float("inf")
    return {"episodes": len(eps), "usd_spent": round(sum(r.get("usd", 0.0) for r in records), 6),
            "usd_per_episode": round(per, 6), "n_episodes_full": n_episodes_full,
            "projected_usd": round(per * n_episodes_full, 4)}


def ledger_total(ledger: Path, exclude_out: str | None = None) -> float:
    """Spend of every API run recorded in the ledger (latest line per out dir), minus `exclude_out`."""
    last: dict[str, float] = {}
    for r in read_jsonl(ledger):
        last[r["out"]] = float(r["usd"])
    return sum(v for k, v in last.items() if k != exclude_out)


def check_global_cap(ledger: Path, out: str, run_cap: float, global_cap: float) -> float:
    """Refuse the run if the other runs' spend + this run's own cap could exceed the global cap. Returns the
    headroom left for this run."""
    others = ledger_total(ledger, exclude_out=out)
    if others + run_cap > global_cap + 1e-9:
        raise SystemExit(f"GLOBAL CAP refused: other runs ${others:.2f} + this run's cap ${run_cap:.2f} > "
                         f"global cap ${global_cap:.2f}")
    return global_cap - others


def smoke_gate(out: Path, run_cap: float) -> dict:
    """A full run needs a smoke.json in its out dir whose projected cost fits the run cap."""
    path = out / "smoke.json"
    if not path.exists():
        raise SystemExit(f"SMOKE GATE: no {path}; run with --smoke 20 first")
    sm = json.loads(path.read_text())
    if sm["projected_usd"] > run_cap:
        raise SystemExit(f"SMOKE GATE: projected ${sm['projected_usd']:.2f} > run cap ${run_cap:.2f}")
    return sm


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
    ap.add_argument("--seeds", default=None, help="comma list of sampling seeds (default: --seed); resume key is (id, seed)")
    ap.add_argument("--thinking", choices=("on", "off", "default"), default="default",
                    help="thinking switch sent explicitly (default: send nothing); recorded in every record")
    ap.add_argument("--reasoning-effort", dest="reasoning_effort", default=None)
    ap.add_argument("--omit-sampling", dest="omit_sampling", action="store_true",
                    help="do not send temperature/top_p (for APIs that reject them); recorded in conditions")
    ap.add_argument("--thinking-body", dest="thinking_body", default=None,
                    help="JSON extra_body sent verbatim instead of the built-in thinking switch (per-model config value)")
    ap.add_argument("--keep-reasoning", dest="keep_reasoning", action="store_true",
                    help="store the provider's reasoning text on assistant messages under 'reasoning' (off: unchanged output)")
    ap.add_argument("--ids-file", dest="ids_file", default=None, help="only these item ids (one per line), in file order")
    ap.add_argument("--rpm-limit", dest="rpm_limit", type=int, default=0, help="provider requests/window (0 = no pacing)")
    ap.add_argument("--tpm-limit", dest="tpm_limit", type=int, default=0, help="provider tokens/window")
    ap.add_argument("--rate-frac", dest="rate_frac", type=float, default=0.75)
    ap.add_argument("--rate-window-s", dest="rate_window_s", type=float, default=60.0)
    ap.add_argument("--global-cap-usd", dest="global_cap_usd", type=float, default=None,
                    help="cap over ALL runs in --ledger; the run is refused if others' spend + --max-usd exceeds it")
    ap.add_argument("--ledger", default=None, help="jsonl ledger of API runs (latest line per out dir counts)")
    ap.add_argument("--smoke", type=int, default=0, help="run only the first N items, then write smoke.json with the "
                    "measured $/episode and projected full cost; exits 4 if the projection exceeds --max-usd")
    ap.add_argument("--no-smoke-gate", dest="no_smoke_gate", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [args.seed]

    out = guard_out(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    args.data_root = str(Path(args.data_root).resolve())
    items = read_jsonl(Path(args.items))
    if args.ids_file:
        by_id = {it["id"]: it for it in items}
        items = [by_id[i] for i in (x.strip() for x in Path(args.ids_file).read_text().splitlines()) if i]
    items = items[args.offset:]
    items = items[:args.n] if args.n else items
    if not items:
        sys.exit("no items selected")
    n_full = len(items) * len(seeds)
    if args.smoke:
        items = items[:args.smoke]
    elif not args.no_smoke_gate:
        smoke_gate(out, args.max_usd)
    if args.global_cap_usd is not None:
        if not args.ledger:
            sys.exit("--global-cap-usd needs --ledger")
        headroom = check_global_cap(Path(args.ledger), str(out), args.max_usd, args.global_cap_usd)
        print(f"[compare] global cap ok: ${headroom:.2f} headroom for this run (cap ${args.max_usd:.2f})", flush=True)
    if args.thinking_body:
        args.thinking_body = json.loads(args.thinking_body)
    args.pacer = (RatePacer(args.rpm_limit, args.tpm_limit, args.rate_frac, args.rate_window_s)
                  if args.rpm_limit and args.tpm_limit else None)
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
    done = {(r["id"], r.get("seed", args.seed)) for r in read_jsonl(records_path)}
    todo = [(i, it, s) for s in seeds for i, it in enumerate(items) if (it["id"], s) not in done]
    print(f"[compare] model={args.model} provider={args.provider} items={len(items)} todo={len(todo)} "
          f"concurrency={args.concurrency} max_turns={args.max_turns} prompt_variant={args.prompt_variant} seeds={seeds} "
          f"thinking={args.thinking} max_tokens={args.max_tokens} "
          f"price(in,out,cached)/M={price} max_usd={args.max_usd} max_requests={args.max_requests}", flush=True)

    sandbox = make_sandbox(args.sandbox)
    try:
        ok, msg = sandbox_selfcheck(sandbox, items, args.data_root)
        print(f"[compare] sandbox self-check {'OK' if ok else 'FAILED'}: {msg}", flush=True)
        if not ok:
            sys.exit(3)
        budget = Budget(args.max_requests, args.max_usd, price)
        budget.usd = sum(r.get("usd", 0.0) for r in read_jsonl(records_path))  # a resumed run keeps its spend
        wlock = threading.Lock()

        def work(triple):
            i, it, s = triple
            if budget.exhausted:
                return None
            rec = run_item(it, i, client, args, budget, sandbox, price, seed=s)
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
    records = [r for r in records if r["id"] in {it["id"] for it in items} and r.get("seed", args.seed) in seeds]
    conditions = {"model": args.model, "provider": args.provider, "items": str(args.items), "n": len(items),
                  "offset": args.offset, "seed": args.seed, "seeds": seeds, "max_turns": args.max_turns,
                  "thinking": args.thinking, "reasoning_effort": args.reasoning_effort,
                  "omit_sampling": args.omit_sampling, "thinking_body": args.thinking_body,
                  "ids_file": args.ids_file, "smoke": args.smoke,
                  "rate": {"rpm": args.rpm_limit, "tpm": args.tpm_limit, "frac": args.rate_frac,
                           "window_s": args.rate_window_s},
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
    if args.ledger:
        all_recs = read_jsonl(records_path)
        with open(args.ledger, "a") as f:
            f.write(json.dumps({"out": str(out), "model": args.model, "provider": args.provider,
                                "usd": round(sum(r.get("usd", 0.0) for r in all_recs), 6),
                                "episodes": len(all_recs), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    if args.smoke:
        sm = projected_cost(records, n_full)
        sm.update(model=args.model, thinking=args.thinking, run_cap_usd=args.max_usd,
                  completion_tokens_per_episode=round(summary["completion_tokens"] / max(1, len(records))),
                  reasoning_seen=any(r.get("reasoning_seen") for r in records),
                  reasoning_tokens_per_episode=round(sum(r.get("reasoning_tokens", 0) for r in records) / max(1, len(records))))
        (out / "smoke.json").write_text(json.dumps(sm, indent=2))
        print(f"[compare] SMOKE: ${sm['usd_per_episode']:.4f}/episode -> projected ${sm['projected_usd']:.2f} for "
              f"{n_full} episodes (cap ${args.max_usd:.2f}); thinking={args.thinking} reasoning_seen={sm['reasoning_seen']} "
              f"reasoning_tok/ep={sm['reasoning_tokens_per_episode']}", flush=True)
        if sm["projected_usd"] > args.max_usd:
            print("[compare] SMOKE: projected cost exceeds the run cap: STOP, do not run the full subset", flush=True)
            sys.exit(4)
    return summary


if __name__ == "__main__":
    main()
