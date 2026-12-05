"""Calibration runner for SensorBench-Hard on API models (Nebius Token Factory, Baseten, OpenRouter).

It runs the SAME harness as the eval (sensorbench.env.run_episode, the sandbox, the grader), multi-turn sessions
included, against OpenAI-compatible endpoints. Per episode it records wall seconds, prompt / completion / reasoning
tokens, tool calls and USD (tokens x a price table). Pacing: a per-provider concurrency cap and minimum start interval,
429 and Retry-After handling, and a hard USD cap (``--max_usd``) that stops launching episodes once the projected
spend reaches it. ``--stage1`` runs cheap models on every item; ``--stage2`` runs big models only on the items no
stage-1 model solved. Output tables are per kind x difficulty x model.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai==3.63.0 \
        python sensorbench/scripts/hard_calibrate.py --models nebius:Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --items ../../runs/hard_calibrate/smoke/items.jsonl --data-root ../../runs/bigmodel/items \
        --out ../../runs/hard_calibrate/smoke/mid --n 2 --max_usd 0.20

Outputs under --out (must be inside runs/hard_calibrate/):
  records.jsonl       one line per episode (per-turn records under ``turns``)
  trajectories.jsonl  full transcripts (a rerun skips ids already in records.jsonl)
  rate_limits.jsonl   every rate-limit header the provider returned, with its status code
  result.json         conditions, totals and the aggregate table rows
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
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # .../halo-private
WHITE = ROOT.parent  # .../white
sys.path.insert(0, str(ROOT))

from sensorbench import prompts, spend_guard  # noqa: E402
from sensorbench.env import run_episode, turn_list  # noqa: E402
from sensorbench.eval.run_eval import add_turn_reminders, reasoning_tokens_of, sandbox_selfcheck  # noqa: E402
from sensorbench.sandbox import SandboxInfraError, make_sandbox  # noqa: E402
from sensorbench.scripts import llm_models  # noqa: E402
from sensorbench.scripts.compare_models import Budget, BudgetExhausted, load_env, read_jsonl  # noqa: E402

CALIBRATE_ROOT = (WHITE / "runs" / "hard_calibrate").resolve()
SCHEMA = "hard-calibrate/v1"

# USD per 1M tokens (input, output, cached input) and how each figure was checked.
#   verified-json: read from the provider's public model list on 2026-12-06 (URL in PRICE_SOURCES)
#   unverified:    carried over from compare_models / llm_models, not re-read; re-check before a paid batch
PRICE_SOURCES = {
    "nebius": "https://tokenfactory.nebius.com/api/public/models_info (model names read 2026-12-06; prices unverified)",
    "openrouter": "https://openrouter.ai/api/v1/models (read 2026-12-06, per-token prices x 1e6)",
    "baseten": "https://docs.baseten.co/development/model-apis/overview (not read; prices unverified)",
}
HARD_PRICES = {
    ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507"): (0.10, 0.30, 0.10, "unverified"),
    ("nebius", "deepseek-ai/DeepSeek-V4-Pro-0813"): (1.32, 3.96, 0.04, "unverified"),
    ("nebius", "moonshotai/Kimi-K3.1-Pro"): (2.0, 10.0, 0.20, "unverified"),
    ("nebius", "zai-org/GLM-5.3"): (1.40, 4.40, 0.26, "unverified"),
    ("nebius", "zai-org/GLM-5.3-Flash"): (0.15, 0.50, 0.03, "unverified"),
    ("openrouter", "deepseek/deepseek-v4-pro"): (0.89, 1.5069, None, "verified-json"),
    ("openrouter", "moonshotai/kimi-k3.1-pro"): (0.253, 8.8, None, "verified-json"),
    ("openrouter", "z-ai/glm-5.3"): (0.0697, 1.4, None, "verified-json"),
    ("openrouter", "qwen/qwen3-30b-a3b-instruct-2507"): (0.10, 0.30, None, "verified-json"),
    ("openrouter", "openai/gpt-oss-120b"): (0.09, 0.36, None, "verified-json"),
    ("openrouter", "deepseek/deepseek-v4-flash"): (0.09, 0.18, None, "verified-json"),
}

# Pacing defaults, per provider: at most `concurrency` calls in flight and `min_interval` seconds between call
# starts. Set from the rate-limit headers measured in the smoke run (see the report) at about 70-80% of the limit.
PACING = {
    "nebius": {"concurrency": 4, "min_interval": 0.25},
    "baseten": {"concurrency": 4, "min_interval": 0.25},
    "openrouter": {"concurrency": 4, "min_interval": 0.25},
}
# Launch projection before any episode has finished: tokens per request (smoke: 1.4k-3.8k prompt, <1k reply).
FIRST_REQUEST_TOKENS_IN, FIRST_REQUEST_TOKENS_OUT = 4000, 1000


def price_for(provider: str, model: str) -> tuple[float, float, float, str]:
    """(in, out, cached, status) per 1M tokens. Unknown models fall back to llm_models' conservative default."""
    if (provider, model) in HARD_PRICES:
        return HARD_PRICES[(provider, model)]
    pi, po, pc = llm_models.price_for(provider, model)
    return pi, po, pc if pc is not None else pi, "default-unverified"


def guard_out(out: Path) -> Path:
    out = out.resolve()
    if out == CALIBRATE_ROOT or CALIBRATE_ROOT not in out.parents:
        raise SystemExit(f"refusing --out {out}: calibration output must live under {CALIBRATE_ROOT}")
    for bad in ("teacher_out", "sft_traces", "teacher_attempts"):
        if bad in out.parts or bad in out.name:
            raise SystemExit(f"refusing --out {out}: {bad!r} is training data, never written here")
    return out


class Pacer:
    """Per-provider gate: at most ``concurrency`` calls in flight, ``min_interval`` s between starts, and a cool-down
    after a 429 (the whole provider pauses, not just the call that was refused)."""

    def __init__(self, concurrency: int, min_interval: float):
        self.sem = threading.BoundedSemaphore(concurrency)
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.next_start = 0.0

    @contextmanager
    def slot(self):
        with self.sem:
            with self.lock:
                now = time.time()
                wait = max(0.0, self.next_start - now)
                self.next_start = max(now, self.next_start) + self.min_interval
            if wait:
                time.sleep(wait)
            yield

    def cool_down(self, seconds: float) -> None:
        with self.lock:
            self.next_start = max(self.next_start, time.time() + seconds)


def retry_after_s(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    raw = getattr(response, "headers", {}).get("retry-after") if response is not None else None
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def reply_dict(message, resp) -> dict:
    """Assistant reply for run_episode: content, tool calls, kept reasoning, and per-reply token counts (these two
    never enter the transcript: run_episode copies only the fields it stores)."""
    calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
             for tc in (getattr(message, "tool_calls", None) or [])]
    out = {"content": getattr(message, "content", None) or "", "tool_calls": calls or None}
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
    if reasoning:
        out["reasoning_content"] = reasoning
    out["completion_tokens"] = int(getattr(resp.usage, "completion_tokens", 0) or 0)
    out["reasoning_tokens"] = reasoning_tokens_of(resp)
    return out


def make_policy(client, args, budget: Budget, pacer: Pacer, seed: int, usage: dict, rl_log):
    """One HTTP request per call (retries included). 429 and 5xx back off and cool the provider down; other 4xx raise."""

    def policy(messages, tools):
        for attempt in range(args.retries + 1):
            budget.take()  # every HTTP request, retries included, counts against the hard caps
            try:
                with pacer.slot():
                    kw = {"tools": tools} if tools else {}
                    raw = client.chat.completions.with_raw_response.create(
                        model=args.model, messages=messages, seed=seed, timeout=args.request_timeout,
                        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                        extra_body=args.extra_params or None, **kw)
                resp = raw.parse()
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                rl_log(getattr(getattr(exc, "response", None), "headers", {}), status)
                if status in (401, 403) or (status is not None and status < 500 and status != 429):
                    raise
                wait = retry_after_s(exc) or min(60.0, 2.0 * (2 ** attempt))
                usage["retries"] += 1
                usage["rate_limited"] += int(status == 429)
                pacer.cool_down(wait if status == 429 else 0.0)
                time.sleep(wait)
                continue
            rl_log(raw.headers, 200)
            usd = budget.add(resp.usage)
            reply = reply_dict(resp.choices[0].message, resp)
            usage["prompt"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            usage["completion"] += reply["completion_tokens"]
            usage["reasoning"] += reply["reasoning_tokens"]
            usage["usd"] += usd
            usage["requests"] += 1
            return reply
        raise RuntimeError(f"gave up after {args.retries + 1} attempts")

    return policy


def run_item(item: dict, idx: int, client, args, budget: Budget, pacer: Pacer, sandbox, rl_log) -> dict:
    """One episode (one or several user turns) through run_episode, the same setup as run_eval."""
    usage = {"prompt": 0, "completion": 0, "reasoning": 0, "usd": 0.0, "requests": 0, "retries": 0, "rate_limited": 0}
    rec = {"id": item["id"], "seed": args.seed, "kind": item.get("kind"), "difficulty": item.get("difficulty"),
           "source_dataset": item.get("source_dataset"), "template": item.get("template"), "family": item.get("family"),
           "model": args.model, "provider": args.provider, "extra_params": args.extra_params or None,
           "n_turns": len(turn_list(item)), "objective": 0.0, "completed": False, "format_ok": False,
           "turn_scores": [], "session_correct": False, "turns": [], "n_tool_calls": 0, "n_errors": 0,
           "failure": None, "error": None}
    base = make_policy(client, args, budget, pacer, args.seed * 100_003 + idx, usage, rl_log)

    def policy(messages, tools):  # the model sees the same reminder lines the eval shows it
        if args.turn_reminder:
            messages = add_turn_reminders(messages, args.max_turns, args.final_answer_on_limit)
        return base(messages, tools)

    t0 = time.time()
    messages = None
    try:
        res = run_episode(policy, item, sandbox, args.data_root,
                          system_prompt=prompts.PROMPT_VARIANTS[args.prompt_variant], max_turns=args.max_turns,
                          stateful=args.stateful_sandbox, sci_libs=args.sci_libs,
                          final_answer_on_limit=args.final_answer_on_limit, keep_reasoning=args.keep_reasoning)
        messages = res.messages
        rec.update(objective=float(res.objective), completed=bool(res.completed),
                   format_ok=bool(res.stats.get("format_ok")), n_tool_calls=res.stats.get("n_tool_calls", 0),
                   n_errors=res.stats.get("n_errors", 0), turns=res.turns,
                   turn_scores=[float(t["objective"]) for t in res.turns],
                   session_correct=all(t["objective"] >= 1.0 for t in res.turns))
    except BudgetExhausted:
        rec["failure"], rec["error"] = "budget", "max-usd / max-requests reached"
    except SandboxInfraError as exc:
        rec["failure"], rec["error"] = "sandbox", str(exc)[:300]
    except Exception as exc:  # noqa: BLE001  API failure after retries
        rec["failure"] = "auth" if getattr(exc, "status_code", None) in (401, 403) else "api"
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    rec.update(wall_s=round(time.time() - t0, 2), prompt_tokens=usage["prompt"], completion_tokens=usage["completion"],
               reasoning_tokens=usage["reasoning"], requests=usage["requests"], retries=usage["retries"],
               rate_limited=usage["rate_limited"], usd=round(usage["usd"], 6))
    rec["messages"] = messages
    return rec


def select_stage2_items(items: list[dict], stage1_records: list[dict]) -> list[dict]:
    """Items that no stage-1 model answered in every turn (session_correct), plus items with no stage-1 record."""
    solved = {r["id"] for r in stage1_records if r.get("session_correct")}
    return [it for it in items if it["id"] not in solved]


def build_table(records: list[dict]) -> list[dict]:
    """Rows per (kind, difficulty, model): session accuracy, per-turn accuracy, mean turns, tool calls, reasoning
    tokens, wall seconds and total USD."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r.get("kind") or "-", r.get("difficulty") or "-", r["model"])].append(r)

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else float("nan")

    rows = []
    for (kind, diff, model), rs in sorted(groups.items()):
        scores = [s for r in rs for s in (r.get("turn_scores") or [r.get("objective", 0.0)])]
        rows.append({
            "kind": kind, "difficulty": diff, "model": model, "n": len(rs),
            "session_acc": mean(bool(r.get("session_correct")) for r in rs),
            "turn_acc": mean(scores),
            "mean_turns": mean(len(r.get("turn_scores") or [1]) for r in rs),
            "tool_calls": mean(r.get("n_tool_calls", 0) for r in rs),
            "reasoning_tokens": mean(r.get("reasoning_tokens", 0) for r in rs),
            "wall_s": mean(r.get("wall_s", 0.0) for r in rs),
            "usd": sum(r.get("usd", 0.0) for r in rs),
        })
    return rows


def render_table(rows: list[dict]) -> str:
    head = ("| kind | difficulty | model | n | session acc | turn acc | mean turns | tool calls | reasoning tok | "
            "wall s | USD |\n|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        lines.append(f"| {r['kind']} | {r['difficulty']} | {r['model']} | {r['n']} | {r['session_acc']*100:.0f}% | "
                     f"{r['turn_acc']*100:.0f}% | {r['mean_turns']:.2f} | {r['tool_calls']:.2f} | "
                     f"{r['reasoning_tokens']:.0f} | {r['wall_s']:.1f} | {r['usd']:.4f} |")
    return "\n".join(lines)


def run_model(args, items: list[dict], out: Path, sandbox) -> list[dict]:
    """One model over ``items`` into ``out``; resumes from records.jsonl. Returns this run's records."""
    out.mkdir(parents=True, exist_ok=True)
    price = price_for(args.provider, args.model)
    pi, po, pc, status = price
    key = llm_models.PROVIDERS[args.provider]
    api_key = os.environ.get(key["key"])
    if not api_key:
        raise SystemExit(f"{key['key']} missing (halo-private/.env)")
    from openai import OpenAI

    hdr = {"Authorization": f"{key['auth_scheme']} {api_key}"} if key.get("auth_scheme") else None
    client = OpenAI(base_url=args.base_url or key["url"], api_key=api_key, max_retries=0, default_headers=hdr)
    try:
        left = spend_guard.check(args.provider, args.max_usd)
    except spend_guard.SpendLimitError as exc:
        raise SystemExit(f"SPEND GUARD refused: {exc}") from exc
    print(f"[calibrate] spend guard ok: cap ${args.max_usd:.2f}, ${left:.2f} left before the 80% limit", flush=True)

    rec_path, traj_path, rl_path = out / "records.jsonl", out / "trajectories.jsonl", out / "rate_limits.jsonl"
    done = {r["id"] for r in read_jsonl(rec_path)}
    todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
    pace = PACING[args.provider]
    concurrency = args.concurrency or pace["concurrency"]
    pacer = Pacer(concurrency, args.min_interval if args.min_interval is not None else pace["min_interval"])
    print(f"[calibrate] model={args.model} provider={args.provider} items={len(items)} todo={len(todo)} "
          f"concurrency={concurrency} price(in,out,cached)/M={(pi, po, pc)} [{status}] extra_params={args.extra_params} "
          f"max_usd={args.max_usd}", flush=True)

    sandbox_ok, msg = sandbox_selfcheck(sandbox, items, args.data_root)
    print(f"[calibrate] sandbox self-check {'OK' if sandbox_ok else 'FAILED'}: {msg}", flush=True)
    if not sandbox_ok:
        raise SystemExit(3)

    budget = Budget(args.max_requests, args.max_usd, (pi, po, pc))
    lock = threading.Lock()
    running = {"n": 0}
    finished = {"n": 0, "usd": 0.0}
    rl_seen = {"n": 0}

    def rl_log(headers, status):
        keep = {k: v for k, v in dict(headers).items() if "ratelimit" in k.lower() or "retry-after" in k.lower()}
        with lock:
            if keep and rl_seen["n"] < 200:
                rl_seen["n"] += 1
                with open(rl_path, "a") as f:
                    f.write(json.dumps({"t": round(time.time(), 2), "status": status, "headers": keep}) + "\n")

    def can_launch() -> bool:
        with lock:
            per_episode = (finished["usd"] / finished["n"]) if finished["n"] else \
                args.max_turns * (FIRST_REQUEST_TOKENS_IN * pi + FIRST_REQUEST_TOKENS_OUT * po) / 1e6
            return budget.usd + per_episode * (running["n"] + 1) < args.max_usd and not budget.exhausted

    def work(pair):
        i, it = pair
        if not can_launch():
            return None
        with lock:
            running["n"] += 1
        try:
            rec = run_item(it, i, client, args, budget, pacer, sandbox, rl_log)
        finally:
            with lock:
                running["n"] -= 1
        with lock:
            finished["n"] += 1
            finished["usd"] += rec["usd"]
            with open(rec_path, "a") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "messages"}, default=str) + "\n")
            with open(traj_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"[calibrate] {rec['id']} turns={rec['n_turns']} scores={rec['turn_scores']} "
                  f"tools={rec['n_tool_calls']} tok={rec['prompt_tokens']}+{rec['completion_tokens']} "
                  f"reason={rec['reasoning_tokens']} usd={rec['usd']:.4f} wall={rec['wall_s']:.0f}s "
                  f"429s={rec['rate_limited']} fail={rec['failure']} total_usd={budget.usd:.4f}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(work, todo))
    records = [r for r in read_jsonl(rec_path) if r["id"] in {it["id"] for it in items}]
    result = {"schema": SCHEMA, "model": args.model, "provider": args.provider, "extra_params": args.extra_params,
              "price_per_M_in_out_cached": [pi, po, pc], "price_status": status,
              "conditions": {"max_turns": args.max_turns, "prompt_variant": args.prompt_variant,
                             "turn_reminder": args.turn_reminder, "final_answer_on_limit": args.final_answer_on_limit,
                             "stateful_sandbox": args.stateful_sandbox, "sci_libs": args.sci_libs,
                             "keep_reasoning": args.keep_reasoning, "temperature": args.temperature,
                             "top_p": args.top_p, "max_tokens": args.max_tokens, "seed": args.seed,
                             "concurrency": concurrency, "min_interval": pacer.min_interval},
              "budget": {"requests": budget.requests, "usd": round(budget.usd, 6), "max_usd": args.max_usd,
                         "stopped_at_cap": budget.exhausted or not can_launch(), "episodes_done": len(records)},
              "rows": build_table(records)}
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return records


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated provider:model specs, e.g. nebius:zai-org/GLM-5.3")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=None,
                    help="1: cheap models on all items; 2: big models on items stage 1 did not solve (needs --stage1_out)")
    ap.add_argument("--stage1_out", default=None, help="out dir of a stage-1 run (its model subdirs hold records)")
    ap.add_argument("--base-url", dest="base_url", default=None)
    ap.add_argument("--items", required=True)
    ap.add_argument("--data-root", dest="data_root", required=True, help="dir holding files/ for the items")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True, help="output dir; MUST be under runs/hard_calibrate/")
    ap.add_argument("--concurrency", type=int, default=None, help="default: the provider's PACING entry")
    ap.add_argument("--min_interval", type=float, default=None, help="seconds between call starts (default: PACING)")
    ap.add_argument("--max_turns", type=int, default=16)
    ap.add_argument("--prompt_variant", choices=sorted(prompts.PROMPT_VARIANTS), default="efficient_libs")
    ap.add_argument("--turn_reminder", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--final_answer_on_limit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stateful_sandbox", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sci_libs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep_reasoning", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--extra_params", default="{}", help='JSON object sent through as extra body, e.g. '
                    '\'{"reasoning_effort": "high"}\' or \'{"reasoning": {"effort": "low"}}\'')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--request_timeout", type=float, default=300)
    ap.add_argument("--max_requests", type=int, default=20000)
    ap.add_argument("--max_usd", type=float, default=2.0, help="per model: no new episode once the projection reaches it")
    ap.add_argument("--sandbox", default="auto")
    args = ap.parse_args(argv)

    out = guard_out(Path(args.out))
    args.data_root = str(Path(args.data_root).resolve())
    args.extra_params = json.loads(args.extra_params)
    if not isinstance(args.extra_params, dict):
        raise SystemExit("--extra_params must be a JSON object")
    load_env(ROOT / ".env")
    items = read_jsonl(Path(args.items))[args.offset:]
    items = items[:args.n] if args.n else items
    specs = [llm_models.parse_model(s.strip()) for s in args.models.split(",") if s.strip()]

    if args.stage == 2:
        if not args.stage1_out:
            raise SystemExit("--stage 2 needs --stage1_out")
        s1 = []
        for d in Path(args.stage1_out).iterdir():
            if (d / "records.jsonl").exists():
                s1 += read_jsonl(d / "records.jsonl")
        items = select_stage2_items(items, s1)
        print(f"[calibrate] stage 2: {len(items)} items no stage-1 model solved", flush=True)
    if not items:
        raise SystemExit("no items selected")

    sandbox = make_sandbox(args.sandbox)
    all_records = []
    try:
        for provider, model in specs:
            model_args = argparse.Namespace(**vars(args))
            model_args.provider, model_args.model = provider, model
            sub = out / f"{provider}__{model.replace('/', '_')}"
            all_records += run_model(model_args, items, sub, sandbox)
    finally:
        sandbox.close()
    rows = build_table(all_records)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text(render_table(rows) + "\n")
    print(render_table(rows), flush=True)


if __name__ == "__main__":
    main()
