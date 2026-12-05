"""Step 4 (verify by consensus): GLM-5.3-Flash and DeepSeek-V4-Pro each SOLVE every question independently in the
same sandbox env as training/eval (t16libs: --max_turns 16 --stateful_sandbox --sci_libs --prompt_variant
efficient_libs --turn_reminder --final_answer_on_limit; sampling temp 0.7 / top_p 0.8 / max_tokens 2048, seed 0).

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6,openai==3.63.0,scipy==1.17.0,statsmodels==0.14.6,scikit-learn==1.8.0 \
        python -m sensorbench.generator.llm_variants.solve \
        --questions data/new_types/questions_raw.jsonl --raw data/new_types/solver_raw/smoke.jsonl \
        --smoke-kinds 3 --smoke-per-kind 3 --max-usd 1.0 --job-id newtypes_smoke

Raw episode records (messages with `reasoning` kept on assistant turns, parsed final answers, tokens, usd) are
appended to --raw (resume skips (qid, model) already recorded). finalize.py then keeps only questions where both
solvers' final answers agree within the grader tolerance.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench import prompts  # noqa: E402
from sensorbench.env import run_episode  # noqa: E402
from sensorbench.eval.run_eval import add_turn_reminders  # noqa: E402
from sensorbench.grader import episode_stats, format_ok, parse_final_answer  # noqa: E402
from sensorbench.sandbox import SandboxInfraError, make_sandbox  # noqa: E402
from sensorbench.generator.llm_variants import common as C  # noqa: E402

SOLVERS = ["zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Pro-0813"]
MAX_TURNS = 16


def make_policy(client, model: str, args, budget: C.Budget, seed: int, usage: dict):
    def policy(messages, tools):
        last = None
        for attempt in range(args.retries + 1):
            budget.take()
            if args.pace > 0:
                time.sleep(args.pace)
            try:
                kw = {"tools": tools} if tools else {}
                resp = client.chat.completions.create(
                    model=model, messages=messages, seed=seed, timeout=args.request_timeout,
                    temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, **kw)
                usd = budget.add(model, resp.usage)
                usage["prompt"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                usage["completion"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
                usage["usd"] += usd
                usage["reasoning"] += C.reasoning_tokens(resp.usage)
                return C.msg_to_dict(resp.choices[0].message)
            except C.BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    raise
                last = exc
                if status is not None and status != 429 and status < 500:
                    raise
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
        raise last  # type: ignore[misc]
    return policy


def run_one(q: dict, model: str, client, args, budget: C.Budget, sandbox, idx: int) -> dict:
    usage = {"prompt": 0, "completion": 0, "usd": 0.0, "reasoning": 0}
    rec = {"qid": q["qid"], "id": q["id"], "kind": q["kind"], "model": model, "completed": False,
           "format_ok": False, "n_tool_calls": 0, "n_errors": 0, "parsed": None, "objective": 0.0,
           "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "usd": 0.0, "wall_s": 0.0,
           "failure": None, "error": None, "messages": None, "reasoning_turns": 0, "reasoning_chars": 0}
    item = {"id": q["id"], "prompt": q["prompt"], "files": q["files"], "answer": None}
    base_policy = make_policy(client, model, args, budget, args.seed * 100_003 + idx, usage)

    def policy(messages, tools):  # the model sees exactly what the env shows: reminder lines in tool messages
        return base_policy(add_turn_reminders(messages, MAX_TURNS, True), tools)

    t0 = time.time()
    messages = None
    try:
        res = run_episode(policy, item, sandbox, q["data_root"],
                          system_prompt=prompts.PROMPT_VARIANTS["efficient_libs"],
                          max_turns=MAX_TURNS, stateful=True, sci_libs=True)
        messages, completed, stats = res.messages, res.completed, res.stats
        forced = False
        if not completed:  # forced final answer at the limit, graded like any final reply
            messages = list(messages) + [{"role": "user", "content": prompts.FORCE_FINAL_MESSAGE}]
            reply = base_policy(add_turn_reminders(messages, MAX_TURNS, True), None)
            messages.append({"role": "assistant",
                             **{k: v for k, v in reply.items() if k in ("content", "tool_calls", "reasoning")}})
            forced, completed = True, True
            stats = {**episode_stats(messages), "format_ok": bool(format_ok(messages[-1].get("content")))}
        messages = add_turn_reminders(messages, MAX_TURNS, True)
        final_text = messages[-1].get("content") if completed else None
        rec.update(completed=bool(completed), forced_final=forced, format_ok=bool(stats.get("format_ok")),
                   n_tool_calls=int(stats.get("n_tool_calls", 0)), n_errors=int(stats.get("n_errors", 0)),
                   parsed=parse_final_answer(final_text))
        rec["reasoning_turns"] = sum(1 for m in messages if m.get("role") == "assistant" and m.get("reasoning"))
        rec["reasoning_chars"] = sum(len(m.get("reasoning") or "") for m in messages if m.get("role") == "assistant")
    except C.BudgetExhausted:
        rec["failure"], rec["error"] = "budget", "max-usd/max-requests reached"
    except SandboxInfraError as exc:
        rec["failure"], rec["error"] = "sandbox", str(exc)[:300]
    except Exception as exc:  # noqa: BLE001
        rec["failure"], rec["error"] = "api", f"{type(exc).__name__}: {exc}"[:300]
        if getattr(exc, "status_code", None) in (401, 403):
            rec["failure"] = "auth"
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["prompt_tokens"], rec["completion_tokens"] = usage["prompt"], usage["completion"]
    rec["reasoning_tokens"] = usage["reasoning"]
    rec["usd"] = round(usage["usd"], 6)
    rec["messages"] = messages
    return rec


def select_questions(questions: list[dict], args) -> list[dict]:
    kinds: list[str] = []
    for q in questions:
        if q["kind"] not in kinds:
            kinds.append(q["kind"])
    if args.kinds:
        wanted = {k.strip() for k in args.kinds.split(",") if k.strip()}
        questions = [q for q in questions if q["kind"] in wanted]
        kinds = [k for k in kinds if k in wanted]
    if args.smoke_kinds:
        questions = [q for q in questions if kinds.index(q["kind"]) < args.smoke_kinds]
        seen: dict[str, int] = {}
        out = []
        for q in questions:
            seen[q["kind"]] = seen.get(q["kind"], 0) + 1
            if seen[q["kind"]] <= args.smoke_per_kind:
                out.append(q)
        questions = out
    return questions


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(C.NEW_TYPES / "questions_raw.jsonl"))
    ap.add_argument("--raw", required=True, help="raw solver records jsonl (appended, resume-safe)")
    ap.add_argument("--models", default=",".join(SOLVERS))
    ap.add_argument("--kinds", default="", help="comma-separated kind filter")
    ap.add_argument("--smoke-kinds", type=int, default=0, help="only the first N kinds ...")
    ap.add_argument("--smoke-per-kind", type=int, default=3, help="... with M questions each (smoke test)")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--max-requests", type=int, default=100000)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--pace", type=float, default=0.05)
    ap.add_argument("--request-timeout", type=float, default=300)
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("--job-id", default="newtypes_solve")
    ap.add_argument("--provider", default="nebius")
    args = ap.parse_args(argv)
    raw_path = Path(args.raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    questions = select_questions(C.read_jsonl(Path(args.questions)), args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    done = {(r["qid"], r["model"]) for r in C.read_jsonl(raw_path) if r.get("failure") not in ("budget", "auth")}
    todo = [(q, m) for q in questions for m in models if (q["qid"], m) not in done]
    C.log_job(args.job_id, f"llm_variants solve: {len(questions)} questions x {len(models)} solvers "
              f"({', '.join(models)}), t16libs, resume-safe raw={raw_path.name}",
              "new-types-variety", f"{args.provider} API (2 solvers)", args.max_usd, f"runs/new_types/{args.job_id}.log")
    timer = C.Timer()
    left = C.check_spend_guard(args.provider, args.max_usd)
    print(f"[solve] questions={len(questions)} todo={len(todo)} max_usd={args.max_usd} "
          f"spend guard: ${left:.2f} left before 80% limit", flush=True)
    C.load_env()
    client = C.make_client(args.provider)
    budget = C.Budget(args.max_requests, args.max_usd)
    sandbox = make_sandbox(args.sandbox)
    n_ok = 0
    try:
        def work(pair):
            nonlocal n_ok
            q, m = pair
            if budget.exhausted:
                return None
            import zlib
            rec = run_one(q, m, client, args, budget, sandbox, zlib.crc32(q["qid"].encode()) % 100_000)
            C.append_jsonl(raw_path, rec)
            n_ok += 1
            if rec["failure"] is None:
                pv = rec["parsed"].get("value") if rec["parsed"] else None
                print(f"[solve] {rec['qid']} {m} {rec['kind']} calls={rec['n_tool_calls']} "
                      f"ans={json.dumps(pv)[:60]} tok={rec['prompt_tokens']}+{rec['completion_tokens']} "
                      f"usd={rec['usd']:.4f} cum=${budget.usd:.3f}", flush=True)
            else:
                print(f"[solve] {rec['qid']} {m} FAILURE={rec['failure']} {str(rec['error'])[:120]} "
                      f"cum=${budget.usd:.3f}", flush=True)
            return rec

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        sandbox.close()
    usd = budget.usd
    C.log_spend("Nebius Token Factory" if args.provider == "nebius" else args.provider, usd,
                f"llm_variants solve batch {args.job_id}: {n_ok} episodes on {len(questions)} questions [new_types]")
    C.mark_job_done(args.job_id, usd, timer.ran_min(),
                    "DONE" if not budget.exhausted else "DONE_BUDGET_CAP")
    per_ep = usd / n_ok if n_ok else 0.0
    print(json.dumps({"episodes": n_ok, "usd": round(usd, 5), "usd_per_episode": round(per_ep, 5),
                      "prompt_tokens": budget.prompt_tokens, "completion_tokens": budget.completion_tokens,
                      "reasoning_tokens": budget.reasoning_tokens, "budget_exhausted": budget.exhausted}))
    return {"episodes": n_ok, "usd": usd}


if __name__ == "__main__":
    main()
