"""Eval runner: async OpenAI-compatible client + the SAME episode loop / sandbox / grader as training (sensorbench.env).

    python -m sensorbench.eval.run_eval --base_url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 \
        --data_root DIR --split eval --seeds 0,1,2 --out /path/outdir
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sensorbench import prompts
from sensorbench.env import run_episode, turn_list
from sensorbench.eval.vllm_metrics import start_poller
from sensorbench.grader import episode_stats
from sensorbench.sandbox import (SandboxInfraError, count_kills, default_exec_slots, harden_paths, kill_verdict,
                                 limit_exec, make_sandbox)

DEFAULT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 2048}


def reasoning_tokens_of(resp: Any) -> int:
    """Reasoning tokens vLLM reports when a ``--reasoning-parser`` is active (0 without one).

    With a reasoning parser, ``usage.completion_tokens`` counts reasoning + visible answer and
    ``usage.completion_tokens_details.reasoning_tokens`` counts the reasoning part alone."""
    details = getattr(getattr(resp, "usage", None), "completion_tokens_details", None)
    return int(getattr(details, "reasoning_tokens", 0) or 0)


class ContextOverflow(Exception):
    """Prompt no longer fits the model's context: a wrong answer (episode never finished), not an infra failure."""


RETRY_BACKOFF_S = 1.5  # sleep after attempt k is RETRY_BACKOFF_S * k
# openai SDK transient error classes, matched by name so this module does not need openai to import
RETRYABLE_ERROR_NAMES = ("APIConnectionError", "APITimeoutError", "InternalServerError")


def is_context_overflow(exc: BaseException) -> bool:
    """A 400 saying the prompt exceeds the context length (the episode is scored as a wrong answer)."""
    text = str(exc).lower()
    return getattr(exc, "status_code", None) == 400 and (
        ("context" in text and ("length" in text or "token" in text))
        or ("maximum" in text and "length" in text))


def is_retryable(exc: BaseException) -> bool:
    """Transient API failure worth another attempt: connection errors, timeouts and 5xx. Everything else (4xx,
    context overflow, programming errors) fails the episode at once."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if any(c.__name__ in RETRYABLE_ERROR_NAMES for c in type(exc).__mro__):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status >= 500


def attempted_stats(messages: list[dict]) -> dict[str, Any]:
    """Tool-call and error counts of the messages a failed episode had already sent. An API or sandbox failure
    mid-episode keeps the calls made before it, so they must not be reset to zero."""
    stats = episode_stats(messages)
    return {"n_tool_calls": stats["n_tool_calls"], "n_errors": stats["n_errors"], "format_ok": False}


def heldout_templates(split: str | None = None) -> set[str]:
    if split == "unseen":  # every template in this split is a question type the warm-up models never trained on
        try:
            from sensorbench.generator.v2 import UNSEEN_TEMPLATES
            return set(UNSEEN_TEMPLATES)
        except Exception:  # generator deps missing
            return set()
    if split in (None, "eval", "fresh"):
        # the eval/fresh splits cover all 40 registered v2 types; the 7 held-out ones (3 v1 + 4 v2-only) are
        # HELDOUT_V2, so the trained vs held-out breakdown in the summary covers all of them
        try:
            from sensorbench.generator.v2 import HELDOUT_V2
            return set(HELDOUT_V2)
        except Exception:  # generator deps missing
            pass
    try:  # v1-only splits (eval_v1/fresh_v1/train): the 3 v1 held-out types
        from sensorbench.generator.templates import ALL_TEMPLATES, TRAIN_TEMPLATES
        return set(ALL_TEMPLATES) - set(TRAIN_TEMPLATES)
    except Exception:  # generator deps missing
        return set()


def forbidden_train_templates() -> set[str]:
    """Templates that must never be trained on: the v1 held-out types plus the v2 held-out types."""
    out = heldout_templates()
    try:
        from sensorbench.generator.v2 import HELDOUT_V2
        out |= set(HELDOUT_V2)
    except Exception:  # generator deps missing
        out |= {"missing.interpolation_completeness_gain_asset", "quality.longest_sentinel_aware_gap"}
    try:  # real-data templates that exist only in heldout_real (opsd.*); the generic real.* ids are shared with train_real
        from sensorbench.generator.real.templates import heldout_template_ids
        out |= set(heldout_template_ids())
    except Exception:
        out |= {"opsd.capacity_factor", "opsd.local_peak_hour"}
    return out


MIN_HELDOUT_SET = 9  # forbidden_train_templates(): 7 held-out v1/v2 ids + 2 opsd real ids; a smaller set means an import failed


def heldout_set() -> set[str]:
    """forbidden_train_templates(), refusing a set that is too small (a generator import failed and the fallback ran)."""
    out = forbidden_train_templates()
    if len(out) < MIN_HELDOUT_SET:
        raise SystemExit(f"held-out set has {len(out)} ids (< {MIN_HELDOUT_SET}): generator import failed")
    return out


def is_heldout(template, heldout: set[str]) -> bool:
    if template is None:
        raise SystemExit("episode or item without a template id")
    return str(template) in heldout or str(template).startswith("opsd.")


def tool_calls_left(messages: list[dict], max_turns: int, forced_final: bool, upto: int) -> int:
    """Tool calls the model may still make after the tool turn that ends at ``messages[upto]``.
    run_episode gives max_turns replies; the last must be the answer unless a forced final reply follows."""
    start = max((i for i in range(upto + 1) if messages[i].get("role") == "user"), default=0)  # this turn's question
    k = sum(1 for m in messages[start:upto + 1] if m.get("role") == "assistant")
    return max(0, max_turns - k - (0 if forced_final else 1))


def reminder_line(n: int) -> str:
    if n <= 0:
        return "[tool calls left: 0] No tool calls left, answer now."
    if n == 1:
        return "[tool calls left: 1] This is the last tool call. Answer after it."
    return f"[tool calls left: {n}]"


def add_turn_reminders(messages: list[dict], max_turns: int, forced_final: bool = False) -> list[dict]:
    """Copy of ``messages`` with a reminder line appended to every tool result (string content only)."""
    out = []
    for i, m in enumerate(messages):
        m = dict(m)
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + "\n" + reminder_line(tool_calls_left(messages, max_turns, forced_final, i))
        out.append(m)
    return out


def assistant_to_dict(msg: Any, keep_reasoning: bool = False) -> dict:
    # Default: reasoning_content is NOT copied; the reasoning stays hidden and is never sent back in later turns.
    # keep_reasoning (Qwen3.5 interleaved thinking: its chat template renders <think> for every assistant turn after
    # the last user turn, as the SFT data does) carries each turn's reasoning_content back into the context.
    # Grading reads only content and tool calls either way.
    calls = []
    for tc in getattr(msg, "tool_calls", None) or []:
        calls.append({"id": tc.id, "type": "function",
                      "function": {"name": tc.function.name, "arguments": tc.function.arguments}})
    out = {"content": getattr(msg, "content", None) or "", "tool_calls": calls or None}
    # vLLM's field name varies by version (reasoning_content or reasoning); read either
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if keep_reasoning and reasoning:
        out["reasoning_content"] = reasoning
    return out


# --------------------------------------------------------------------------------------------------------------
# aggregation (pure)
# --------------------------------------------------------------------------------------------------------------
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _group(records: list[dict], key: str) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[str(r[key])].append(r)
    return {k: {"accuracy": _mean(x["objective"] for x in v), "n": len(v)} for k, v in sorted(groups.items())}


def aggregate(records: list[dict], heldout: set[str] | None = None, require_kills: bool = False) -> dict:
    """``records``: one per (item, seed) with keys id, seed, template, family, tier, objective, format_ok,
    n_tool_calls, n_errors, completion_tokens, failure (None | 'api' | 'sandbox'). Failures score 0 in ``accuracy``;
    ``accuracy_excl_failures`` drops them. ``require_kills`` (run_eval's own report): every record must carry
    ``n_kills``, else no score is reported; without it, records missing ``n_kills`` give sandbox_contention 'unknown'."""
    heldout = heldout or set()
    seeds = sorted({r["seed"] for r in records})
    per_seed = {s: _mean(r["objective"] for r in records if r["seed"] == s) for s in seeds}
    vals = list(per_seed.values())
    ok = [r for r in records if not r["failure"]]
    for r in records:
        r["heldout_template"] = r["template"] in heldout
    held = [r for r in records if r["heldout_template"]]
    seen = [r for r in records if not r["heldout_template"]]
    fails: dict[str, int] = defaultdict(int)
    for r in records:
        if r["failure"]:
            fails[r["failure"]] += 1
    sessions = [r for r in records if len(r.get("turn_scores") or []) > 1]
    if all("n_kills" in r for r in records):
        kills = kill_verdict(sum(r["n_kills"] for r in records), sum(r["n_tool_calls"] for r in records))
    elif require_kills:  # rule: no score without a sandbox-kill count (CPU contention check, 2026-12-07)
        raise ValueError("aggregate: every record needs n_kills (sandbox time-limit kills); refusing to report a score")
    else:
        kills = {"sandbox_kills": None, "sandbox_kill_rate": None, "sandbox_contention": "unknown"}
    return {
        "n_items": len({r["id"] for r in records}),
        "n_episodes": len(records),
        "accuracy_mean": _mean(vals),
        "accuracy_std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        "accuracy_per_seed": per_seed,
        "accuracy_excl_failures": _mean(r["objective"] for r in ok),
        "per_family": _group(records, "family"),
        "per_tier": _group(records, "tier"),
        "per_template": _group(records, "template"),
        "heldout_templates": {"accuracy": _mean(r["objective"] for r in held), "n": len(held)},
        "seen_templates": {"accuracy": _mean(r["objective"] for r in seen), "n": len(seen)},
        "format_ok_rate": _mean(float(r["format_ok"]) for r in records),
        "avg_tool_calls": _mean(r["n_tool_calls"] for r in records),
        "avg_tool_errors": _mean(r["n_errors"] for r in records),
        "avg_completion_tokens": _mean(r["completion_tokens"] for r in records),
        "avg_reasoning_tokens": _mean(float(r.get("reasoning_tokens") or 0) for r in records),
        "failures": {"total": sum(fails.values()), **fails},
        **kills,
        **({"session_accuracy": _mean(float(r["session_correct"]) for r in sessions),
            "turn_accuracy": _mean(s for r in sessions for s in r["turn_scores"]), "n_sessions": len(sessions)}
           if sessions else {}),
    }


def format_table(summary: dict) -> str:
    def row(name, d):
        return f"  {name:<34} {d['accuracy']*100:6.1f}%  (n={d['n']})"

    lines = [f"accuracy {summary['accuracy_mean']*100:.1f}% +/- {summary['accuracy_std']*100:.1f} over seeds "
             f"{list(summary['accuracy_per_seed'])}  (episodes={summary['n_episodes']}, "
             f"excl. failures {summary['accuracy_excl_failures']*100:.1f}%)"]
    for title, key in (("family", "per_family"), ("tier", "per_tier"), ("template", "per_template")):
        lines.append(f"by {title}:")
        lines += [row(k, v) for k, v in summary[key].items()]
    lines.append(row("held-out templates", summary["heldout_templates"]))
    lines.append(row("seen templates", summary["seen_templates"]))
    lines.append(f"format_ok {summary['format_ok_rate']*100:.1f}%  tool_calls {summary['avg_tool_calls']:.2f}  "
                 f"tool_errors {summary['avg_tool_errors']:.2f}  completion_tokens {summary['avg_completion_tokens']:.0f}  "
                 f"reasoning_tokens {summary['avg_reasoning_tokens']:.0f}  "
                 f"failures {summary['failures']}")
    if summary.get("sandbox_kills") is not None:
        lines.append(f"sandbox kills {summary['sandbox_kills']} ({summary['sandbox_kill_rate']*100:.2f}% of tool calls): "
                     f"{summary['sandbox_contention']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------------------------------------------
async def run_one(client, item: dict, idx: int, seed: int, args, sandbox, pool, loop) -> tuple[dict, list[dict]]:
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens}
    state = {"tokens": 0, "reasoning_tokens": 0, "last": [], "finish": [], "reasoning": [],
             "replies": 0, "retries": 0, "api_s": 0.0}
    system_prompt = prompts.PROMPT_VARIANTS[getattr(args, "prompt_variant", "default")]
    reminder = getattr(args, "turn_reminder", False)
    force_final = getattr(args, "final_answer_on_limit", False)
    t_episode = time.monotonic()

    async def call_model(messages, tools):
        # The SDK's own retries are off (max_retries=0) so every attempt is counted here. Only transient failures
        # are retried (is_retryable); a context-length 400 is a wrong answer and is never retried.
        for attempt in range(args.retries + 1):
            t_call = time.monotonic()
            try:
                kw = {"tools": tools} if tools else {}
                thinking = getattr(args, "enable_thinking", None)
                if thinking is not None:
                    kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking == "on"}}
                resp = await client.chat.completions.create(
                    model=args.model, messages=messages, seed=seed * 100_003 + idx,
                    timeout=args.request_timeout, **kw, **sampling)
                ctok = getattr(resp.usage, "completion_tokens", 0) or 0
                state["tokens"] += ctok
                rtok = reasoning_tokens_of(resp)
                state["reasoning_tokens"] += rtok
                state["reasoning"].append(rtok)
                state["finish"].append(getattr(resp.choices[0], "finish_reason", None))
                out = assistant_to_dict(resp.choices[0].message, keep_reasoning=getattr(args, "keep_reasoning", False))
                state["replies"] += 1
                # per-reply counts for the per-turn records (run_episode reads them; they never enter the transcript)
                return {**out, "completion_tokens": ctok, "reasoning_tokens": rtok}
            except Exception as exc:  # noqa: BLE001
                if is_context_overflow(exc):
                    raise ContextOverflow(str(exc)) from exc
                if not is_retryable(exc) or attempt >= args.retries:
                    raise
                state["retries"] += 1
                await asyncio.sleep(RETRY_BACKOFF_S * (attempt + 1))
            finally:
                state["api_s"] += time.monotonic() - t_call

    def policy(messages, tools):  # runs in a worker thread; bridges to the async client
        if reminder:
            messages = add_turn_reminders(messages, args.max_turns, force_final)
        state["last"] = messages
        return asyncio.run_coroutine_threadsafe(call_model(messages, tools), loop).result()

    failure, err, forced = None, None, False
    turns: list[dict] = []
    try:
        res = await loop.run_in_executor(pool, lambda: run_episode(
            policy, item, sandbox, args.data_root, system_prompt=system_prompt, max_turns=args.max_turns,
            stateful=getattr(args, "stateful_sandbox", False), sci_libs=getattr(args, "sci_libs", False),
            keep_reasoning=getattr(args, "keep_reasoning", False), final_answer_on_limit=force_final))
        messages, objective, completed, stats, turns = res.messages, res.objective, res.completed, res.stats, res.turns
        forced = any(t["forced_final"] for t in turns)
    except ContextOverflow as exc:
        messages, objective, completed, err = state["last"], 0.0, False, f"context_overflow: {exc}"[:300]
        stats = attempted_stats(state["last"])
    except SandboxInfraError as exc:
        failure, err = "sandbox", str(exc)[:300]
        messages, objective, completed, stats = state["last"], 0.0, False, attempted_stats(state["last"])
    except Exception as exc:  # noqa: BLE001  API/other failure after retries
        failure, err = "api", f"{type(exc).__name__}: {exc}"[:300]
        messages, objective, completed, stats = state["last"], 0.0, False, attempted_stats(state["last"])
    turn_scores = [float(t["objective"]) for t in turns] or [0.0] * len(turn_list(item))
    rec = {
        "id": item["id"], "seed": seed, "template": item.get("template"), "family": item.get("family"),
        "tier": item.get("tier"), "schema_id": item.get("schema_id"), "objective": float(objective),
        "completed": bool(completed), "format_ok": bool(stats.get("format_ok")),
        "n_tool_calls": stats.get("n_tool_calls", 0), "n_errors": stats.get("n_errors", 0),
        "n_kills": count_kills(messages),
        "completion_tokens": state["tokens"], "reasoning_tokens": state["reasoning_tokens"], "failure": failure, "error": err,
        "forced_final": forced, "turn_scores": turn_scores, "session_correct": all(s >= 1.0 for s in turn_scores),
        "turns": turns, "replies": state["replies"], "retries": state["retries"],
        "wall_s": round(time.monotonic() - t_episode, 3), "api_s": round(state["api_s"], 3),
    }
    if reminder:
        messages = add_turn_reminders(messages, args.max_turns, force_final)
    messages = [dict(m) for m in messages]
    fin = iter(state["finish"])
    rfin = iter(state["reasoning"])
    for m in messages:  # one finish_reason / reasoning_tokens per completion, in order ("length" = cut off at max_tokens)
        if m.get("role") == "assistant":
            m["finish_reason"] = next(fin, None)
            m["reasoning_tokens"] = next(rfin, None)
    traj = {**rec, "forced_final": forced, "gold": item.get("answer"), "messages": messages}
    return rec, [traj]


async def run_all(args, items: list[dict], sandbox, on_done=None) -> tuple[list[dict], list[dict]]:
    """Run every (seed, item) episode. ``on_done(rec, trajs)`` is called as each episode finishes (not at the end),
    so a killed run keeps every finished episode."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), max_retries=0)
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    sem = asyncio.Semaphore(args.concurrency)
    done = {"n": 0}
    total = len(items) * len(args.seeds_list)
    t0 = time.time()
    deadline_s = getattr(args, "deadline_s", None)
    state = {"api_fail": 0, "abort": False, "deadline_hit": False}

    async def guarded(idx, item, seed):
        async with sem:
            remaining = None if not deadline_s else deadline_s - (time.time() - t0)
            if state["abort"] or (remaining is not None and remaining <= 0):
                state["deadline_hit"] |= not state["abort"]
                return None  # not started: dropped from the (partial) results
            try:
                out = await asyncio.wait_for(run_one(client, item, idx, seed, args, sandbox, pool, loop), remaining)
            except asyncio.TimeoutError:
                state["deadline_hit"] = True
                return None  # in flight at the deadline: dropped
        done["n"] += 1
        rec = out[0]
        if rec["failure"] == "api":
            state["api_fail"] += 1
        if done["n"] >= min(10, total) and state["api_fail"] == done["n"]:
            state["abort"] = True  # every episode so far died at the API: the server is dead, stop spending time
        if on_done is not None:
            on_done(*out)
        print(f"[ep] {rec['id']} seed={rec['seed']} wall_s={rec['wall_s']:.1f} replies={rec['replies']} "
              f"tool_calls={rec['n_tool_calls']} tokens={rec['completion_tokens']} retries={rec['retries']} "
              f"objective={rec['objective']:.0f} failure={rec['failure'] or '-'}", flush=True)
        if done["n"] % 10 == 0 or done["n"] == total:
            print(f"[eval] {done['n']}/{total} episodes, {time.time()-t0:.0f}s", flush=True)
        return out

    results = await asyncio.gather(*(guarded(i, it, s) for s in args.seeds_list for i, it in enumerate(items)))
    pool.shutdown(wait=False, cancel_futures=True)
    results = [r for r in results if r is not None]
    run_all.status = {"planned": total, "completed": len(results), "partial": len(results) < total,
                      "deadline_hit": state["deadline_hit"], "server_dead": state["abort"]}
    return [r for r, _ in results], [t for _, ts in results for t in ts]


def sandbox_selfcheck(sandbox, items: list[dict], data_root) -> tuple[bool, str]:
    """Episode-free probe: import pandas, read one data file of the first item, print its shape. Returns (ok, message)."""
    from sensorbench.env import load_task_files
    t0 = time.time()
    try:
        files = load_task_files(items[0].get("files"), data_root) if items else {}
        name = next(iter(files), None)
        code = "import pandas as pd\nprint('pandas', pd.__version__)\n"
        if name:
            code += f"print({name!r}, pd.read_csv({name!r}).shape)\n"
        session = sandbox.open_session(files)
        try:
            res = session.run(code, timeout=60.0)
        finally:
            session.close()
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc} ({time.time()-t0:.1f}s)"
    ok = res.ok and "(" in res.stdout and (name is None or name in res.stdout)
    return ok, f"{res.render()!r} rc={res.returncode} timed_out={res.timed_out} ({time.time()-t0:.1f}s)"


class TrajectorySink:
    """Appends each finished episode's trajectories to trajectories.jsonl and flushes, so a kill keeps every episode
    that finished before it. Call it as ``on_done``; ``close`` at the end of the run."""

    def __init__(self, path: Path):
        self._f = path.open("w")

    def __call__(self, rec: dict, trajs: list[dict]) -> None:
        for t in trajs:
            self._f.write(json.dumps(t, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def parse_only_ids(spec: str) -> set[str] | None:
    """``--only_ids``: comma-separated item ids, or ``@FILE`` with one id per line. Empty means no filter."""
    spec = spec.strip()
    if not spec:
        return None
    if spec.startswith("@"):
        ids = [line.strip() for line in Path(spec[1:]).read_text().splitlines() if line.strip()]
    else:
        ids = [s.strip() for s in spec.split(",") if s.strip()]
    if not ids:
        raise SystemExit("--only_ids: no item ids given")
    return set(ids)


def load_items(path: Path, n: int | None, offset: int = 0, templates: set[str] | None = None,
               split: str | None = None, only_ids: set[str] | None = None) -> list[dict]:
    """Skip the first ``offset`` items, keep only ``templates`` (if given) and ``only_ids`` (if given; every id must
    exist, so a rerun cannot silently drop one), then take the first ``n``.
    On the train split, held-out templates are refused (and never returned)."""
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if split in ("train", "train_real"):
        banned = forbidden_train_templates()
        if templates and templates & banned:
            raise SystemExit(f"refusing held-out templates for train: {sorted(templates & banned)}")
        items = [it for it in items if it.get("template") not in banned]
    items = items[offset:]
    if templates:
        items = [it for it in items if it.get("template") in templates]
    if only_ids:
        found = {it["id"] for it in items}
        missing = sorted(only_ids - found)
        if missing:
            raise SystemExit(f"--only_ids: {len(missing)} id(s) not among the selected items, e.g. {missing[:3]}")
        items = [it for it in items if it["id"] in only_ids]
    return items[:n] if n else items


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_root", required=True, help="dir with <split>.jsonl and files/")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--items", default=None, help="jsonl path (default <data_root>/<split>.jsonl)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0, help="skip the first K items (train split: e.g. 2000 = past the sft pool)")
    ap.add_argument("--templates", default="", help="comma-separated template ids: only items of these templates "
                    "(held-out templates are refused for --split train)")
    ap.add_argument("--only_ids", default="", help="run only these item ids: comma-separated, or @FILE (one id per line); "
                    "each id must exist among the selected items")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True, help="output dir (outside the repo)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max_turns", type=int, default=8)
    ap.add_argument("--prompt_variant", choices=sorted(prompts.PROMPT_VARIANTS), default="default")
    ap.add_argument("--turn_reminder", action="store_true", help="append '[tool calls left: N]' to every tool result")
    ap.add_argument("--final_answer_on_limit", action="store_true",
                    help="if the tool-call limit is hit without an answer, ask once more with tools disabled")
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("--sandbox_slots", type=int, default=None,
                    help="max sandbox calls executing at once (0 = no cap); default SB_SANDBOX_SLOTS, else CPUs - 2. "
                    "Episodes still run --concurrency at once; only code execution queues, outside the 10 s timer")
    ap.add_argument("--stateful_sandbox", action="store_true",
                    help="persistent notebook-style python session per episode (variables/imports survive between calls)")
    ap.add_argument("--sci_libs", action="store_true",
                    help="tool description says scipy/statsmodels/scikit-learn are available (needs --stateful_sandbox and the libs installed)")
    ap.add_argument("--temperature", type=float, default=DEFAULT_SAMPLING["temperature"])
    ap.add_argument("--top_p", type=float, default=DEFAULT_SAMPLING["top_p"])
    ap.add_argument("--max_tokens", type=int, default=DEFAULT_SAMPLING["max_tokens"])
    ap.add_argument("--retries", type=int, default=2, help="extra attempts per model call on connection errors, timeouts "
                    "and 5xx (never on a context-length 400)")
    ap.add_argument("--metrics_every_s", type=float, default=30.0,
                    help="poll the vLLM /metrics endpoint this often and log queue, KV, token rates (0 disables)")
    ap.add_argument("--request_timeout", type=float, default=300)
    ap.add_argument("--deadline_s", type=float, default=6600, help="stop starting/continuing episodes after this many "
                    "seconds and write partial results (competition cap is 2 h = 7200 s); 0 disables")
    ap.add_argument("--max_api_fail_rate", type=float, default=0.2, help="exit non-zero above this API-failure fraction")
    ap.add_argument("--keep_reasoning", action="store_true",
                    help="send each earlier assistant turn's reasoning_content back in later requests (interleaved thinking)")
    ap.add_argument("--enable_thinking", choices=("on", "off"), default=None,
                    help="hybrid-thinking switch sent as chat_template_kwargs.enable_thinking (unset = chat template default)")
    args = ap.parse_args(argv)
    args.seeds_list = [int(s) for s in args.seeds.split(",") if s.strip()]

    data_root = Path(args.data_root)
    sel_templates = {t.strip() for t in args.templates.split(",") if t.strip()}
    items = load_items(Path(args.items) if args.items else data_root / f"{args.split}.jsonl", args.n,
                       args.offset, sel_templates or None, args.split, parse_only_ids(args.only_ids))
    if not items:
        sys.exit("[eval] no items selected (check --offset/--templates)")
    sandbox = make_sandbox(args.sandbox)
    backend = getattr(sandbox, "name", type(sandbox).__name__)
    if args.sandbox_slots is None:
        args.sandbox_slots = default_exec_slots()
    sandbox = limit_exec(sandbox, args.sandbox_slots)
    print(f"[eval] model={args.model} items={len(items)} seeds={args.seeds_list} sandbox={backend} "
          f"sandbox_slots={args.sandbox_slots or 'uncapped'} concurrency={args.concurrency}", flush=True)
    if backend == "uidjail" and os.geteuid() == 0:
        harden_paths(data_root)  # jail uid must not read other items' CSVs / answers

    ok, msg = sandbox_selfcheck(sandbox, items, data_root)
    print(f"[eval] sandbox self-check {'OK' if ok else 'FAILED'}: {msg}", flush=True)
    if not ok:
        sandbox.close()
        print("[eval] aborting before any model request: the sandbox is broken", file=sys.stderr, flush=True)
        sys.exit(3)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sink = TrajectorySink(out / "trajectories.jsonl")
    stop_metrics = start_poller(args.base_url, args.metrics_every_s) if args.metrics_every_s > 0 else None
    try:
        records, _ = asyncio.run(run_all(args, items, sandbox, on_done=sink))
    finally:
        if stop_metrics is not None:
            stop_metrics.set()
        sink.close()
        sandbox.close()
    status = dict(getattr(run_all, "status", {}))

    summary = aggregate(records, heldout_templates(args.split), require_kills=True)
    n_api = sum(1 for r in records if r["failure"] == "api")
    api_rate = n_api / len(records) if records else 1.0
    status["api_fail_rate"] = api_rate
    status["sandbox_contention"] = summary["sandbox_contention"]
    if isinstance(getattr(sandbox, "stats", None), dict):
        status["sandbox_max_slot_wait_s"] = round(sandbox.stats["max_wait_s"], 2)
    status["ok"] = (bool(records) and not status.get("server_dead") and api_rate <= args.max_api_fail_rate
                    and summary["sandbox_contention"] != "failed")
    conditions = {"model": args.model, "split": args.split, "n": len(items), "offset": args.offset, "templates": sorted(sel_templates), "seeds": args.seeds_list,
                  "max_turns": args.max_turns, "temperature": args.temperature, "top_p": args.top_p,
                  "max_tokens": args.max_tokens, "prompt_variant": args.prompt_variant, "turn_reminder": args.turn_reminder,
                  "final_answer_on_limit": args.final_answer_on_limit, "sandbox_backend": backend, "stateful_sandbox": args.stateful_sandbox, "sci_libs": args.sci_libs, "concurrency": args.concurrency,
                  "sandbox_slots": args.sandbox_slots,
                  "deadline_s": args.deadline_s, "system_prompt_sha": hashlib.sha256(prompts.PROMPT_VARIANTS[args.prompt_variant].encode()).hexdigest()[:12]}
    result = {"conditions": conditions, "summary": summary, "status": status}
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(format_table(summary))
    print(f"[eval] wrote {out/'result.json'} and trajectories.jsonl")
    if summary["sandbox_contention"] != "ok":
        print(f"[eval] WARNING: sandbox {summary['sandbox_contention']}: {summary['sandbox_kills']} time-limit kills = "
              f"{summary['sandbox_kill_rate']:.1%} of tool calls (CPU contention? lower --sandbox_slots)",
              file=sys.stderr, flush=True)
    if not status["ok"]:
        print(f"[eval] FAILED: server_dead={status.get('server_dead')} api_fail_rate={api_rate:.0%} "
              f"(max {args.max_api_fail_rate:.0%}); partial={status.get('partial')}", file=sys.stderr, flush=True)
    compact = {"conditions": conditions, "status": status, "summary": {k: v for k, v in summary.items() if k != "per_template"}}
    print("RESULT_JSON: " + json.dumps(compact, default=str, separators=(",", ":")), flush=True)
    return result


if __name__ == "__main__":
    _res = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # os._exit: episodes abandoned at the deadline may still be blocked in worker threads; don't wait for them
    os._exit(0 if _res["status"]["ok"] else 2)
