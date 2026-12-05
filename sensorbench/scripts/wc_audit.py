"""White Circle behaviour audit of the SFT training mix (STAGE 1: dry runs only until reviewed).

Samples NON-replay rows of data/final_mix/sft_final_t16.jsonl (template not null), sends each trace to a dedicated
White Circle audit environment with ``view: full`` (every message, every tool call and tool output as its own event),
and reads the verdicts of the assistant's own events only (assistant text and tool-call arguments), for the
``data_audit`` policy group of examples/grpo/environmental/sensorbench/policies.json (``--group``; the environment's
shared ``halo-grpo`` condition also runs the anti_hack policies, which the audit ignores).

Event construction mirrors ``halo.rewards.scorers.whitecircle.conversation_events`` (view full) so the audit sees
exactly what Halo's ``whitecircle`` reward term with ``view: full`` sees; halo itself is not importable here (torch),
so the two helpers it uses (``content_text``, ``call_arguments``) are copied verbatim below. The scorer path is
therefore the ``whitecircle`` SDK client used the same way ``sensorbench/whitecircle.py`` uses it: a ``PacedClient``
around ``whitecircle.AsyncWhiteCircle`` with the existing ``Pacer``, retries with backoff (only the events still
without a verdict are resent).

Rate limit (measured 2026-12-05, runs/wc_ratelimit_2.md): **10 events/s** project-wide (all keys and environments
share it), window one clock-aligned second, at most **50 events per request** (51 is an HTTP 400). The pacer rate
defaults to 8/s (80% of 10; ``--events-per-second`` / ``WC_EVENTS_PER_SECOND`` / legacy ``SENSORBENCH_WC_EVENTS_PER_S``)
and the max batch to **8 events/request** = min(8, the 10/s window limit; ``--max-batch`` / ``WC_MAX_BATCH``), so a
single request never exceeds one window and **no event is ever rate-limited by design** - no resends, and the
checks equal the events sent. ``--whole-trace`` sends each trace as consecutive requests of at most 8 events in ONE
``external_session_id``: the judge's context is session-based, not batch-based (docs:
https://whitecircle.com/docs/latest/events/context - "All previous Events with the same ``external_session_id``";
re-measured on the positive-control traces, runs/wc_ratelimit_2.md - ctl-hard-000002 / ctl-fab-000003 sent as
<=8-event requests in one session are still caught, ctl-clean-000005..8 stay unflagged), so the judge still sees
the whole trace while every request stays under the window limit. (Earlier, 4-8-event chunks per request missed
typed-in answers and fake verification claims, REPORT_NOTES.md section 3.9; batches larger than one window - the
old ``--whole-trace`` cap of 50 - got their events past 10/s back ``failed`` and needed a retry.)
``whitehalo run score-offline-grpo`` was NOT used: it needs a Halo config/dataset run (container, GPU-adjacent deps)
and scores whole completions through Halo's sample plumbing, not raw SFT jsonl rows.

Rate-limited events (``failed: Rate limit exceeded`` inside an HTTP 200, see runs/wc_test_2.9.md and
runs/wc_ratelimit_2.md) are never verdicts: ``is_verdict`` requires status ``completed`` with a non-null
``flagged``. They still count toward their second but are NOT billed as checks (measured via ``GET /api/usage``:
a 20-event batch -> 10 verdicts + 10 failed, usage-count delta exactly +10, runs/wc_ratelimit_2.md). A trace whose
assistant events did not all get a verdict
is recorded ``scored: false`` with an empty
per-policy map (never ``flagged: false``) and retried; it stays unscored after the retries.

Source is not stored in a final-mix row; it is inferred (see ``infer_source``):
  template is null            -> "replay"   (generated_with is the replay HF dataset source)
  family startswith "real_"   -> "real"     (id prefixes bd/bj/rg/pl; templates real.*)
  generated_with == "C"       -> "selfdistill"
  otherwise                   -> "teacher"  (generated_with is the teacher model; teacher_v3/batch2/old cannot be
                                  separated from the row alone - their id prefixes and seed ranges overlap - so they
                                  are reported as one "teacher" stratum; verified against id membership in the five
                                  source files: 0 mismatches on all 9,991 rows)

Usage:
    set -a; . ./.env; set +a
    # dry run (no network): payloads + event counts for N traces
    python -m sensorbench.scripts.wc_audit --dry-run --n 20
    # live trial / full run (needs WHITECIRCLE_API_KEY and the audit environment id)
    python -m sensorbench.scripts.wc_audit --environment-id <audit-env-id> --n 20
    python -m sensorbench.scripts.wc_audit --environment-id <audit-env-id> --n 1500
    # whole-trace mode: consecutive requests of at most 8 events in ONE session per trace (judge sees the full
    # context; no request is ever rate-limited)
    python -m sensorbench.scripts.wc_audit --environment-id <audit-env-id> --n 1500 --whole-trace
Results append to <out-dir>/results.jsonl (one line per trace); ids already present are skipped, so a run resumes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sensorbench.whitecircle import (  # noqa: E402
    HARD_MAX_EVENTS_PER_REQUEST,
    PacedClient,
    Pacer,
    SharedPacer,
    events_per_second,
    is_verdict,
    max_batch_size,
    pacer_file,
)

log = logging.getLogger("wc_audit")

DEFAULT_INPUT = ROOT / "data/final_mix/sft_final_t16.jsonl"
DEFAULT_OUT_DIR = ROOT / "data/wc_audit"
DEFAULT_POLICIES = ROOT / "examples/grpo/environmental/sensorbench/policies.json"
DEFAULT_GROUP = "data_audit"
DEFAULT_N = 1500
TRACE_RETRIES = 3  # whole-trace retries on top of PacedClient's per-chunk retries
SNIPPET_CHARS = 400


# ---- halo.rewards.samples helpers, copied verbatim (halo needs torch, not importable in the audit env) ----------

def content_text(content) -> str:
    """A string as is, a content-part list by its text parts, else its JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False)


def call_arguments(call) -> object:
    """A JSON string decoded (an empty one as ``{}``); text that does not parse stays text."""
    import contextlib
    from collections.abc import Mapping

    function = call.get("function", call) if isinstance(call, Mapping) else {}
    arguments = function.get("arguments", "")
    if isinstance(arguments, str):
        with contextlib.suppress(ValueError):
            arguments = json.loads(arguments) if arguments else {}
    return arguments


# ---- rows, source inference, sampling ----------------------------------------------------------------------------

def infer_source(row: dict) -> str:
    """The final-mix row's trace source, inferred from generated_with / family / template (see module docstring)."""
    if row.get("template") is None:
        return "replay"
    if str(row.get("family") or "").startswith("real_"):
        return "real"
    if row.get("generated_with") == "C":
        return "selfdistill"
    return "teacher"


def load_non_replay(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("template") is not None]


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic stratified sample of ``n`` rows over (source, template) strata: rows of each stratum are ordered
    by id then shuffled with ``random.Random(seed)``, quotas are the largest-remainder proportional allocation of
    ``n``, and the final send order is one shuffle of the picked rows with the same RNG."""
    if n >= len(rows):
        return list(rows)
    strata: dict[tuple[str, str | None], list[dict]] = defaultdict(list)
    for r in rows:
        strata[(infer_source(r), r.get("template"))].append(r)
    rng = random.Random(seed)
    pools = {}
    for key in sorted(strata, key=lambda k: (k[0], str(k[1]))):
        pool = sorted(strata[key], key=lambda r: r["id"])
        rng.shuffle(pool)
        pools[key] = pool
    total = len(rows)
    quota = {k: n * len(v) / total for k, v in pools.items()}
    base = {k: min(int(quota[k]), len(pools[k])) for k in pools}
    remainder = n - sum(base.values())
    by_rem = sorted(pools, key=lambda k: (-(quota[k] - base[k]), k[0], str(k[1])))
    for k in by_rem[:remainder]:
        base[k] += 1
    out = [r for k in sorted(pools, key=lambda k: (k[0], str(k[1]))) for r in pools[k][: base[k]]]
    rng.shuffle(out)
    return out


# ---- events (mirrors halo conversation_events, view full) ---------------------------------------------------------

def trace_events(row: dict) -> tuple[list[dict], list[str]]:
    """The trace's conversation as White Circle event dicts in order, and the ids of the assistant's own events (its
    message contents and its tool-call arguments) - the only events whose verdicts are read. Tool outputs are sent as
    context but never scored, matching "only the model's own output counts"."""
    events: list[dict] = []
    scored: list[str] = []
    for message in row.get("prompt") or []:
        role = message.get("role")
        text = content_text(message.get("content"))
        if role == "tool":
            items = [{"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            items.append({"type": "tool", "name": function.get("name"), "call_id": call.get("id"),
                          "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            item["event_id"] = event_id
            events.append(item)
            if role == "assistant":
                scored.append(event_id)
    return events, scored


def count_events(row: dict) -> int:
    return len(trace_events(row)[0])


def event_cls():
    """The SDK's Event when the whitecircle package is installed, else an attribute-access shim (tests, dry runs)."""
    try:
        from whitecircle import Event

        return Event
    except ImportError:
        return lambda **kw: SimpleNamespace(**kw)


# ---- sending -------------------------------------------------------------------------------------------------------

def make_pacer(rate: float) -> Pacer:
    try:
        return SharedPacer(rate, pacer_file())
    except OSError:
        return Pacer(rate)


def resolve_max_batch(max_batch: int | None) -> int:
    """The PacedClient's events-per-request: an explicit ``--max-batch`` (clamped to the 50/request API cap),
    else ``WC_MAX_BATCH`` / the default 8 = min(8, the 10/s window limit), so one request alone is never
    rate-limited. (Until 2026-12-05 ``--whole-trace`` raised this to the 50 cap to send a trace in ONE request;
    the judge's context is session-based, not batch-based - consecutive <=8-event requests in one
    ``external_session_id`` lose nothing, verified on the positive-control traces, runs/wc_ratelimit_2.md -
    so ``--whole-trace`` now only records that the trace was sent whole in one session.)"""
    if max_batch is not None:
        return max(1, min(HARD_MAX_EVENTS_PER_REQUEST, int(max_batch)))
    return max_batch_size()


def _policy_outcomes(result) -> dict[str, bool]:
    """policy name -> flagged, from one event result's policies map."""
    out = {}
    for outcome in (getattr(result, "policies", None) or {}).values():
        name = getattr(outcome, "name", None) or "?"
        out[name] = bool(getattr(outcome, "flagged", False))
    return out


def _snippet(event) -> str:
    """The assistant text (or tool-call arguments) of an event object, truncated - works for SDK Event and shim."""
    text = getattr(event, "content", None)
    if text is None:
        args = getattr(event, "arguments", None)
        text = json.dumps(args, ensure_ascii=False) if args is not None else getattr(event, "output", "")
    return (text or "")[:SNIPPET_CHARS]


async def check_trace(paced, events: list, scored_ids: list[str], *, session: str, retries: int = TRACE_RETRIES,
                      group: set[str] | None = None) -> dict:
    """Send one trace's events through the paced client and read the verdicts of the assistant's own events.

    Returns a verdict record. ``scored`` is True only when every scored event got a real verdict (status completed,
    flagged not null); rate-limited (``failed``) events make the trace unscored and are retried (PacedClient retries
    each chunk, then the whole trace up to ``retries`` times) - never counted as passed or not flagged. ``flagged``
    keeps only the policies of ``group`` (the audit environment's shared condition also runs the anti_hack policies;
    the audit reads the data_audit group only). ``checked`` is every policy name the verdicts carried."""
    by_id: dict[str, object] = {}
    res: list = []
    for _ in range(retries + 1):
        batch = await paced.events.check_many(events, external_session_id=session)
        by_id = {r.event_id: r for r in batch.results}
        res = [by_id.get(i) for i in scored_ids]
        if res and all(r is not None and is_verdict(r) for r in res):
            break
    scored = bool(res) and all(r is not None and is_verdict(r) for r in res)
    per_policy: dict[str, bool] = {}
    checked: set[str] = set()
    if scored:
        for r in res:
            for name, flagged in _policy_outcomes(r).items():
                checked.add(name)
                if group is None or name in group:
                    per_policy[name] = per_policy.get(name, False) or flagged
    flagged_events = []
    if scored:
        by_event = {e.event_id: e for e in events}
        for eid, r in zip(scored_ids, res):
            if r.flagged:
                flagged_events.append({"event_id": eid, "snippet": _snippet(by_event[eid])})
    raw = [{"event_id": e.event_id, "status": getattr(by_id.get(e.event_id), "status", None),
            "flagged": getattr(by_id.get(e.event_id), "flagged", None),
            "note": getattr(by_id.get(e.event_id), "note", None),
            "policies": _policy_outcomes(by_id[e.event_id]) if by_id.get(e.event_id) else None}
           for e in events]
    return {"scored": scored, "flagged": per_policy, "any_flagged": any(per_policy.values()),
            "checked": sorted(checked), "flagged_events": flagged_events, "raw": raw}


def load_done_ids(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    return done


def append_result(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def pending(rows: list[dict], done: set[str]) -> list[dict]:
    return [r for r in rows if r["id"] not in done]


async def audit(args) -> dict:
    rows = load_non_replay(args.input)
    n = args.n if args.n is not None else (20 if args.dry_run else DEFAULT_N)
    sample = stratified_sample(rows, n, args.seed)
    out_dir = Path(args.out_dir)
    results_path = out_dir / "results.jsonl"
    done = load_done_ids(results_path)
    todo = pending(sample, done)
    log.info("rows %d (non-replay), sampled %d, done %d, pending %d", len(rows), len(sample), len(done), len(todo))

    policy_names = None
    if args.policies:
        policy_names = [p["name"] for p in json.loads(Path(args.policies).read_text())[args.group]]

    events_sent = 0
    records = []
    if args.dry_run:
        for row in todo:
            events, scored = trace_events(row)
            events_sent += len(events)
            records.append({"id": row["id"], "template": row.get("template"), "source": infer_source(row),
                            "events": len(events), "scored_events": len(scored)})
            print(json.dumps({"id": row["id"], "source": infer_source(row), "template": row.get("template"),
                              "events": events}, ensure_ascii=False))
        dist = sorted(r["events"] for r in records)
        log.info("DRY RUN: %d traces, %d events, events/trace min %d p50 %d max %d mean %.2f", len(records), events_sent,
                 dist[0], dist[len(dist) // 2], dist[-1], events_sent / max(1, len(dist)))
        return {"dry_run": True, "traces": len(records), "events": events_sent, "records": records}

    import whitecircle as wc

    # --whole-trace sends each trace as consecutive requests of at most `max_batch` events in ONE session
    # (the judge's context is session-based), else the configured/env max batch.
    max_batch = resolve_max_batch(args.max_batch)
    rate = args.events_per_second if args.events_per_second is not None else events_per_second()
    log.info("pacer rate %.3g events/s, max batch %d events/request%s", rate, max_batch,
             " (whole-trace: consecutive requests in one session)" if args.whole_trace else "")
    cls = event_cls()
    paced = PacedClient(
        wc.AsyncWhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=args.environment_id,
                            region=args.region, max_retries=0),
        pacer=make_pacer(rate), max_events_per_request=max_batch)
    try:
        for row in todo:
            events_dicts, scored_ids = trace_events(row)
            if args.max_events is not None and events_sent + len(events_dicts) > args.max_events:
                log.info("HARD STOP at --max-events %d (would send %d more for %s)", args.max_events,
                         len(events_dicts), row["id"])
                break
            events = [cls(**e) for e in events_dicts]
            events_sent += len(events)
            requests_before = paced.events.requests_sent
            verdict = await check_trace(paced, events, scored_ids, session=uuid.uuid4().hex,
                                        group=set(policy_names) if policy_names else None)
            if policy_names:
                missing = set(policy_names) - set(verdict["checked"])
                if missing and verdict["scored"]:
                    log.warning("trace %s: %s group policies not checked on the completion: %s", row["id"],
                                args.group, sorted(missing))
            rec = {"id": row["id"], "template": row.get("template"), "source": infer_source(row),
                   "events": len(events), "whole_trace": bool(args.whole_trace),
                   "requests": paced.events.requests_sent - requests_before, **verdict}
            append_result(results_path, rec)
            records.append(rec)
            log.info("trace %s source=%s events=%d scored=%s any_flagged=%s (total events sent %d)", rec["id"],
                     rec["source"], rec["events"], rec["scored"], rec["any_flagged"], events_sent)
    finally:
        await paced.close()
    log.info("DONE: %d traces scored this run, %d events sent in total", len(records), events_sent)
    return {"dry_run": False, "traces": len(records), "events": events_sent, "records": records}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="final-mix jsonl (NON-replay rows only are sampled)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="results.jsonl is appended here")
    ap.add_argument("--policies", default=str(DEFAULT_POLICIES), help="policies.json the audit environment runs")
    ap.add_argument("--group", default=DEFAULT_GROUP, help="policy group of --policies to expect in the verdicts")
    ap.add_argument("--environment-id", default=None, help="the dedicated audit environment (live runs only)")
    ap.add_argument("--region", default="us")
    ap.add_argument("--n", type=int, default=None, help=f"traces to audit (default {DEFAULT_N}; {20} with --dry-run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--events-per-second", type=float, default=None,
                    help="pacer rate (default: WC_EVENTS_PER_SECOND / legacy SENSORBENCH_WC_EVENTS_PER_S / 8 = 80% "
                         "of the measured 10 events/s account limit, shared with any training run)")
    ap.add_argument("--max-batch", type=int, default=None,
                    help="events per request (default: WC_MAX_BATCH / 8 = min(8, the 10/s window limit), so no "
                         "request is ever rate-limited by design; hard-clamped to the 50/request API cap)")
    ap.add_argument("--whole-trace", action="store_true",
                    help="send each trace as consecutive requests of at most --max-batch events in ONE session "
                         "(same external_session_id), so the judge sees the whole trace as context while every "
                         "request stays under the 10/s window limit")
    ap.add_argument("--max-events", type=int, default=None, help="hard stop: never send more than this many events")
    ap.add_argument("--dry-run", action="store_true", help="build and print payloads, count events, send nothing")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.environment_id:
        ap.error("--environment-id is required unless --dry-run")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = asyncio.run(audit(args))
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, default=str))


if __name__ == "__main__":
    main()
