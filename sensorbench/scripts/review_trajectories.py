"""Label failed SensorBench episodes with a root-cause taxonomy using an OpenAI-compatible API (Nebius or Mistral).

Replaces Claude agents reading failure dumps. Inputs: run_eval trajectories.jsonl files and/or compact dump .txt files
(or directories of them). Output: labels CSV (same columns as runs/failure_review/labels_unseen_C.csv) + markdown summary.
Hard caps: --max-requests and --max-usd (estimated from token usage); --dry-run prints the estimate and first prompt only.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/"
MISTRAL_URL = "https://api.mistral.ai/v1"
PROVIDERS = {
    "nebius": dict(url=NEBIUS_URL, model="deepseek-ai/DeepSeek-V4.1-Flash-1017", key="NEBIUS_API_KEY", price=(0.30, 1.20)),
    "mistral": dict(url=MISTRAL_URL, model="mistral-large-latest", key="MISTRAL_API_KEY", price=(2.0, 6.0)),
}
CSV_COLS = ["model", "id", "template", "tier", "primary", "secondary", "wasted_turns", "best_fix", "evidence"]
CAUSES = {
    "P1": "stateless-assumption: code assumes variables/imports from an earlier call still exist (fresh process, NameError)",
    "P2": "repeated-inspection: keeps re-printing the same checks/heads and never computes the answer",
    "P3": "error-loop: repeats the same failing code or traceback without changing approach",
    "P4": "had-answer-no-commit: the correct value was printed in a tool output but no FINAL_ANSWER was given",
    "P5": "wrong-interpretation: computed something other than what the question asks (ordering, units, what is counted)",
    "P6": "pandas-semantics: misuse of pandas behaviour (rolling/apply, dtypes, dedupe/fill order, groupby, tz)",
    "P7": "data-trap-missed: blanks, NaN, sentinels, duplicates, flat-lines or similar traps in the data were not handled",
    "P8": "answer-format: right computation but FINAL_ANSWER malformed, wrong type/unit, or not matching the printed output",
    "P9": "question-or-gold-suspect: the question is ambiguous or the gold value looks wrong",
    "P10": "sandbox/env issue: tool call written as plain text, timeout, tool infrastructure failure",
    "P11": "other",
}
FIXES = ["prompt", "more_turns", "forced_final_answer", "stateful_sandbox", "more_training_data_for_this_type",
         "generator_fix", "unclear"]
SYSTEM = (
    "You are a failure analyst for SensorBench, where a small model answers one question about sensor CSV files by "
    "calling a python tool (a fresh process per call, at most 8 tool calls) and ends with `FINAL_ANSWER: {json}`.\n"
    "You get one failed episode. Pick the single best root cause (primary), optional secondary causes, the number of "
    "wasted tool turns, the best fix, and one short evidence sentence.\n"
    "Root causes:\n" + "\n".join(f"- {k} {v}" for k, v in CAUSES.items()) + "\n"
    "best_fix options: " + ", ".join(FIXES) + ".\n"
    "Reply with ONLY strict JSON: {\"primary\": \"P1\"-\"P11\", \"secondary\": [codes], \"wasted_turns\": int, "
    "\"best_fix\": one option, \"evidence\": short string}. No prose, no code fences."
)

# ---- compaction (copied from runs/failure_review/extract.py) ----
HEAD, TAIL, TRUNC_AT = 1200, 300, 1500
FINAL_RE = re.compile(r"^\s*FINAL_ANSWER:\s*(.*\S)\s*$", re.M)


def final_answer(msgs):
    for m in reversed(msgs):
        if m["role"] == "assistant" and m.get("content"):
            hits = FINAL_RE.findall(m["content"])
            if not hits:
                return None, None
            raw = hits[-1]
            try:
                return raw, json.loads(raw)
            except Exception:  # noqa: BLE001
                return raw, None
    return None, None


def tool_texts(msgs):
    return [m.get("content") or "" for m in msgs if m["role"] == "tool"]


def gold_value(gold):
    return gold.get("value") if isinstance(gold, dict) else gold


def gold_patterns(gold):
    g = gold_value(gold)
    if isinstance(g, bool) or g is None:
        return []
    if isinstance(g, int):
        forms = [str(g)]
    elif isinstance(g, float):
        forms = [repr(g)] + [f"{g:.{d}f}" for d in (1, 2, 3)]
    elif isinstance(g, str):
        forms = [g]
    else:
        return []
    return [re.compile(r"(?<![\w.])" + re.escape(f) + r"(?!\d)", re.I) for f in dict.fromkeys(forms) if f]


def gold_hits(msgs, pats):
    return sum(1 for t in tool_texts(msgs) if any(p.search(t) for p in pats)) if pats else 0


def turn_code(msg):
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        raw = fn.get("arguments", "")
        code = raw
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(args, dict):
                code = args.get("code", raw)
        except Exception:  # noqa: BLE001
            pass
        if not isinstance(code, str):
            code = json.dumps(code)
        out.append((fn.get("name", "?"), code))
    return out


def trunc(text):
    if len(text) <= TRUNC_AT:
        return text
    return text[:HEAD] + f"\n...[{len(text) - HEAD - TAIL} chars omitted]...\n" + text[-TAIL:]


def render_dump(rec) -> str:
    """Compact text for one episode (same layout as extract.write_dump)."""
    msgs = rec["messages"]
    user_m = next(m for m in msgs if m["role"] == "user")
    raw_final, _ = final_answer(msgs)
    n_calls = sum(len(m.get("tool_calls") or []) for m in msgs if m["role"] == "assistant")
    parts = [f"id: {rec['id']}", f"template: {rec.get('template')}", f"tier: {rec.get('tier')}",
             f"gold: {json.dumps(rec.get('gold'))}", f"n_tool_calls: {n_calls}", f"n_errors: {rec.get('n_errors')}",
             f"tool_outputs_containing_gold: {gold_hits(msgs, gold_patterns(rec.get('gold')))}",
             f"final_answer: {raw_final if raw_final else '(none)'}",
             f"failure: {rec.get('failure')}   error: {rec.get('error')}", "", "=== QUESTION ===", user_m["content"], ""]
    turn = 0
    for m in msgs:
        if m["role"] == "assistant":
            turn += 1
            parts.append(f"=== TURN {turn} assistant ===")
            text = (m.get("content") or "").strip()
            if text:
                parts += ["[assistant text]", text]
            codes = turn_code(m)
            for name, code in codes:
                parts += [f"[code sent: {name}]", code.rstrip("\n")]
            if not codes:
                parts.append("(no tool call this turn)")
            parts.append("")
        elif m["role"] == "tool":
            t = m.get("content") or ""
            parts += [f"[tool output, {len(t)} chars]", trunc(t), ""]
    return "\n".join(parts).rstrip() + "\n"


# ---- loading ----
def parse_header(text: str) -> dict:
    h = {}
    for line in text.splitlines()[:12]:
        k, _, v = line.partition(": ")
        if k in ("id", "template", "tier"):
            h[k] = v.strip()
    return h


def load_episodes(paths, include_all=False, model_tag="C"):
    """List of dicts {model,id,template,tier,text}. Failed = objective != 1 (dump files are failures by construction)."""
    eps = []
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*")) if p.is_dir() else [p]
    for f in files:
        if f.suffix == ".jsonl":
            tag = f.parent.name if f.parent.name in ("A", "B", "C", "D") else model_tag
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("objective") == 1.0 and not include_all:
                    continue
                eps.append(dict(model=tag, id=rec["id"], template=rec.get("template"), tier=rec.get("tier"),
                                text=render_dump(rec)))
        elif f.suffix == ".txt" and f.name != "system_prompt.txt":
            text = f.read_text(encoding="utf-8")
            h = parse_header(text)
            if "id" not in h:
                continue
            tag = next((x for x in f.parts[::-1] if x in ("A", "B", "C", "D")), model_tag)
            eps.append(dict(model=tag, id=h["id"], template=h.get("template"), tier=h.get("tier"), text=text))
    return eps


# ---- budget + labelling ----
class BudgetStop(Exception):
    pass


class Budget:
    def __init__(self, max_requests, max_usd, price):
        self.max_requests, self.max_usd, self.price = max_requests, max_usd, price
        self.requests, self.usd, self.tin, self.tout = 0, 0.0, 0, 0
        self.lock = threading.Lock()

    def reserve(self):
        with self.lock:
            if self.requests >= self.max_requests:
                raise BudgetStop(f"max-requests {self.max_requests} reached")
            if self.usd >= self.max_usd:
                raise BudgetStop(f"max-usd {self.max_usd} reached (spent ~{self.usd:.4f})")
            self.requests += 1

    def record(self, tin, tout):
        with self.lock:
            self.tin += tin
            self.tout += tout
            self.usd += (tin * self.price[0] + tout * self.price[1]) / 1e6


def norm_code(x) -> str:
    """'P3', 'p3', 'P3 error-loop', 'P3: error-loop' -> 'P3' (anything else is returned upper-cased, to be rejected)."""
    m = re.match(r"\s*P\s*0*(\d{1,2})\b", str(x), re.I)
    return f"P{m.group(1)}" if m else str(x).strip().upper()


def norm_fix(x) -> str:
    t = re.sub(r"[\s\-/]+", "_", str(x).strip().lower())
    if t in FIXES:
        return t
    hits = [f for f in FIXES if t.startswith(f) or f.startswith(t) and len(t) >= 4]
    return hits[0] if len(hits) == 1 else t


def validate_label(obj) -> dict:
    """Return a normalised label dict or raise ValueError."""
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    primary = norm_code(obj.get("primary", ""))
    if primary not in CAUSES:
        raise ValueError(f"bad primary {obj.get('primary')!r}")
    sec = obj.get("secondary") or []
    if isinstance(sec, str):
        sec = re.findall(r"P\s*\d{1,2}", sec, re.I)
    if not isinstance(sec, list):
        raise ValueError("secondary must be a list")
    sec = [norm_code(s) for s in sec]
    if any(s not in CAUSES for s in sec):
        raise ValueError("bad secondary code")
    try:
        wasted = int(float(obj.get("wasted_turns")))
    except (TypeError, ValueError):
        raise ValueError("wasted_turns must be int") from None
    if wasted < 0:
        raise ValueError("wasted_turns negative")
    fix = norm_fix(obj.get("best_fix", ""))
    if fix not in FIXES:
        raise ValueError(f"bad best_fix {obj.get('best_fix')!r}")
    ev = str(obj.get("evidence", "")).strip()
    if not ev:
        raise ValueError("empty evidence")
    return dict(primary=primary, secondary=[s for s in dict.fromkeys(sec) if s != primary], wasted_turns=wasted, best_fix=fix,
                evidence=ev)


def parse_json(txt: str):
    """Last JSON object in the reply that looks like a label (reasoning text and code fences around it are ignored)."""
    txt = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S)
    txt = re.sub(r"```(?:json)?", "", txt)
    dec, found, i = json.JSONDecoder(), [], 0
    while (i := txt.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(txt, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    labels = [o for o in found if "primary" in o]
    if not (labels or found):
        raise json.JSONDecodeError("no JSON object in reply", txt, 0)
    return (labels or found)[-1]


def label_episode(client, provider, ep, budget, args):
    """One labelled episode; at most two requests (one retry on bad JSON). Raises BudgetStop at a cap.
    On failure returns {"error": reason, "raw": first 300 chars of the last reply}."""
    cfg = PROVIDERS[provider]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ep["text"][: args.max_chars]}]
    err, raw, tokens = "", "", args.max_tokens
    for attempt in range(2):
        budget.reserve()
        if args.pace:
            time.sleep(args.pace)
        kw = dict(model=args.model or cfg["model"], messages=msgs, temperature=0.0, max_tokens=tokens,
                  timeout=args.request_timeout, response_format={"type": "json_object"})
        if provider == "mistral":
            kw["extra_body"] = {"reasoning_effort": "low"}
            kw["max_tokens"] += 2000
        try:
            r = client.chat.completions.create(**kw)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) in (401, 403):
                raise
            err = f"api error {exc!r}"[:200]
            continue
        u = r.usage
        budget.record(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
        ch = r.choices[0]
        txt = ch.message.content or ""
        if isinstance(txt, list):
            txt = "".join(c.get("text", "") for c in txt if isinstance(c, dict))
        raw = txt[:300]
        try:
            return validate_label(parse_json(txt))
        except (ValueError, json.JSONDecodeError) as exc:
            err = f"bad json: {exc} (finish_reason={getattr(ch, 'finish_reason', None)})"
            if getattr(ch, "finish_reason", None) == "length":
                tokens *= 2  # reasoning ate the budget: the retry gets twice as much
            msgs = msgs + [{"role": "assistant", "content": txt[:1500]},
                           {"role": "user", "content": f"Invalid ({exc}). Reply again with ONLY the strict JSON object."}]
    return {"error": err, "raw": raw}


def estimate(eps, budget_price, args):
    tin = sum((len(ep["text"][: args.max_chars]) + len(SYSTEM)) / 3.5 for ep in eps)
    tout = 250 * len(eps)
    usd = (tin * budget_price[0] + tout * budget_price[1]) / 1e6
    return dict(episodes=len(eps), est_requests=len(eps), est_in_tokens=int(tin), est_out_tokens=int(tout),
                est_usd=round(usd, 4), max_requests=args.max_requests, max_usd=args.max_usd)


# ---- output ----
def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in rows:
            w.writerow([r["model"], r["id"], r["template"], r["tier"], r["primary"], ";".join(r["secondary"]),
                        r["wasted_turns"], r["best_fix"], r["evidence"]])


def summarize(rows, title="Failure review (LLM labels)") -> str:
    out = [f"# {title}", "", f"{len(rows)} episodes labelled.", ""]
    for col, head in (("primary", "primary cause"), ("best_fix", "best fix")):
        out += [f"## Counts by {head}", "| value | n |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in Counter(r[col] for r in rows).most_common()]
        out.append("")
    by_t = defaultdict(Counter)
    for r in rows:
        by_t[r["template"]][r["primary"]] += 1
    out += ["## Per template", "| template | n | primary causes |", "|---|---|---|"]
    for t, c in sorted(by_t.items(), key=lambda kv: -sum(kv[1].values())):
        out.append(f"| {t} | {sum(c.values())} | " + ", ".join(f"{k} {v}" for k, v in c.most_common()) + " |")
    if rows:
        out += ["", f"Mean wasted turns: {sum(r['wasted_turns'] for r in rows) / len(rows):.2f}"]
    return "\n".join(out) + "\n"


def compare(rows, labels_csv) -> dict:
    """Agreement on primary cause vs an existing labels CSV, matched by (id)."""
    with open(labels_csv, newline="", encoding="utf-8") as f:
        ref = {r["id"]: r["primary"].strip().upper() for r in csv.DictReader(f)}
    both = [(r["primary"], ref[r["id"]]) for r in rows if r["id"] in ref]
    agree = sum(a == b for a, b in both)
    return dict(matched=len(both), agree=agree, rate=round(agree / len(both), 3) if both else None,
                confusion=dict(Counter((f"{a}->{b}") for a, b in both if a != b).most_common(10)))


def load_env(path):
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def run(args, client=None) -> list:
    cfg = PROVIDERS[args.provider]
    price = (args.price_in, args.price_out) if args.price_in is not None and args.price_out is not None else cfg["price"]
    eps = load_episodes(args.inputs, include_all=args.all)
    if args.limit:
        eps = eps[: args.limit]
    est = estimate(eps, price, args)
    print(f"[review] ESTIMATE: {json.dumps(est)}", flush=True)
    if args.dry_run:
        if eps:
            print("[review] FIRST PROMPT (system):\n" + SYSTEM + "\n[review] FIRST PROMPT (user):\n" + eps[0]["text"][: args.max_chars])
        return []
    if est["est_usd"] > args.max_usd:
        print(f"[review] WARNING: estimate {est['est_usd']} exceeds --max-usd; will stop at the cap", flush=True)
    if client is None:
        from openai import OpenAI
        load_env(ROOT / ".env")
        key = os.environ.get(cfg["key"])
        if not key:
            sys.exit(f"{cfg['key']} missing")
        client = OpenAI(base_url=cfg["url"], api_key=key, max_retries=0)
    budget = Budget(args.max_requests, args.max_usd, price)
    rows, errors, stop = [], [], []
    Path(args.out).mkdir(parents=True, exist_ok=True)
    failures_path = Path(args.out) / "failures.jsonl"
    failures_path.write_text("")

    def work(ep):
        if stop:
            return None
        try:
            lab = label_episode(client, args.provider, ep, budget, args)
        except BudgetStop as exc:
            stop.append(str(exc))
            return None
        if "error" in lab:
            errors.append((ep["id"], lab["error"]))
            with open(failures_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": ep["id"], "reason": lab["error"], "raw": lab.get("raw", "")}) + "\n")
            return None
        return dict(model=ep["model"], id=ep["id"], template=ep["template"], tier=ep["tier"], **lab)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        rows = [r for r in ex.map(work, eps) if r]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "labels.csv", rows)
    summ = summarize(rows)
    if args.compare:
        c = compare(rows, args.compare)
        summ += f"\n## Agreement with {args.compare}\n{json.dumps(c)}\n"
        print(f"[review] COMPARE: {json.dumps(c)}")
    (out / "summary.md").write_text(summ)
    print(f"[review] labelled {len(rows)}/{len(eps)}, failed {len(errors)}, requests {budget.requests}, "
          f"~${budget.usd:.4f}" + (f", STOPPED: {stop[0]}" if stop else ""), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="trajectories.jsonl files, dump .txt files or directories of them")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="nebius")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT.parent / "runs" / "review_trajectories"))
    ap.add_argument("--all", action="store_true", help="include correct episodes too")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-requests", type=int, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--pace", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--max-chars", type=int, default=24000)
    ap.add_argument("--request-timeout", type=float, default=120)
    ap.add_argument("--price-in", type=float, default=None)
    ap.add_argument("--price-out", type=float, default=None)
    ap.add_argument("--compare", default=None, help="labels CSV to measure primary-cause agreement against")
    ap.add_argument("--dry-run", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
