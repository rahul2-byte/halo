"""Step 2 (leakage judge): reject any proposed kind that is the SAME task as one of the 7 held-out types.

Two layers, both logged:
  1. keyword filter over the kind's name/definition/question_template/example (heldout_reference.json keywords);
  2. LLM similarity judge (GLM-5.3-Flash on Nebius) shown the 7 held-out templates' question-text skeletons and the
     candidate kind; it answers whether the candidate computes the same thing as any held-out template, even reworded.

    uv run --offline --no-project --python 3.12 --with openai==3.63.0 python -m sensorbench.generator.llm_variants.judge_leakage \
        --kinds data/new_types/kinds_raw.json --out data/new_types --max-usd 0.5

Writes data/new_types/kinds_judged.json and data/new_types/rejected_kinds.jsonl. The held-out skeletons are read
from heldout_reference.json and are never printed or written anywhere else.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.generator.llm_variants import common as C  # noqa: E402

HERE = Path(__file__).parent
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"

JUDGE_SYSTEM = (
    "You are a strict benchmark-leakage judge. You compare a candidate question kind against a list of held-out "
    "question templates. You answer with JSON only."
)

JUDGE_USER = """\
Below are 7 HELD-OUT question templates of a time-series CSV benchmark (shown as their prompt text with {{placeholders}}).
A candidate NEW question kind is the SAME TASK as a held-out template if it asks for the same computed quantity / same
operation on the data, even if reworded, with different column or file names, different parameters, different assets,
or a different output unit. It is NOT the same if the underlying computation differs (different statistic, different
grouping, different join semantics, different direction, genuinely different quantity).

HELD-OUT TEMPLATES:
{heldout}

CANDIDATE KIND:
kind_id: {kind_id}
name: {name}
answer_type: {answer_type}
definition: {definition}
question_template: {question_template}
example_question: {example_question}

Reply with a single JSON object:
{{"same_task": true|false, "heldout_ids": ["..."], "reason": "one or two sentences"}}
"""


def load_reference() -> dict:
    return json.loads((HERE / "heldout_reference.json").read_text())


def keyword_hits(kind: dict, keywords: list[str]) -> list[str]:
    text = " ".join(str(kind.get(k, "")) for k in ("kind_id", "name", "definition", "question_template", "example_question")).casefold()
    return [kw for kw in keywords if kw.casefold() in text]


def judge_one(client, budget: C.Budget, ref: dict, kind: dict, retries: int = 3) -> dict:
    heldout = "\n\n".join(f"[{tid}]\n{skel}" for tid, skel in sorted(ref["heldout_templates"].items()))
    user = JUDGE_USER.format(
        heldout=heldout, kind_id=kind.get("kind_id"), name=kind.get("name"), answer_type=kind.get("answer_type"),
        definition=kind.get("definition"), question_template=kind.get("question_template"),
        example_question=kind.get("example_question"))
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
    last = None
    for attempt in range(retries + 1):
        budget.take()
        try:
            resp = client.chat.completions.create(model=JUDGE_MODEL, messages=messages, temperature=0.0, top_p=1.0,
                                                  max_tokens=400, timeout=300)
            budget.add(JUDGE_MODEL, resp.usage)
            text = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
            return json.loads(m.group(0))
        except C.BudgetExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(20.0, 2.0 * (2 ** attempt)))
    return {"same_task": None, "heldout_ids": [], "reason": f"judge call failed: {type(last).__name__}"}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default=str(C.NEW_TYPES / "kinds_raw.json"))
    ap.add_argument("--out", default=str(C.NEW_TYPES))
    ap.add_argument("--max-usd", type=float, default=0.5)
    ap.add_argument("--max-requests", type=int, default=200)
    ap.add_argument("--job-id", default="newtypes_judge")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C.log_job(args.job_id, f"llm_variants leakage judge: keyword filter + {JUDGE_MODEL} similarity judge vs the 7 held-out skeletons",
              "new-types-variety", f"nebius API ({JUDGE_MODEL})", args.max_usd, f"runs/new_types/judge_{args.job_id}.log")
    timer = C.Timer()
    ref = load_reference()
    payload = json.loads(Path(args.kinds).read_text())
    kinds = payload["kinds"] if isinstance(payload, dict) else payload
    left = C.check_spend_guard("nebius", args.max_usd)
    print(f"[judge] spend guard ok: planned ${args.max_usd:.2f}, ${left:.2f} left; kinds={len(kinds)}", flush=True)
    client = C.make_client("nebius")
    budget = C.Budget(args.max_requests, args.max_usd)

    from concurrent.futures import ThreadPoolExecutor
    results = []

    def work(kind):
        kid = kind.get("kind_id")
        hits = keyword_hits(kind, ref["keywords"])
        if hits:
            return {"kind_id": kid, "verdict": "rejected", "layer": "keyword", "keyword_hits": hits,
                    "judge": None, "kind": kind}
        verdict = judge_one(client, budget, ref, kind)
        same = bool(verdict.get("same_task"))
        return {"kind_id": kid, "verdict": "rejected" if same else "kept", "layer": "llm_judge" if same else "pass",
                "keyword_hits": [], "judge": verdict, "kind": kind}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for r in pool.map(work, kinds):
            results.append(r)
            print(f"[judge] {r['kind_id']}: {r['verdict']}"
                  + (f" keywords={r['keyword_hits']}" if r["keyword_hits"] else "")
                  + (f" same_as={r['judge'].get('heldout_ids')}" if r["judge"] and r["judge"].get("same_task") else ""), flush=True)

    kept = [r for r in results if r["verdict"] == "kept"]
    rejected = [r for r in results if r["verdict"] == "rejected"]
    judged = {"judge_model": JUDGE_MODEL, "n_input": len(kinds), "n_kept": len(kept), "n_rejected": len(rejected),
              "results": [{k: v for k, v in r.items() if k != "kind"} | {"kind": r["kind"]} for r in results]}
    (out / "kinds_judged.json").write_text(json.dumps(judged, indent=1))
    C.write_jsonl(out / "rejected_kinds.jsonl", [
        {"kind_id": r["kind_id"], "layer": r["layer"], "keyword_hits": r["keyword_hits"],
         "judge_heldout_ids": (r["judge"] or {}).get("heldout_ids"), "judge_reason": (r["judge"] or {}).get("reason"),
         "name": r["kind"].get("name")}
        for r in rejected])
    usd = budget.usd
    C.log_spend("Nebius Token Factory", usd, f"llm_variants leakage judge ({JUDGE_MODEL}): {len(kinds)} kinds, {len(rejected)} rejected [new_types]")
    C.mark_job_done(args.job_id, usd, timer.ran_min())
    print(json.dumps({"n_input": len(kinds), "kept": len(kept), "rejected": len(rejected), "usd": round(usd, 5)}))
    return judged


if __name__ == "__main__":
    main()
