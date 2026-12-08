"""General-skills check v2 (Qwen3.5 hybrid thinking): one model per container, fixed seeded subsets, sampled decoding.

Runs inside the Modal container (general_check.py) and serves ONE model with vLLM using the same serve flags and sampling
as our SensorBench eval (qwen3 reasoning parser, qwen3_coder tool parser, --language-model-only, max_model_len 32768;
temperature 0.7, top_p 0.8, max_tokens 8192, thinking on). It then runs these public sets:

  ifeval       google/IFEval            200 of 541 prompts, official rule checker (lm-eval 0.4.9.1 ifeval utils), thinking ON
  ifeval_nt    same 200 prompts, thinking OFF
  gsm8k        openai/gsm8k main test   200 of 1319, exact match of the final number
  mmlu_pro     TIGER-Lab/MMLU-Pro test  200 of 12032, 10-option letter match
  bfcl         gorilla-llm BFCL v3      200 of simple(400)+multiple(200), AST check of name + args (BFCL possible_answer)

Subsets: random.Random(SUBSET_SEED=0) shuffle of the item indices, first N, kept in file order. Dataset revisions are pinned
(REVS). Each request carries a fixed per-item seed (same for both models). Prints one GENBENCH2_JSON: line.

    python run_v2.py --model <hf id> --name base --out DIR [--limit 10] [--upload-repo R --upload-path P] [--deadline-s S]
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import random
import re
import subprocess
import sys
import time
import types
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402

PORT = 8000
SUBSET_SEED = 0
N = 200
WORKERS = 160
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 8192}
REVS = {"google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
        "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"}
SERVE_FLAGS = ["--max-model-len", "32768", "--reasoning-parser", "qwen3", "--enable-auto-tool-choice",
               "--tool-call-parser", "qwen3_coder", "--language-model-only", "--gpu-memory-utilization", "0.90",
               "--max-num-seqs", "160"]
GSM_PROMPT = "{q}\n\nSolve the problem, then finish with a last line of the form 'Final answer: <number>'."
LETTERS = "ABCDEFGHIJ"
MMLU_PRO_PROMPT = ("The following is a multiple choice question about {cat}.\n\n{q}\n\n{opts}\n\n"
                   "Choose the single best option. Finish with a last line of the form 'Answer: <letter>'.")


def hub(repo, fname):
    return hf_hub_download(repo, fname, repo_type="dataset", revision=REVS[repo])


def records(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path).to_dict("records")
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def seeded_subset(items, n, seed=SUBSET_SEED):
    """First n of a seeded shuffle of the indices, returned in the original file order."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    return [items[i] for i in sorted(idx[:n])]


def item_seed(task, item_id):
    return int(hashlib.sha256(f"{task}:{item_id}".encode()).hexdigest()[:8], 16)


def load_bfcl():
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    items = []
    for kind in ("simple", "multiple"):
        q, a = hub(repo, f"BFCL_v3_{kind}.json"), hub(repo, f"possible_answer/BFCL_v3_{kind}.json")
        gt = {j["id"]: j["ground_truth"] for j in map(json.loads, open(a))}
        for j in map(json.loads, open(q)):
            items.append({**j, "ground_truth": gt[j["id"]]})
    return items


def load_sets():
    ifeval = [{**d, "id": str(d["key"])} for d in records(hub("google/IFEval", "ifeval_input_data.jsonl"))]
    gsm = [{**d, "id": f"gsm8k-test-{i}"} for i, d in enumerate(records(hub("openai/gsm8k", "main/test-00000-of-00001.parquet")))]
    mp = [{**d, "id": str(d["question_id"])} for d in records(hub("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"))]
    bf = load_bfcl()
    ife = seeded_subset(ifeval, N)
    return {"ifeval": ife, "ifeval_nt": ife, "gsm8k": seeded_subset(gsm, N), "mmlu_pro": seeded_subset(mp, N),
            "bfcl": seeded_subset(bf, N)}


def only_pairs(sets, raw):
    want = {(str(t), str(i)) for t, i in json.loads(raw)}
    if not want:
        raise SystemExit("--only-json is an empty list")
    kept = {task: [d for d in ds if (task, str(d["id"])) in want] for task, ds in sets.items()}
    found = {(task, str(d["id"])) for task, ds in kept.items() for d in ds}
    missing = sorted(want - found)
    if missing:
        raise SystemExit(f"--only-json pairs match no item: {missing}")
    return {task: ds for task, ds in kept.items() if ds}


def load_ifeval_scorer():
    """lm-eval's IFEval checker, imported without lm_eval's heavy package __init__ (installed --no-deps)."""
    spec = importlib.util.find_spec("lm_eval")
    root = Path(next(iter(spec.submodule_search_locations)))
    for name, sub in (("lm_eval", root), ("lm_eval.tasks", root / "tasks"), ("lm_eval.tasks.ifeval", root / "tasks" / "ifeval")):
        mod = types.ModuleType(name)
        mod.__path__ = [str(sub)]
        sys.modules[name] = mod
    return importlib.import_module("lm_eval.tasks.ifeval.utils")


def request(client, model, task, d, messages, thinking, **kw):
    """One chat call with the eval's sampling; returns (message or None, usage dict, finish_reason, error)."""
    err = ""
    for _ in range(3):
        try:
            r = client.chat.completions.create(model=model, messages=messages, seed=item_seed(task, d["id"]),
                                               extra_body={"chat_template_kwargs": {"enable_thinking": thinking}}, **SAMPLING, **kw)
            c = r.choices[0]
            return c.message, {"completion_tokens": r.usage.completion_tokens if r.usage else None}, c.finish_reason, ""
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(2)
    return None, {}, None, err


def reasoning_of(msg):
    if msg is None:
        return ""
    extra = getattr(msg, "model_extra", None) or {}
    return getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning") or ""


def score_item(task, d, msg, ifutils):
    """(score, extra) for one reply. msg None (request failed) scores 0."""
    text = (msg.content or "") if msg is not None else ""
    if task in ("ifeval", "ifeval_nt"):
        if not text.strip():
            return 0.0, {"loose": 0.0}
        s = ifutils.process_results(d, [text])
        return float(s["prompt_level_strict_acc"]), {"loose": float(s["prompt_level_loose_acc"])}
    if task == "gsm8k":
        return float(checks.last_number(text) == checks.gsm8k_gold(d["answer"])), {}
    if task == "mmlu_pro":
        pred = checks.mmlu_pro_letter(text)
        return float(pred == d["answer"]), {"pred": pred}
    if task == "bfcl":
        calls = (msg.tool_calls or []) if msg is not None else []
        ok = False
        if calls:
            args = checks.parse_args(calls[0].function.arguments)
            ok = args is not None and checks.tool_call_ok(calls[0].function.name, args, d["ground_truth"])
        return float(ok), {"n_calls": len(calls), "call": calls[0].function.model_dump() if calls else None}
    raise ValueError(task)


def build_messages(task, d):
    if task in ("ifeval", "ifeval_nt"):
        return [{"role": "user", "content": d["prompt"]}], {}
    if task == "gsm8k":
        return [{"role": "user", "content": GSM_PROMPT.format(q=d["question"])}], {}
    if task == "mmlu_pro":
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(list(d["options"])))
        return [{"role": "user", "content": MMLU_PRO_PROMPT.format(cat=d["category"], q=d["question"], opts=opts)}], {}
    if task == "bfcl":
        tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                  "parameters": checks.to_openai_schema(f["parameters"])}} for f in d["function"]]
        return list(d["question"][0]), {"tools": tools, "tool_choice": "auto"}
    raise ValueError(task)


def wait_ready(proc, log, limit_s=1500):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            raise SystemExit(f"vllm died:\n{Path(log).read_text()[-3000:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3)
            print(f"vLLM ready after {time.time() - t0:.0f}s", flush=True)
            return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise SystemExit("vllm not ready in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: items per set")
    ap.add_argument("--deadline-s", type=float, default=0, help="stop submitting after this many seconds from start")
    ap.add_argument("--upload-repo", default="")
    ap.add_argument("--upload-path", default="")
    ap.add_argument("--only-json", default="", help='JSON list of [task, id] pairs to run (retry); empty = all items')
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ifutils = load_ifeval_scorer()
    sets = load_sets()
    if a.only_json:
        sets = only_pairs(sets, a.only_json)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    print("sizes:", {k: len(v) for k, v in sets.items()}, flush=True)

    cmd = ["vllm", "serve", a.model, "--port", str(PORT), "--served-model-name", a.model, *SERVE_FLAGS]
    print("serve:", " ".join(cmd), flush=True)
    log = "/tmp/vllm.log"
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    rows = []
    try:
        wait_ready(proc, log)
        client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="x", timeout=1200, max_retries=0)
        jobs = [(t, d) for t, ds in sets.items() for d in ds]

        def one(job):
            task, d = job
            if a.deadline_s and time.time() - t_start > a.deadline_s:
                return {"task": task, "id": d["id"], "skipped": True}
            t0 = time.time()
            try:
                msgs, kw = build_messages(task, d)
                msg, usage, finish, err = request(client, a.model, task, d, msgs, task != "ifeval_nt", **kw)
                score, extra = score_item(task, d, msg, ifutils)
            except Exception as exc:  # noqa: BLE001
                return {"task": task, "id": d["id"], "score": 0.0, "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                        "finish_reason": None, "completion_tokens": None, "content_chars": 0, "reasoning_chars": 0,
                        "latency_s": round(time.time() - t0, 1), "content": "", "reasoning": ""}
            content = (msg.content or "") if msg is not None else ""
            reasoning = reasoning_of(msg)
            return {"task": task, "id": d["id"], "score": score, **extra, "finish_reason": finish, "error": err,
                    "completion_tokens": usage.get("completion_tokens"), "content_chars": len(content),
                    "reasoning_chars": len(reasoning), "latency_s": round(time.time() - t0, 1),
                    "content": content, "reasoning": reasoning}

        done = 0
        with open(out / f"{a.name}_items.jsonl", "w") as items_f, ThreadPoolExecutor(WORKERS) as ex:
            for fut in as_completed([ex.submit(one, job) for job in jobs]):
                r = fut.result()
                rows.append(r)
                items_f.write(json.dumps(r, default=str) + "\n")
                items_f.flush()
                done += 1
                if done % 100 == 0:
                    print(f"progress {done}/{len(jobs)} ({time.time() - t_start:.0f}s)", flush=True)
    finally:
        proc.terminate()

    summary = {"model": a.model, "name": a.name, "sampling": SAMPLING, "subset_seed": SUBSET_SEED, "revisions": REVS,
               "serve_flags": SERVE_FLAGS, "limit": a.limit, "tasks": {}}
    for task, ds in sets.items():
        rs = [r for r in rows if r["task"] == task and not r.get("skipped")]
        n = len(rs)
        summary["tasks"][task] = {
            "n_expected": len(ds), "n_done": n, "complete": n == len(ds),
            "score": round(sum(r["score"] for r in rs) / n, 4) if n and n == len(ds) else None,
            "truncated_rate": round(sum(r["finish_reason"] == "length" for r in rs) / n, 4) if n else None,
            "error_rate": round(sum(bool(r["error"]) for r in rs) / n, 4) if n else None,
            "empty_content_rate": round(sum(r["content_chars"] == 0 for r in rs) / n, 4) if n else None,
            "mean_completion_tokens": round(sum(r["completion_tokens"] or 0 for r in rs) / n, 1) if n else None,
            "mean_reasoning_chars": round(sum(r["reasoning_chars"] for r in rs) / n, 1) if n else None}
    summary["wall_s"] = round(time.time() - t_start)
    (out / f"{a.name}_summary.json").write_text(json.dumps(summary, indent=1))
    print("GENBENCH2_JSON:" + json.dumps({k: v["score"] for k, v in summary["tasks"].items()}), flush=True)
    if a.upload_repo:
        try:
            HfApi().upload_folder(folder_path=str(out), repo_id=a.upload_repo, repo_type="dataset", path_in_repo=a.upload_path)
            print(f"uploaded to {a.upload_repo}/{a.upload_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"upload failed: {str(exc)[:200]}", flush=True)


if __name__ == "__main__":
    main()
