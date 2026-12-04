"""Runs inside the Modal container: one vLLM server (base + LoRA adapters), four public subsets per model, summary JSON.

    python run.py --base <hf id> --adapters name=org/repo,... --out DIR [--upload-repo REPO --upload-path PATH]

Subsets (fixed seed 0, greedy): IFEval (all 541, official rule checker from lm-eval), GSM8K test (500), MMLU test (1000),
BFCL v3 simple+multiple (600, AST name+args check). Prints a single GENBENCH_JSON: line.
"""
import argparse
import importlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
import types
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402

PORT = 8000
SEED = 0
N = {"gsm8k": 500, "mmlu": 1000}
WORKERS = 48
GSM_PROMPT = "{q}\n\nThink step by step, then finish with a last line of the form 'Final answer: <number>'."
MMLU_PROMPT = "The following is a multiple choice question about {subject}.\n\n{q}\n{opts}\n\nReply with only the letter (A, B, C or D) of the correct answer."


def load_ifeval_scorer():
    """lm-eval's IFEval checker, imported without lm_eval's heavy package __init__ (installed --no-deps)."""
    spec = importlib.util.find_spec("lm_eval")
    root = Path(next(iter(spec.submodule_search_locations)))
    for name, sub in (("lm_eval", root), ("lm_eval.tasks", root / "tasks"), ("lm_eval.tasks.ifeval", root / "tasks" / "ifeval")):
        mod = types.ModuleType(name)
        mod.__path__ = [str(sub)]
        sys.modules[name] = mod
    return importlib.import_module("lm_eval.tasks.ifeval.utils")


def chat(client, model, messages, max_tokens, **kw):
    for attempt in range(3):
        try:
            return client.chat.completions.create(model=model, messages=messages, temperature=0, max_tokens=max_tokens, **kw)
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2)
    print(f"request failed: {str(err)[:200]}", flush=True)
    return None


def pmap(fn, items):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, items))


def run_ifeval(client, model, data, ifutils):
    def one(d):
        r = chat(client, model, [{"role": "user", "content": d["prompt"]}], 2048)
        text = (r.choices[0].message.content or "") if r else ""
        s = ifutils.process_results(d, [text])
        return {"strict": float(s["prompt_level_strict_acc"]), "loose": float(s["prompt_level_loose_acc"]), "out": text}
    rows = pmap(one, data)
    return sum(r["strict"] for r in rows) / len(rows), {"loose": sum(r["loose"] for r in rows) / len(rows)}, rows


def run_gsm8k(client, model, data):
    def one(d):
        r = chat(client, model, [{"role": "user", "content": GSM_PROMPT.format(q=d["question"])}], 1024)
        text = (r.choices[0].message.content or "") if r else ""
        return {"ok": float(checks.last_number(text) == checks.gsm8k_gold(d["answer"])), "out": text}
    rows = pmap(one, data)
    return sum(r["ok"] for r in rows) / len(rows), {}, rows


def run_mmlu(client, model, data):
    def one(d):
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", list(d["choices"])))
        p = MMLU_PROMPT.format(subject=d["subject"].replace("_", " "), q=d["question"], opts=opts)
        r = chat(client, model, [{"role": "user", "content": p}], 32)
        text = (r.choices[0].message.content or "") if r else ""
        return {"ok": float(checks.mmlu_letter(text) == "ABCD"[d["answer"]]), "out": text}
    rows = pmap(one, data)
    return sum(r["ok"] for r in rows) / len(rows), {}, rows


def run_tooluse(client, model, data):
    def one(d):
        tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                  "parameters": checks.to_openai_schema(f["parameters"])}} for f in d["function"]]
        r = chat(client, model, d["question"][0], 1024, tools=tools, tool_choice="auto")
        calls = (r.choices[0].message.tool_calls or []) if r else []
        ok = False
        if calls:
            args = checks.parse_args(calls[0].function.arguments)
            ok = args is not None and checks.tool_call_ok(calls[0].function.name, args, d["ground_truth"])
        return {"ok": float(ok), "n_calls": len(calls), "call": calls[0].function.model_dump() if calls else None}
    rows = pmap(one, data)
    return sum(r["ok"] for r in rows) / len(rows), {"no_call_rate": sum(r["n_calls"] == 0 for r in rows) / len(rows)}, rows


def load_bfcl():
    items = []
    for kind in ("simple", "multiple"):
        q = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", f"BFCL_v3_{kind}.json", repo_type="dataset")
        a = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", f"possible_answer/BFCL_v3_{kind}.json", repo_type="dataset")
        gt = {j["id"]: j["ground_truth"] for j in map(json.loads, Path(a).read_text().splitlines())}
        for j in map(json.loads, Path(q).read_text().splitlines()):
            items.append({**j, "ground_truth": gt[j["id"]]})
    return items


def hub(repo, fname):
    return hf_hub_download(repo, fname, repo_type="dataset")


def records(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path).to_dict("records")
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def sample(ds, n):
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    return [ds[i] for i in sorted(idx[:n])]


def wait_ready(proc, log):
    for _ in range(120):
        if proc.poll() is not None:
            raise SystemExit(f"vllm died:\n{Path(log).read_text()[-3000:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3)
            return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise SystemExit("vllm not ready in 10 min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload-repo", default="")
    ap.add_argument("--upload-path", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: items per subset")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    lim = (lambda xs: xs[:a.limit]) if a.limit else (lambda xs: xs)
    ifutils = load_ifeval_scorer()
    data = {
        "ifeval": lim(records(hub("google/IFEval", "ifeval_input_data.jsonl"))),
        "gsm8k": lim(sample(records(hub("openai/gsm8k", "main/test-00000-of-00001.parquet")), N["gsm8k"])),
        "mmlu": lim(sample(records(hub("cais/mmlu", "all/test-00000-of-00001.parquet")), N["mmlu"])),
        "tooluse": lim(load_bfcl()),
    }
    print("sizes:", {k: len(v) for k, v in data.items()}, flush=True)

    adapters = dict(e.split("=", 1) for e in a.adapters.split(",") if e)
    def _dl(item):
        name, repo = item
        return name, snapshot_download(repo, local_dir=f"/var/tmp/sb_lora/{name}", allow_patterns=["adapter_*"])

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, len(adapters))) as ex:
        got = dict(ex.map(_dl, adapters.items()))  # parallel; /var/tmp/sb_lora is a Modal Volume, so re-runs skip the download
    lora_args = []
    for name in adapters:
        print(f"adapter {name} ready: {got[name]}", flush=True)
        lora_args.append(f"{name}={got[name]}")
    if os.environ.get("SB_VOLUME_COMMIT"):
        try:
            import modal
            modal.Volume.from_name("sb-lora-cache").commit()
        except Exception as exc:  # noqa: BLE001
            print(f"volume commit failed: {str(exc)[:150]}", flush=True)
    cmd = ["vllm", "serve", a.base, "--port", str(PORT), "--served-model-name", a.base, "--max-model-len", "32768",
           "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--gpu-memory-utilization", "0.85"]
    if lora_args:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(len(lora_args)), "--lora-modules", *lora_args]
    log = "/tmp/vllm.log"
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    summary = {}
    try:
        wait_ready(proc, log)
        client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="x", timeout=600)
        for served in [a.base, *adapters]:
            name = "base" if served == a.base else served
            res, extra = {}, {}
            for task, fn in (("ifeval", lambda c, m, d: run_ifeval(c, m, d, ifutils)), ("gsm8k", run_gsm8k),
                             ("mmlu", run_mmlu), ("tooluse", run_tooluse)):
                t0 = time.time()
                score, ex, rows = fn(client, served, data[task])
                res[task] = round(score, 4)
                extra[task] = ex
                with open(out / f"{name}_{task}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r, default=str) + "\n")
                print(f"[{name}] {task} = {score:.4f} n={len(rows)} {ex} ({time.time() - t0:.0f}s)", flush=True)
            summary[name] = res
            summary[name + "__extra"] = extra
            (out / "summary_partial.json").write_text(json.dumps(summary, indent=1))
            print("PARTIAL_JSON:" + json.dumps({name: res}), flush=True)
            if a.upload_repo and not a.limit:
                try:
                    HfApi().upload_folder(folder_path=str(out), repo_id=a.upload_repo, repo_type="dataset", path_in_repo=a.upload_path)
                except Exception as exc:  # noqa: BLE001
                    print(f"partial upload failed: {str(exc)[:150]}", flush=True)
    finally:
        proc.terminate()
    summary = {"sizes": {k: len(v) for k, v in data.items()}, "scores": {k: v for k, v in summary.items() if not k.endswith("__extra")},
               "extra": {k[:-7]: v for k, v in summary.items() if k.endswith("__extra")}, "base_model": a.base}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("GENBENCH_JSON:" + json.dumps(summary["scores"]), flush=True)
    if a.upload_repo and not a.limit:
        try:
            HfApi().upload_folder(folder_path=str(out), repo_id=a.upload_repo, repo_type="dataset", path_in_repo=a.upload_path)
            print(f"uploaded to {a.upload_repo}/{a.upload_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"upload failed: {str(exc)[:200]}", flush=True)


if __name__ == "__main__":
    main()
