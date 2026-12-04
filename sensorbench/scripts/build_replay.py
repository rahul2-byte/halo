"""Build "general replay" SFT rows (public datasets, nothing generated) to mix in at ~15%.

Rows keep their own system prompt (or none) and their own tools. `tools` is stored as JSON text (or null),
which Halo's `resolve_row_tools` parses; a list column would be typed per tool schema by Arrow and null-pad
the `parameters.properties` of other tools.

Usage:
  build_replay.py --download            # fetch raw files into data/replay/raw (needs HF_TOKEN env for rate limits)
  build_replay.py --n 700 --mix "chat:0.4,math:0.3,tools:0.3" --seed 0 --out data/replay/replay.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "replay" / "raw"
HF = "https://huggingface.co/datasets/"
FILES = {  # local name -> url
    "st_constraints.parquet": HF + "HuggingFaceTB/smoltalk/resolve/main/data/smol-constraints/train-00000-of-00001.parquet",
    "st_everyday.parquet": HF + "HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/train-00000-of-00001.parquet",
    "st_magpie.parquet": HF + "HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-00000-of-00006.parquet",
    "st_systemchats.parquet": HF + "HuggingFaceTB/smoltalk/resolve/main/data/systemchats-30k/train-00000-of-00001.parquet",
    "gsm8k_train.parquet": HF + "openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
    "gsm8k_test.parquet": HF + "openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
    "metamath.json": HF + "meta-math/MetaMathQA/resolve/main/MetaMathQA-395K.json",
    "apigen.parquet": HF + "argilla/apigen-function-calling/resolve/main/data/train-00000-of-00001.parquet",
    "ifeval.jsonl": HF + "google/IFEval/resolve/main/ifeval_input_data.jsonl",
}
# category -> [(source, within-category weight)]
SOURCES = {
    "chat": [("smoltalk/smol-magpie-ultra", 0.4), ("smoltalk/smol-constraints", 0.3),
             ("smoltalk/systemchats-30k", 0.15), ("smoltalk/everyday-conversations", 0.15)],
    "math": [("openai/gsm8k", 0.5), ("meta-math/MetaMathQA", 0.5)],
    "tools": [("argilla/apigen-function-calling", 1.0)],
}
LICENSE = {
    "smoltalk/smol-magpie-ultra": "apache-2.0", "smoltalk/smol-constraints": "apache-2.0",
    "smoltalk/systemchats-30k": "apache-2.0", "smoltalk/everyday-conversations": "apache-2.0",
    "openai/gsm8k": "mit", "meta-math/MetaMathQA": "mit", "argilla/apigen-function-calling": "cc-by-4.0",
}
MAX_TOKENS = 8000
JSON_TYPES = {"int": "integer", "integer": "integer", "float": "number", "number": "number", "str": "string",
              "string": "string", "bool": "boolean", "boolean": "boolean", "list": "array", "array": "array",
              "dict": "object", "object": "object", "tuple": "array", "set": "array"}


# ---------- decontamination ----------
def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def ngrams(text, k=8):
    w = norm(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


class Decon:
    """Drops a prompt that equals a held-out prompt after normalisation, or shares >=50% of its 8-grams
    with one (short prompts: exact normalised match only)."""

    def __init__(self, prompts):
        self.exact = {norm(p) for p in prompts}
        self.index = {}
        for i, p in enumerate(prompts):
            for g in ngrams(p):
                self.index.setdefault(g, set()).add(i)

    def hit(self, text):
        if norm(text) in self.exact:
            return True
        grams = ngrams(text)
        if not grams:
            return False
        c = Counter(i for g in grams for i in self.index.get(g, ()))
        return bool(c) and max(c.values()) / len(grams) >= 0.5


# ---------- converters (raw record -> row dict without id/source/license) ----------
def convert_chat(messages):
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages if (m.get("content") or "").strip()]
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    if any(m["role"] not in ("system", "user", "assistant") for m in msgs):
        return None
    body = [m for m in msgs if m["role"] != "system"]
    if body[0]["role"] != "user" or any(a["role"] == b["role"] for a, b in zip(body, body[1:])):
        return None
    return {"prompt": msgs, "tools": None}


def convert_gsm8k(rec):
    ans = re.sub(r"<<[^>]*>>", "", rec["answer"])
    if "####" not in ans:
        return None
    body, final = ans.rsplit("####", 1)
    text = f"{body.strip()}\nThe final answer is {final.strip()}."
    return {"prompt": [{"role": "user", "content": rec["question"].strip()},
                       {"role": "assistant", "content": text}], "tools": None}


def convert_metamath(rec):
    if not rec["query"].strip() or not rec["response"].strip():
        return None
    return {"prompt": [{"role": "user", "content": rec["query"].strip()},
                       {"role": "assistant", "content": rec["response"].strip()}], "tools": None}


def to_openai_tool(t):
    if "function" in t:
        return t
    params = t.get("parameters") or {}
    if isinstance(params.get("type"), str) and "properties" in params:
        return {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                 "parameters": params}}
    props, required = {}, []
    for name, spec in params.items():
        if not isinstance(spec, dict):
            return None
        raw_t = str(spec.get("type", "string")).lower().split("[")[0].split(",")[0].strip()
        p = {"type": JSON_TYPES.get(raw_t, "string")}
        if spec.get("description"):
            p["description"] = str(spec["description"])
        props[name] = p
        if "default" not in spec:
            required.append(name)
    return {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


def convert_apigen(rec):
    try:
        tools = json.loads(rec["tools"])
        answers = json.loads(rec["answers"])
    except (TypeError, ValueError):
        return None
    if not tools or not answers or not rec["query"].strip():
        return None
    tools = [to_openai_tool(t) for t in tools]
    if any(t is None for t in tools):
        return None
    names = {t["function"]["name"] for t in tools}
    calls = []
    for i, a in enumerate(answers):
        if not isinstance(a, dict) or a.get("name") not in names or not isinstance(a.get("arguments", {}), dict):
            return None
        calls.append({"id": f"call_{i}", "type": "function",
                      "function": {"name": a["name"], "arguments": json.dumps(a.get("arguments", {}))}})
    return {"prompt": [{"role": "user", "content": rec["query"].strip()},
                       {"role": "assistant", "content": "", "tool_calls": calls}],
            "tools": json.dumps(tools)}


# ---------- loading ----------
def _parquet(name):
    import pyarrow.parquet as pq
    return pq.read_table(RAW / name).to_pylist()


def load_source(src):
    """Yield converted rows (unfiltered) for a source."""
    if src.startswith("smoltalk/"):
        name = {"smol-magpie-ultra": "st_magpie", "smol-constraints": "st_constraints",
                "systemchats-30k": "st_systemchats", "everyday-conversations": "st_everyday"}[src.split("/")[1]]
        for r in _parquet(name + ".parquet"):
            if name == "st_magpie" and r.get("quality") not in ("good", "excellent"):
                continue
            yield convert_chat(r["messages"])
    elif src == "openai/gsm8k":
        for r in _parquet("gsm8k_train.parquet"):
            yield convert_gsm8k(r)
    elif src == "meta-math/MetaMathQA":
        for r in json.load(open(RAW / "metamath.json")):
            yield convert_metamath(r)
    elif src == "argilla/apigen-function-calling":
        for r in _parquet("apigen.parquet"):
            yield convert_apigen(r)


def heldout_prompts():
    out = [json.loads(l)["prompt"] for l in open(RAW / "ifeval.jsonl") if l.strip()]
    out += [r["question"] for r in _parquet("gsm8k_test.parquet")]
    return out


class Counter_:
    def __init__(self):
        try:
            from tokenizers import Tokenizer
            snaps = list((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots").glob("*/tokenizer.json"))
            self.tok = Tokenizer.from_file(str(snaps[0]))
            self.kind = "qwen3-tokenizer"
        except Exception:
            self.tok, self.kind = None, "chars/3.5"

    def __call__(self, row):
        text = "\n".join(json.dumps(m, ensure_ascii=False) for m in row["prompt"]) + (row["tools"] or "")
        n = len(self.tok.encode(text).ids) if self.tok else int(len(text) / 3.5)
        return n + 8 * len(row["prompt"])


def quotas(n, mix):
    tot = sum(mix.values())
    raw = {k: n * v / tot for k, v in mix.items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1
    return q


def build(n, mix, seed, count_tokens, decon, loader=load_source):
    rng = random.Random(seed)
    rows, stats = [], Counter()
    for cat, q in quotas(n, mix).items():
        sq = quotas(q, {s: w for s, w in SOURCES[cat]})
        for src, need in sq.items():
            cands = [r for r in loader(src) if r]
            order = list(range(len(cands)))
            rng.shuffle(order)
            got = 0
            for i in order:
                if got >= need:
                    break
                r = cands[i]
                first_user = next(m["content"] for m in r["prompt"] if m["role"] == "user")
                if decon and decon.hit(first_user):
                    stats["dropped_decon"] += 1
                    continue
                if count_tokens(r) > MAX_TOKENS:
                    stats["dropped_long"] += 1
                    continue
                h = hashlib.sha1(json.dumps(r["prompt"], sort_keys=True).encode()).hexdigest()[:10]
                rows.append({"prompt": r["prompt"], "tools": r["tools"], "id": f"replay-{cat}-{h}",
                             "category": cat, "source": src, "license": LICENSE[src]})
                got += 1
            if got < need:
                stats["shortfall_" + src] = need - got
    rng.shuffle(rows)
    return rows, stats


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    for name, url in FILES.items():
        if (RAW / name).exists():
            continue
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
        with urllib.request.urlopen(req) as r, open(RAW / name, "wb") as f:
            f.write(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--mix", default="chat:0.4,math:0.3,tools:0.3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/replay/replay.jsonl"))
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download()
    mix = {k: float(v) for k, v in (p.split(":") for p in a.mix.split(","))}
    counter = Counter_()
    rows, stats = build(a.n, mix, a.seed, counter, Decon(heldout_prompts()))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"n": len(rows), "seed": a.seed, "mix": mix, "token_counter": counter.kind, "max_tokens": MAX_TOKENS,
                "by_category": Counter(r["category"] for r in rows),
                "by_source": Counter(r["source"] for r in rows),
                "by_license": Counter(r["license"] for r in rows),
                "stats": dict(stats),
                "decontam": "normalised exact match or >=50% shared 8-grams vs IFEval prompts + GSM8K test questions"}
    json.dump(manifest, open(out.with_suffix(".manifest.json"), "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    sys.exit(main())
