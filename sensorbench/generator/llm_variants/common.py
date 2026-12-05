"""Shared helpers for the llm_variants pipeline: env/keys, provider clients, budget, trace messages (reasoning kept
in a separate ``reasoning`` field), train-item loading with the leakage guard, and runs/jobs.json + runs/spend.json
logging. Stdlib + openai only; pandas is imported lazily where CSVs are read.

Never prints key values. Keys are read from halo-private/.env via load_env().
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # .../halo-private
WHITE = ROOT.parent                                   # .../white
DATA = ROOT / "data"
NEW_TYPES = DATA / "new_types"
RUNS = WHITE / "runs"

V3_TRAIN_ITEMS = DATA / "sensorbench_v3" / "train.jsonl"
V3_DATA_ROOT = DATA / "sensorbench_v3"
REAL_TRAIN_ITEMS = DATA / "real_items" / "train_real" / "train_real.jsonl"
REAL_DATA_ROOT = DATA / "real_items" / "train_real"

EVAL_SEED_FLOOR = 1_000_000  # generator SPLIT_SEED_BASE: eval=1e6, fresh=2e6, unseen=3e6; real eval/heldout >= 1e6

# Nebius Token Factory prices, USD per 1M tokens (input, output, cached input), models_info 2026-12-06.
PRICES = {
    "zai-org/GLM-5.3-Flash": (0.15, 0.50, 0.03),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96, 0.04),
}
DEFAULT_PRICE = (2.0, 10.0, None)

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/"
BASETEN_URL = "https://inference.baseten.co/v1"

ANSWER_TYPES = {"int", "float", "str", "timestamp", "list[str]"}
ALLOWED_PLACEHOLDERS = ("file", "files", "asset_col", "ts_col", "metric_col", "metric_col2", "cols", "ts_desc",
                        "asset", "n_rows")
KIND_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,30}\.[a-z][a-z0-9_]{2,40}$")
QID_RE = re.compile(r"^nv-[a-z]+-\d{6}$")


def load_env(path: Path | None = None) -> None:
    path = path or (ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def make_client(provider: str = "nebius", base_url: str | None = None):
    from openai import OpenAI
    load_env()
    if provider == "nebius":
        key = os.environ.get("NEBIUS_API_KEY")
        if not key:
            raise SystemExit("NEBIUS_API_KEY missing (halo-private/.env)")
        return OpenAI(base_url=base_url or NEBIUS_URL, api_key=key, max_retries=0)
    if provider == "baseten":
        key = os.environ.get("BASETEN_API_KEY")
        if not key:
            raise SystemExit("BASETEN_API_KEY missing (halo-private/.env)")
        return OpenAI(base_url=base_url or BASETEN_URL, api_key=key, max_retries=0,
                      default_headers={"Authorization": f"Api-Key {key}"})
    raise ValueError(f"unknown provider {provider!r}")


def price_for(model: str) -> tuple[float, float, float]:
    pi, po, pc = PRICES.get(model, DEFAULT_PRICE)
    return pi, po, pi if pc is None else pc


def cost_usd(model: str, tin: int, tout: int, cached: int = 0) -> float:
    pi, po, pc = price_for(model)
    cached = min(max(cached, 0), tin)
    return ((tin - cached) * pi + cached * pc + tout * po) / 1e6


def cached_tokens(usage) -> int:
    d = getattr(usage, "prompt_tokens_details", None)
    return int(getattr(d, "cached_tokens", 0) or 0) if d is not None else 0


def reasoning_tokens(usage) -> int:
    d = getattr(usage, "completion_tokens_details", None)
    return int(getattr(d, "reasoning_tokens", 0) or 0) if d is not None else 0


class BudgetExhausted(Exception):
    pass


class Budget:
    """Thread-safe request counter + token usage + USD (hard stops on requests and on max_usd)."""

    def __init__(self, max_requests: int, max_usd: float | None = None):
        self.max, self.requests, self.max_usd = max_requests, 0, max_usd
        self.prompt_tokens = self.completion_tokens = self.cached_tokens = self.reasoning_tokens = 0
        self.usd = 0.0
        self.lock = threading.Lock()

    def take(self) -> None:
        with self.lock:
            if self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd):
                raise BudgetExhausted()
            self.requests += 1

    def add(self, model: str, usage) -> float:
        tin = int(getattr(usage, "prompt_tokens", 0) or 0)
        tout = int(getattr(usage, "completion_tokens", 0) or 0)
        cached, reas = cached_tokens(usage), reasoning_tokens(usage)
        usd = cost_usd(model, tin, tout, cached)
        with self.lock:
            self.prompt_tokens += tin
            self.completion_tokens += tout
            self.cached_tokens += cached
            self.reasoning_tokens += reas
            self.usd += usd
        return usd

    @property
    def exhausted(self) -> bool:
        return self.requests >= self.max or (self.max_usd is not None and self.usd >= self.max_usd)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def msg_to_dict(msg) -> dict:
    """Assistant message -> dict. Visible content and tool calls are kept as-is; hidden reasoning
    (``reasoning_content`` / ``reasoning`` attribute, or <think> blocks inside content) is moved to a separate
    ``reasoning`` field so no hidden channel survives in ``content`` (reviewer change: reasoning is KEPT, in
    ``reasoning``, in raw outputs and in sft_traces.jsonl)."""
    calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
             for tc in (getattr(msg, "tool_calls", None) or [])]
    content = getattr(msg, "content", None) or ""
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    if isinstance(content, str):
        blocks = _THINK_RE.findall(content)
        if blocks:
            reasoning = (reasoning + "\n" + "\n".join(blocks)).strip() if reasoning else "\n".join(blocks)
            content = _THINK_RE.sub("", content)
    out = {"content": content, "tool_calls": calls or None}
    if reasoning:
        out["reasoning"] = str(reasoning)
    return out


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, default=str) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def _append_json_array(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read().strip()
        arr = json.loads(text) if text else []
        arr.append(entry)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(arr, indent=1) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def log_job(job_id: str, what: str, task: str, flavor: str, cost_cap_usd: float, log: str,
            status: str = "RUNNING", cost_usd: float = 0.0, timeout_min: int | None = None,
            started_utc: str | None = None, ran_min: float | None = None) -> None:
    """Append one batch entry to runs/jobs.json (same shape as the existing entries)."""
    _append_json_array(RUNS / "jobs.json", {
        "job_id": job_id, "what": what, "task": task, "flavor": flavor, "timeout_min": timeout_min,
        "cost_cap_usd": cost_cap_usd, "started_utc": started_utc, "log": log, "status": status,
        "cost_usd": round(cost_usd, 6), "ran_min": ran_min,
    })


def log_spend(service: str, usd: float, what: str) -> None:
    """Append one entry to runs/spend.json."""
    import datetime
    _append_json_array(RUNS / "spend.json", {
        "service": service, "usd": round(usd, 6), "what": what,
        "date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
    })


def mark_job_done(job_id: str, cost_usd: float, ran_min: float, status: str = "DONE") -> None:
    """Flip a jobs.json entry to DONE with the real cost (matched on job_id)."""
    p = RUNS / "jobs.json"
    with open(p, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        arr = json.loads(f.read().strip() or "[]")
        for e in arr:
            if e.get("job_id") == job_id:
                e["status"], e["cost_usd"], e["ran_min"] = status, round(cost_usd, 6), ran_min
        f.seek(0)
        f.truncate()
        f.write(json.dumps(arr, indent=1) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def forbidden_templates() -> set[str]:
    """The never-train template set (v1 + v2 held-out + opsd), from the eval registry."""
    from sensorbench.eval.run_eval import forbidden_train_templates
    return set(forbidden_train_templates())


def id_seed(item_id: str) -> int | None:
    parts = str(item_id).split("-")
    return int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None


def check_train_item(r: dict, path, source: str, banned: set[str]) -> None:
    """Hard-raise on any non-train split, seed >= 1e6 (eval/fresh/unseen/eval_real/heldout_real), id seed >= 1e6,
    or held-out template. ``path`` is only used for the error message."""
    seed = r.get("seed")
    if seed is None or not isinstance(seed, int) or seed >= EVAL_SEED_FLOOR:
        raise SystemExit(f"LEAKAGE: {r.get('id')} in {path} has seed {seed!r} >= {EVAL_SEED_FLOOR}")
    if r.get("split", "train" if source == "v3_train" else "train_real") not in ("train", "train_real"):
        raise SystemExit(f"LEAKAGE: {r.get('id')} in {path} has non-train split {r.get('split')!r}")
    if r.get("template") in banned:
        raise SystemExit(f"LEAKAGE: {r.get('id')} has held-out template {r.get('template')}")
    if id_seed(r["id"]) is not None and id_seed(r["id"]) >= EVAL_SEED_FLOOR:
        raise SystemExit(f"LEAKAGE: {r.get('id')} id seed >= {EVAL_SEED_FLOOR}")


def load_train_items() -> list[dict]:
    """The ONLY item files this pipeline may read: v3 train (seeds < 1e6) and train_real. Each row gets
    ``_data_root`` and ``_source``. Hard-raises on anything else (see check_train_item)."""
    banned = forbidden_templates()
    out = []
    for path, data_root, source in ((V3_TRAIN_ITEMS, V3_DATA_ROOT, "v3_train"),
                                    (REAL_TRAIN_ITEMS, REAL_DATA_ROOT, "train_real")):
        for r in read_jsonl(path):
            check_train_item(r, path, source, banned)
            out.append({**r, "_data_root": str(data_root), "_source": source})
    return out


def check_spend_guard(provider: str, planned_usd: float) -> float:
    """Refuse a batch that would push the provider past 80% of its credit; returns USD left before the limit."""
    from sensorbench import spend_guard
    return spend_guard.check(provider, planned_usd)


def now_utc() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def ran_min(self) -> float:
        return round((time.time() - self.t0) / 60.0, 2)
