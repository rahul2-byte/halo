"""Poll a vLLM server's Prometheus /metrics and report queue depth, KV-cache use, decode speed and prefix-cache hits.

Read-only and best effort: a failed scrape is logged once and polling continues. Metric names differ between vLLM
releases, so each quantity takes the first name present in a scrape.
"""
from __future__ import annotations

import threading
import time
import urllib.request
from collections.abc import Callable

GAUGES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}
COUNTERS = {
    "gen_tokens": ("vllm:generation_tokens_total",),
    "prompt_tokens": ("vllm:prompt_tokens_total",),
    "prefix_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
    "prefix_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
    "preemptions": ("vllm:num_preemptions_total",),
}


def metrics_url(base_url: str) -> str:
    """``http://host:8000/v1`` -> ``http://host:8000/metrics``."""
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base + "/metrics"


def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name -> value, summed over label sets. Comment and unparseable lines are skipped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, _, value = line.rpartition(" ")
        try:
            number = float(value)
        except ValueError:
            continue
        name = head.split("{", 1)[0]
        out[name] = out.get(name, 0.0) + number
    return out


def _first(samples: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in samples:
            return samples[name]
    return None


def summarize(samples: dict[str, float]) -> dict[str, float | None]:
    """One row per scrape: gauges and counters as found (None when the server does not expose them)."""
    row: dict[str, float | None] = {}
    for key, names in {**GAUGES, **COUNTERS}.items():
        row[key] = _first(samples, names)
    return row


def rates(cur: dict[str, float | None], prev: dict[str, float | None], dt: float) -> dict[str, float | None]:
    """Per-second generation and prompt throughput and the prefix-cache hit rate since the previous scrape."""
    out: dict[str, float | None] = {"gen_tok_s": None, "prompt_tok_s": None, "prefix_hit_rate": None}
    if dt <= 0:
        return out
    if cur["gen_tokens"] is not None and prev["gen_tokens"] is not None:
        out["gen_tok_s"] = (cur["gen_tokens"] - prev["gen_tokens"]) / dt
    if cur["prompt_tokens"] is not None and prev["prompt_tokens"] is not None:
        out["prompt_tok_s"] = (cur["prompt_tokens"] - prev["prompt_tokens"]) / dt
    if all(v is not None for v in (cur["prefix_queries"], prev["prefix_queries"], cur["prefix_hits"], prev["prefix_hits"])):
        dq = cur["prefix_queries"] - prev["prefix_queries"]
        if dq > 0:
            out["prefix_hit_rate"] = (cur["prefix_hits"] - prev["prefix_hits"]) / dq
    return out


def format_line(row: dict, rate: dict) -> str:
    def num(v, fmt):
        return "n/a" if v is None else format(v, fmt)

    kv = row["kv_usage"]
    hit = rate["prefix_hit_rate"]
    return ("[metrics] running={} waiting={} kv={} gen_tok/s={} prompt_tok/s={} prefix_hit={} preemptions={}".format(
        num(row["running"], ".0f"), num(row["waiting"], ".0f"),
        "n/a" if kv is None else f"{kv * 100:.1f}%",
        num(rate["gen_tok_s"], ".1f"), num(rate["prompt_tok_s"], ".1f"),
        "n/a" if hit is None else f"{hit * 100:.1f}%", num(row["preemptions"], ".0f")))


def poll_metrics(url: str, every_s: float, stop: threading.Event, emit: Callable[[str], None] = print) -> None:
    """Scrape ``url`` every ``every_s`` seconds until ``stop`` is set. Rates need two scrapes, so the first line
    comes after the second."""
    prev: dict[str, float | None] | None = None
    prev_t = 0.0
    failing = False
    while not stop.wait(every_s):
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except OSError as exc:
            if not failing:  # log the first failure only, not every tick
                emit(f"[metrics] scrape of {url} failed: {type(exc).__name__}: {exc}")
            failing = True
            continue
        failing = False
        now = time.monotonic()
        cur = summarize(parse_prometheus(text))
        if prev is not None:
            emit(format_line(cur, rates(cur, prev, now - prev_t)))
        prev, prev_t = cur, now


def start_poller(base_url: str, every_s: float, emit: Callable[[str], None] = print) -> threading.Event:
    """Run ``poll_metrics`` on a daemon thread. Returns the Event that stops it."""
    stop = threading.Event()
    threading.Thread(target=poll_metrics, args=(metrics_url(base_url), every_s, stop, emit), daemon=True).start()
    return stop
