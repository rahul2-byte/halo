"""vLLM /metrics polling: parsing, rates and the poll loop against a local HTTP server (no vLLM, no network beyond loopback)."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sensorbench.eval import vllm_metrics as vm

SCRAPE = """# HELP vllm:num_requests_running Number of requests running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 3.0
vllm:num_requests_waiting{model_name="m"} 1.0
vllm:kv_cache_usage_perc{model_name="m"} 0.25
vllm:generation_tokens_total{model_name="m"} 1000.0
vllm:prompt_tokens_total{model_name="m"} 5000.0
vllm:prefix_cache_queries_total{model_name="m"} 400.0
vllm:prefix_cache_hits_total{model_name="m"} 100.0
vllm:num_preemptions_total{model_name="m"} 0.0
this line is not a metric
"""


def test_metrics_url_strips_v1():
    assert vm.metrics_url("http://h:8000/v1") == "http://h:8000/metrics"
    assert vm.metrics_url("http://h:8000/v1/") == "http://h:8000/metrics"
    assert vm.metrics_url("http://h:8000") == "http://h:8000/metrics"


def test_parse_skips_comments_and_bad_lines_and_sums_label_sets():
    text = 'vllm:generation_tokens_total{engine="0"} 10\nvllm:generation_tokens_total{engine="1"} 5\nbad line x\n# c\n'
    assert vm.parse_prometheus(text) == {"vllm:generation_tokens_total": 15.0}


def test_summarize_reads_the_names_present():
    row = vm.summarize(vm.parse_prometheus(SCRAPE))
    assert row["running"] == 3 and row["waiting"] == 1 and row["kv_usage"] == 0.25
    assert row["gen_tokens"] == 1000 and row["prefix_queries"] == 400 and row["preemptions"] == 0


def test_summarize_falls_back_to_older_metric_names():
    old = "vllm:gpu_prefix_cache_queries_total 50\nvllm:gpu_prefix_cache_hits_total 20\nvllm:gpu_cache_usage_perc 0.5\n"
    row = vm.summarize(vm.parse_prometheus(old))
    assert row["prefix_queries"] == 50 and row["prefix_hits"] == 20 and row["kv_usage"] == 0.5


def test_missing_metrics_are_none_not_zero():
    row = vm.summarize({})
    assert all(v is None for v in row.values())


def test_rates_between_two_scrapes():
    prev = vm.summarize(vm.parse_prometheus(SCRAPE))
    cur = dict(prev, gen_tokens=prev["gen_tokens"] + 600, prompt_tokens=prev["prompt_tokens"] + 3000,
               prefix_queries=prev["prefix_queries"] + 200, prefix_hits=prev["prefix_hits"] + 150)
    r = vm.rates(cur, prev, dt=30.0)
    assert r["gen_tok_s"] == 20.0 and r["prompt_tok_s"] == 100.0
    assert r["prefix_hit_rate"] == 0.75  # 150 hits of 200 queries in the window


def test_rates_need_a_positive_interval_and_queries():
    prev = vm.summarize(vm.parse_prometheus(SCRAPE))
    assert vm.rates(prev, prev, dt=0)["gen_tok_s"] is None
    assert vm.rates(prev, prev, dt=10)["prefix_hit_rate"] is None  # no new queries in the window


def test_format_line_names_every_field():
    prev = vm.summarize(vm.parse_prometheus(SCRAPE))
    cur = dict(prev, gen_tokens=prev["gen_tokens"] + 600)
    line = vm.format_line(cur, vm.rates(cur, prev, dt=30.0))
    for field in ("running=3", "waiting=1", "kv=25.0%", "gen_tok/s=20.0", "preemptions=0"):
        assert field in line


class _Handler(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):  # every scrape reports 600 more generation tokens
        type(self).hits += 1
        body = (f"vllm:num_requests_running 2\nvllm:generation_tokens_total {600 * type(self).hits}\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # keep test output quiet
        pass


def _wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_poller_logs_rates_from_a_live_endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    lines = []
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        stop = vm.start_poller(base, every_s=0.05, emit=lines.append)
        assert _wait_for(lambda: any("gen_tok/s=" in l for l in lines))
        stop.set()
    finally:
        server.shutdown()
    good = [l for l in lines if "gen_tok/s=" in l]
    assert good and "running=2" in good[0] and "gen_tok/s=n/a" not in good[0]


def test_poller_logs_a_failed_scrape_once_and_keeps_going():
    lines = []
    stop = threading.Event()
    t = threading.Thread(target=vm.poll_metrics, args=("http://127.0.0.1:9/metrics", 0.02, stop, lines.append), daemon=True)
    t.start()
    time.sleep(0.3)
    stop.set()
    t.join(5)
    assert not t.is_alive()
    assert len(lines) == 1 and "scrape of http://127.0.0.1:9/metrics failed" in lines[0]
