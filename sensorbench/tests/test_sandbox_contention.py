"""CPU-contention guard (2026-12-07): sandbox kills are counted, an eval refuses a score without the count, runs above
1% kills are 'contended', and sandbox execution is capped to the CPUs so the 10 s wall-clock limit is not oversubscribed."""
import threading
import time
from pathlib import Path

import pytest

from sensorbench import sandbox as sb
from sensorbench.eval import compare_hard as ch
from sensorbench.eval import run_eval as re_

KILL = sb.RunResult(timed_out=True, timeout=10.0, returncode=-9)


def test_kill_text_matches_render_and_tool_message():
    assert sb.is_kill_text(KILL.render())
    assert sb.is_kill_text(sb.tool_message(KILL))  # "Error: ..." prefix in the pure loop
    assert not sb.is_kill_text(sb.RunResult(stdout="ok").render())
    msgs = [{"role": "assistant", "content": KILL.render()},  # only tool messages count
            {"role": "tool", "content": sb.tool_message(KILL)},
            {"role": "tool", "content": "42"}]
    assert sb.count_kills(msgs) == 1
    assert sb.count_kills(None) == 0


@pytest.mark.parametrize("kills,calls,state", [(0, 100, "ok"), (1, 100, "ok"), (25, 1493, "contended"),
                                               (6, 100, "failed"), (0, 0, "ok")])
def test_kill_verdict_thresholds(kills, calls, state):
    v = sb.kill_verdict(kills, calls)
    assert v["sandbox_contention"] == state and v["sandbox_kills"] == kills


class _FakeSession:
    def __init__(self, box):
        self.box = box

    def run(self, code, timeout=sb.DEFAULT_TIMEOUT):
        b = self.box
        with b.lock:
            b.active += 1
            b.peak = max(b.peak, b.active)
            b.timeouts.append(timeout)
        time.sleep(0.05)
        with b.lock:
            b.active -= 1
        return sb.RunResult(stdout="x", timed_out=code == "slow", timeout=timeout)

    def close(self):
        pass


class _FakeBackend:
    name = "fake"
    network_mode = "none"

    def __init__(self):
        self.lock, self.active, self.peak, self.timeouts = threading.Lock(), 0, 0, []

    def open_session(self, files, stateful=False):
        return _FakeSession(self)


def test_slot_limit_caps_concurrent_execution_and_counts_kills():
    inner = _FakeBackend()
    box = sb.limit_exec(inner, 2)
    assert box.name == "fake" and box.network_mode == "none"  # attributes pass through
    sessions = [box.open_session({}) for _ in range(8)]
    threads = [threading.Thread(target=s.run, args=("slow" if i == 0 else "fast", 10.0)) for i, s in enumerate(sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inner.peak == 2  # never more than 2 executing at once
    assert set(inner.timeouts) == {10.0}  # the 10 s limit is passed through unchanged (slot wait is outside it)
    assert box.stats["calls"] == 8 and box.stats["kills"] == 1


def test_no_cap_returns_backend_unchanged_and_env_override(monkeypatch):
    inner = _FakeBackend()
    assert sb.limit_exec(inner, 0) is inner
    monkeypatch.setenv("SB_SANDBOX_SLOTS", "5")
    assert sb.default_exec_slots() == 5
    monkeypatch.delenv("SB_SANDBOX_SLOTS")
    assert 1 <= sb.default_exec_slots() <= sb.available_cpus()
    with pytest.raises(ValueError):
        sb.SlotLimitedSandbox(inner, -1)


def test_real_subprocess_sessions_under_slots_do_not_time_out():
    box = sb.limit_exec(sb.SubprocessBackend(256), 2)
    out = []

    def go():
        s = box.open_session({})
        try:
            out.append(s.run("import time; time.sleep(0.3); print('ok')", timeout=5.0))
        finally:
            s.close()
    threads = [threading.Thread(target=go) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 4 and all(r.ok and r.stdout.strip() == "ok" for r in out)
    assert box.stats["kills"] == 0


def _rec(i, kills=None, calls=4):
    r = {"id": f"i{i}", "seed": 0, "template": "t", "family": "f", "tier": "x", "objective": 1.0, "format_ok": True,
         "n_tool_calls": calls, "n_errors": 0, "completion_tokens": 10, "failure": None}
    if kills is not None:
        r["n_kills"] = kills
    return r


def test_eval_refuses_score_without_kill_count():
    with pytest.raises(ValueError, match="n_kills"):
        re_.aggregate([_rec(0, 0), _rec(1)], require_kills=True)
    s = re_.aggregate([_rec(0)])  # other callers (compare_models) keep working, marked unknown
    assert s["sandbox_contention"] == "unknown" and s["sandbox_kills"] is None


def test_eval_marks_contended_run():
    s = re_.aggregate([_rec(0, 1, calls=40), _rec(1, 0, calls=40)], require_kills=True)  # 1/80 = 1.25%
    assert s["sandbox_kills"] == 1 and s["sandbox_contention"] == "contended"
    assert "sandbox kills 1" in re_.format_table(s)
    assert re_.aggregate([_rec(0, 0), _rec(1, 0)], require_kills=True)["sandbox_contention"] == "ok"


def test_run_eval_main_wires_kills_and_slots():
    src = Path(re_.__file__).read_text()
    assert "require_kills=True" in src and '"n_kills": count_kills(messages)' in src
    assert 'summary["sandbox_contention"] != "failed"' in src  # > 5% kills: status ok = False
    assert "limit_exec(sandbox, args.sandbox_slots)" in src


def test_compare_hard_reports_kills_from_messages():
    eps = [{"id": "a", "seed": 0, "objective": 0.0, "format_ok": False, "n_tool_calls": 2, "n_errors": 1,
            "messages": [{"role": "tool", "content": sb.tool_message(KILL)}]},
           {"id": "b", "seed": 0, "objective": 1.0, "format_ok": True, "n_tool_calls": 2, "n_errors": 0, "n_kills": 0,
            "messages": []}]
    st = ch.episode_stats(eps)
    assert st["sandbox_kills"] == 1 and st["sandbox_kill_pct"] == 25.0 and st["sandbox_contention"] == "failed"


def test_modal_eval_requests_cpu_and_caps_slots():
    src = (Path(sb.__file__).parent / "scripts" / "modal" / "eval_app.py").read_text()
    assert "cpu=EVAL_CPU, memory" in src and "cpu=8, memory" not in src
    assert 'env["SB_SANDBOX_SLOTS"] = str(SANDBOX_SLOTS)' in src
    assert "1 <= SANDBOX_SLOTS <= EVAL_CPU" in src
