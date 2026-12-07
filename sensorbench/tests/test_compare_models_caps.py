"""API runner money and rate guards: projected-cost refusal, global cap, smoke gate, pacing, thinking switch."""
import json

import pytest

from sensorbench.scripts import compare_models as cm

PRICE = (1.0, 2.0, 0.1)   # $/M in, out, cached


def test_budget_refuses_a_request_whose_worst_case_would_cross_the_cap():
    b2 = cm.Budget(100, 1.0, PRICE)
    b2.usd = 0.97
    b2.take(10_000, 5_000)                                            # 0.97 + 0.01 + 0.01 = 0.99 <= 1.0
    b2.usd = 0.99
    with pytest.raises(cm.BudgetExhausted):
        b2.take(10_000, 5_000)                                        # 0.99 + 0.02 > 1.0


def test_global_cap_counts_latest_line_per_run_and_refuses(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in [
        {"out": "a", "usd": 1.0}, {"out": "a", "usd": 2.5}, {"out": "b", "usd": 3.0}, {"out": "me", "usd": 9.0}]))
    assert cm.ledger_total(ledger) == pytest.approx(14.5)
    assert cm.ledger_total(ledger, exclude_out="me") == pytest.approx(5.5)
    assert cm.check_global_cap(ledger, "me", run_cap=4.0, global_cap=10.0) == pytest.approx(4.5)
    with pytest.raises(SystemExit):
        cm.check_global_cap(ledger, "me", run_cap=4.6, global_cap=10.0)


def test_smoke_projection_and_gate(tmp_path):
    recs = [{"usd": 0.01}] * 19 + [{"usd": 0.03}]
    sm = cm.projected_cost(recs, 200)
    assert sm["usd_per_episode"] == pytest.approx(0.011) and sm["projected_usd"] == pytest.approx(2.2)
    with pytest.raises(SystemExit):
        cm.smoke_gate(tmp_path, 3.0)                                 # no smoke.json yet
    (tmp_path / "smoke.json").write_text(json.dumps(sm))
    assert cm.smoke_gate(tmp_path, 3.0)["projected_usd"] == pytest.approx(2.2)
    with pytest.raises(SystemExit):
        cm.smoke_gate(tmp_path, 2.0)


def test_failed_episodes_do_not_lower_the_projection():
    sm = cm.projected_cost([{"usd": 0.02}, {"usd": 0.0, "failure": "api"}], 100)
    assert sm["usd_per_episode"] == pytest.approx(0.02)


def test_pacer_keeps_requests_and_tokens_under_the_fraction():
    now = {"t": 0.0}
    slept = []

    def sleep(s):
        slept.append(s)
        now["t"] += s

    p = cm.RatePacer(rpm=8, tpm=1000, frac=0.75, window_s=60, clock=lambda: now["t"], sleep=sleep)
    assert (p.req_cap, p.tok_cap) == (6, 750)
    for _ in range(6):
        p.acquire(100)
    assert not slept                                   # 6 requests, 600 tokens: inside the caps
    p.acquire(100)                                     # 7th request must wait for the window to roll
    assert slept and now["t"] >= 60
    now["t"] = 1000.0
    ev = p.acquire(700)
    p.settle(ev, 10)                                   # real usage replaces the reservation
    p.acquire(700)                                     # fits only because the first was settled at 10 tokens


def test_thinking_body_is_explicit_per_provider():
    assert cm.thinking_body("nebius", "default", None) == {}
    assert cm.thinking_body("nebius", "off", None) == {"chat_template_kwargs": {"enable_thinking": False}}
    assert cm.thinking_body("openrouter", "on", "high") == {"reasoning": {"enabled": True, "effort": "high"}}


def test_guard_out_allows_eval_hard_root_only():
    assert cm.guard_out(cm.EVAL_HARD_ROOT / "m") == (cm.EVAL_HARD_ROOT / "m").resolve()
    with pytest.raises(SystemExit):
        cm.guard_out(cm.WHITE / "runs" / "eval40" / "raw")
