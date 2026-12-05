import json
import multiprocessing

import pytest

from sensorbench import spend_guard as sg


@pytest.fixture
def files(tmp_path, monkeypatch):
    services = {"services": [
        {"name": "HF Jobs", "credit_usd": 150, "spent_floor_usd": 1.0},
        {"name": "Nebius Token Factory", "credit_usd": "100"},
        {"name": "Mistral", "credit_usd": 100},
        {"name": "OpenRouter", "credit_usd": None},
        {"name": "White Circle", "credit_usd": None},
        {"name": "Tavily", "credit_usd": None, "is_money": False},
    ]}
    spend = [{"service": "Mistral", "usd": 70.0, "what": "x", "date": "2026-12-03"},
             {"service": "Nebius Token Factory", "usd": 10.0, "what": "y", "date": "2026-12-03"}]
    paths = {"SPEND_GUARD_SERVICES": tmp_path / "services.json", "SPEND_GUARD_SPEND": tmp_path / "spend.json",
             "SPEND_GUARD_LEDGER": tmp_path / "ledger.jsonl", "SPEND_GUARD_JOBS": tmp_path / "jobs.json"}
    paths["SPEND_GUARD_SERVICES"].write_text(json.dumps(services))
    paths["SPEND_GUARD_SPEND"].write_text(json.dumps(spend))
    paths["SPEND_GUARD_JOBS"].write_text(json.dumps([{"cost_usd": 3.0}, {"cost_usd": None}]))
    for k, v in paths.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setenv("SPEND_GUARD_OFFLINE", "1")
    return paths


def test_credits_overrides_and_defaults(files):
    assert sg.credit_usd("nebius") == 150.0  # override: services.json is not in USD for Nebius
    assert sg.credit_usd("Mistral") == 100.0
    assert sg.credit_usd("openrouter") == 5.0  # config default when the live lookup is off
    assert sg.credit_usd("openrouter", live=(12.0, 1.0)) == 12.0
    assert sg.credit_usd("White Circle") is None
    assert sg.credit_usd("tavily") is None


def test_check_at_80_percent(files):
    assert sg.check("mistral", 10.0) == pytest.approx(0.0)  # 70 + 10 == 80, allowed
    with pytest.raises(sg.SpendLimitError):
        sg.check("mistral", 10.01)
    with pytest.raises(ValueError):
        sg.check("mistral", -1)


def test_unknown_credit_fails_closed(files):
    with pytest.raises(sg.SpendLimitError):
        sg.check("White Circle", 0.0)


def test_hf_spend_uses_max_of_sources(files):
    assert sg.spent_usd("hf") == 3.0  # jobs.json cost beats the $1 floor and the empty spend sum
    sg.record("hf", 5.0, "job")
    assert sg.spent_usd("HF Jobs") == 5.0


def test_openrouter_live_usage(files):
    assert sg.spent_usd("openrouter", live=(5.0, 3.9)) == 3.9


def test_record_appends_and_counts(files):
    e = sg.record("nebius", 2.5, "batch")
    assert e["service"] == "Nebius Token Factory"
    assert sg.spent_usd("nebius") == pytest.approx(12.5)
    with pytest.raises(sg.SpendLimitError):
        sg.check("nebius", 120 - 12.5 + 0.01)


def _record_many(n):
    for _ in range(n):
        sg.record("mistral", 0.01, "p")


def test_record_concurrent_lines_intact(files):
    procs = [multiprocessing.Process(target=_record_many, args=(50,)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    lines = files["SPEND_GUARD_LEDGER"].read_text().splitlines()
    assert len(lines) == 200 and all(json.loads(line)["usd"] == 0.01 for line in lines)


def test_cli(files, capsys):
    assert sg.main(["check", "mistral", "5"]) == 0
    assert sg.main(["check", "mistral", "50"]) == 1
    assert sg.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Mistral" in out and "80.00" in out
    assert sg.main(["bogus"]) == 2
