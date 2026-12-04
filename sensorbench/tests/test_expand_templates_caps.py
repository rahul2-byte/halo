"""expand_templates: cap counting and --more-families spec parsing, no network."""
import json

import pytest

from sensorbench.scripts import expand_templates as et


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(et, "WORK", tmp_path)
    monkeypatch.setattr(et, "CAND", tmp_path / "cand")
    monkeypatch.setitem(et.CAP, "mistral", 4.5)
    return tmp_path


def test_cap_counts_logged_calls_even_without_spend_json(work):
    # 1.5M in x $2 + 0.25M out x $6 = $4.5 on mistral-large, only in calls.jsonl
    (work / "calls.jsonl").write_text(json.dumps({"t": 1, "provider": "mistral", "model": "mistral-large-latest",
                                                  "in": 1_500_000, "out": 250_000, "tag": "x"}) + "\n")
    assert et.over_cap("mistral") and not et.over_cap("nebius")
    et.CAP["mistral"] = 5.0
    assert not et.over_cap("mistral")


def test_chat_refuses_at_cap(work, monkeypatch):
    monkeypatch.setitem(et.CAP, "mistral", 0.0)
    with pytest.raises(et.CapReached):
        et.chat("mistral-large-latest", [{"role": "user", "content": "hi"}])


def test_cli_sets_caps(work, monkeypatch):
    seen = {}
    monkeypatch.setitem(et.__dict__, "stage_accept", lambda a: seen.update(m=et.CAP["mistral"], n=et.CAP["nebius"]))
    monkeypatch.setattr(et, "spend_state", lambda: {"mistral": {"usd": 0}, "nebius": {"usd": 0}})
    et.main(["accept", "--cap-mistral", "3", "--cap-nebius", "0.5"])
    assert seen == {"m": 3.0, "n": 0.5}


def test_parse_new_specs_filters():
    ok = {"family": "vibration", "tier": "easy", "name": "rms_window", "concept": "c", "answer_type": "float"}
    obj = {"specs": [ok, {**ok, "name": "bad name"}, {**ok, "family": "quality", "name": "z"}, {**ok, "tier": "x", "name": "w"},
                     {**ok, "answer_type": "dict", "name": "v"}, dict(ok)]}  # last = duplicate id
    out = et.parse_new_specs(obj, {"resample.bucket_mean"}, "m")
    assert list(out) == ["vibration.easy.rms_window"] and out["vibration.easy.rms_window"]["proposer"] == "m"


def test_more_families_appends_with_fake_chat(work, monkeypatch):
    (work / "specs.json").write_text(json.dumps({"quality.easy": {"family": "quality", "name": "a", "title": "T", "tier": "easy"}}))
    reply = {"specs": [{"family": "vibration", "tier": "medium", "name": "rms", "concept": "c", "answer_type": "float"}]}
    seen = {}

    def fake_chat(model, messages, **kw):
        seen["prompt"] = messages[-1]["content"]
        return json.dumps(reply)

    monkeypatch.setattr(et, "chat", fake_chat)
    monkeypatch.setattr(et, "load_env", lambda: None)
    et.stage_specs(type("A", (), {"more_families": 1})())
    specs = json.loads((work / "specs.json").read_text())
    assert set(specs) == {"quality.easy", "vibration.medium.rms"}
    assert "quality.a: T" in seen["prompt"] and "resample.bucket_mean" in seen["prompt"]
