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


def test_parse_new_specs_accepts_alternate_shapes_and_logs_reasons():
    ok = {"family": "vibration", "tier": "easy", "name": "rms_window", "concept": "c", "answer_type": "float"}
    rej = []
    assert list(et.parse_new_specs([ok], set(), "m", rej)) == ["vibration.easy.rms_window"]  # bare list
    assert list(et.parse_new_specs({"question_types": [ok]}, set(), "m", rej)) == ["vibration.easy.rms_window"]  # other key
    bad = [{**ok, "family": "Quality Flags"}, {**ok, "family": "quality", "name": "a"}, {**ok, "tier": "x", "name": "b"},
           {**ok, "answer_type": "dict", "name": "c"}, "junk"]
    assert et.parse_new_specs({"specs": bad}, set(), "m", rej) == {}
    assert len(rej) == 5 and any("answer_type" in r for r in rej) and any("already exists" in r for r in rej)


def test_more_families_saves_raw_and_survives_non_json(work, monkeypatch, capsys):
    (work / "specs.json").write_text("{}")
    monkeypatch.setattr(et, "chat", lambda *a, **k: "I cannot comply")
    monkeypatch.setattr(et, "load_env", lambda: None)
    et.stage_specs(type("A", (), {"more_families": 3})())
    assert (work / "specs_more_raw.txt").read_text() == "I cannot comply"
    assert "not JSON" in capsys.readouterr().out


def test_model_flags_route_provider_and_price(work, monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, name):
            self.chat = type("C", (), {"completions": type("D", (), {"create": staticmethod(lambda **kw: calls.append((name, kw)) or _resp())})})()

    def _resp():
        from types import SimpleNamespace as NS
        return NS(choices=[NS(message=NS(content="ok"))], usage=NS(prompt_tokens=1_000_000, completion_tokens=100_000,
                  prompt_tokens_details=NS(cached_tokens=500_000)))

    monkeypatch.setitem(et._clients, "openrouter", FakeClient("openrouter"))
    monkeypatch.setitem(et._clients, "nebius", FakeClient("nebius"))
    monkeypatch.setattr(et, "load_env", lambda: None)
    et.main.__globals__["MODEL_OVERRIDE"].update(spec="openrouter:openai/gpt-6.2-sol")
    try:
        et.chat(et.model_for("spec", et.MISTRAL_LARGE), [{"role": "user", "content": "x"}])
        et.chat("zai-org/GLM-5.4", [{"role": "user", "content": "x"}])
    finally:
        et.MODEL_OVERRIDE.clear()
    assert [c[0] for c in calls] == ["openrouter", "nebius"] and calls[0][1]["model"] == "openai/gpt-6.2-sol"
    spend = et.spend_state()
    assert spend["openrouter"]["usd"] == pytest.approx(0.5 * 2 + 0.5 * 2 + 0.1 * 10)  # unknown cached price = input price
    assert spend["nebius"]["usd"] == pytest.approx(0.5 * 1.40 + 0.5 * 0.26 + 0.1 * 4.40)
    et.CAP["openrouter"] = 0.0
    with pytest.raises(et.CapReached):
        et.chat("openrouter:openai/gpt-6.2-sol", [{"role": "user", "content": "x"}])
    et.CAP["openrouter"] = 3.0


def _fake_resp(content, finish="stop"):
    from types import SimpleNamespace as NS
    return NS(choices=[NS(message=NS(content=content), finish_reason=finish)], usage=NS(prompt_tokens=10, completion_tokens=5))


def _client(script, seen):
    from types import SimpleNamespace as NS

    def create(**kw):
        seen.append(kw)
        return script[min(len(seen) - 1, len(script) - 1)]
    return NS(chat=NS(completions=NS(create=create)))


def test_chat_doubles_max_tokens_once_on_length_or_empty(work, monkeypatch):
    seen = []
    monkeypatch.setitem(et._clients, "nebius", _client([_fake_resp("", "length"), _fake_resp("x = 1", "stop")], seen))
    out = et.chat("nebius:moonshotai/Kimi-K3.1-Pro", [{"role": "user", "content": "q"}], max_tokens=7000)
    assert out == "x = 1" and [k["max_tokens"] for k in seen] == [7000, 14000]


def test_reasoning_effort_passed_and_dropped_on_400(work, monkeypatch):
    seen = []

    class Bad(Exception):
        status_code = 400

    def create(**kw):
        seen.append(kw)
        if "extra_body" in kw:
            raise Bad("unknown field reasoning_effort")
        return _fake_resp("ok")

    from types import SimpleNamespace as NS
    monkeypatch.setitem(et._clients, "nebius", NS(chat=NS(completions=NS(create=create))))
    et.REASONING_EFFORT[:] = ["low"]
    try:
        assert et.chat("nebius:zai-org/GLM-5.4", [{"role": "user", "content": "q"}]) == "ok"
    finally:
        et.REASONING_EFFORT.clear()
    assert seen[0]["extra_body"] == {"reasoning_effort": "low"} and "extra_body" not in seen[1]


def test_code_stage_never_writes_empty_or_broken_file(work, monkeypatch):
    (work / "cand").mkdir()
    (work / "specs.json").write_text(json.dumps({"a.easy": {"family": "a", "name": "n", "tier": "easy"},
                                                 "b.easy": {"family": "b", "name": "m", "tier": "easy"}}))
    monkeypatch.setattr(et, "load_env", lambda: None)
    monkeypatch.setattr(et, "interface_text", lambda: "iface")
    replies = {"a": "", "b": "```python\ndef build(:\n```"}
    monkeypatch.setattr(et, "chat", lambda model, msgs, **kw: replies["a" if "ID = a." in msgs[-1]["content"] else "b"])
    et.stage_code(type("A", (), {"only": None, "concurrency": 1})())
    assert list((work / "cand").iterdir()) == []
    assert et.code_error("x = 1") is None
