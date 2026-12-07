"""--keep-reasoning: msg_to_dict stores provider reasoning under 'reasoning' only when the flag is on."""
import types

from sensorbench.eval import run_hard_api
from sensorbench.scripts import compare_models as cm


def _msg(**fields):
    base = {"content": "answer", "tool_calls": None}
    base.update(fields)
    return types.SimpleNamespace(**base)


def test_flag_off_has_no_reasoning_key_even_when_provider_sends_it():
    msg = _msg(reasoning_content="step by step")
    out = cm.msg_to_dict(msg)
    assert "reasoning" not in out
    assert out == {"content": "answer", "tool_calls": None}
    assert cm.msg_to_dict(msg, keep_reasoning=False) == out


def test_flag_on_stores_reasoning_content_as_reasoning():
    out = cm.msg_to_dict(_msg(reasoning_content="step by step"), keep_reasoning=True)
    assert out["reasoning"] == "step by step"
    assert out["content"] == "answer"


def test_flag_on_falls_back_to_reasoning_field():
    out = cm.msg_to_dict(_msg(reasoning="from the other field"), keep_reasoning=True)
    assert out["reasoning"] == "from the other field"


def test_flag_on_with_empty_reasoning_has_no_key():
    assert "reasoning" not in cm.msg_to_dict(_msg(reasoning_content="", reasoning=None), keep_reasoning=True)
    assert "reasoning" not in cm.msg_to_dict(_msg(), keep_reasoning=True)


def test_run_hard_api_passes_keep_reasoning_flag_only_when_configured():
    base = {"run": {"items": "i", "data_root": "d", "ids_file": "f", "out_root": "o", "seeds": "0", "max_tokens": 8,
                    "temperature": 0.7, "top_p": 0.8, "concurrency": 1, "api_global_cap_usd": 5.0, "ledger": "l",
                    "rate_frac": 0.75, "smoke_items": 2},
            "models": {"m": {"provider": "nebius", "model": "x", "max_usd": 1.0, "rpm_limit": 1, "tpm_limit": 1,
                             "rate_window_s": 60, "price": [1, 1, 1], "thinking": "default"}}}
    assert "--keep-reasoning" not in run_hard_api.argv_for(base, "m", smoke=False)
    base["models"]["m"]["keep_reasoning"] = True
    assert run_hard_api.argv_for(base, "m", smoke=False)[-1] == "--keep-reasoning"
