import pytest

from sensorbench.efficiency import CHARS_PER_TOKEN, efficiency_terms


def _terms(**kw):
    base = dict(correct=True, assistant_chars=4 * 1024, tool_turns=3, length_penalty=0.2,
                length_budget_tokens=4096, tool_call_penalty=0.01)
    base.update(kw)
    return efficiency_terms(**base)


def test_defaults_off_gives_zero_terms():
    assert _terms(length_penalty=0.0, tool_call_penalty=0.0) == (0.0, 0.0)


def test_length_penalty_scales_with_tokens_on_correct_answers():
    half, _ = _terms(assistant_chars=2048 * CHARS_PER_TOKEN)  # 2048 est. tokens of a 4096 budget
    full, _ = _terms(assistant_chars=4096 * CHARS_PER_TOKEN)
    assert half == pytest.approx(-0.1)
    assert full == pytest.approx(-0.2)


def test_length_penalty_is_capped_at_its_value_past_the_budget():
    capped, _ = _terms(assistant_chars=100000 * CHARS_PER_TOKEN)
    assert capped == pytest.approx(-0.2)


def test_length_penalty_only_on_correct_answers():
    length, _ = _terms(correct=False)
    assert length == 0.0


def test_tool_call_cost_applies_to_wrong_answers_too():
    _, tool = _terms(correct=False, tool_turns=5, tool_call_penalty=0.01)
    assert tool == pytest.approx(-0.05)


def test_terms_never_positive_even_with_negative_inputs():
    length, tool = _terms(length_penalty=-0.2, tool_call_penalty=-0.01)
    assert length <= 0.0 and tool <= 0.0


def test_budget_must_be_positive():
    with pytest.raises(ValueError):
        _terms(length_budget_tokens=0)
