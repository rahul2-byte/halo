import pytest

from sensorbench.scripts import llm_models as lm


def test_parse_model():
    assert lm.parse_model("nebius:zai-org/GLM-5.4") == ("nebius", "zai-org/GLM-5.4")
    assert lm.parse_model("moonshotai/Kimi-K3.1-Pro") == ("nebius", "moonshotai/Kimi-K3.1-Pro")
    assert lm.parse_model("codestral-latest") == ("mistral", "codestral-latest")
    assert lm.parse_model("openrouter:some/new-model") == ("openrouter", "some/new-model")
    with pytest.raises(ValueError):
        lm.parse_model("mystery/model")


def test_prices_and_cached():
    assert lm.cost_usd("nebius", "deepseek-ai/DeepSeek-V4-Pro-0813", 1_000_000, 1_000_000) == pytest.approx(1.32 + 3.96)
    assert lm.cost_usd("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017", 1_000_000, 0, cached=1_000_000) == pytest.approx(0.006)
    assert lm.cost_usd("openrouter", "openai/gpt-6.2-sol", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert lm.cost_usd("openrouter", "unlisted/model", 1_000_000, 1_000_000) == pytest.approx(12.0)  # default 2 / 10
