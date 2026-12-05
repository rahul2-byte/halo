"""Provider endpoints, per-model prices and `provider:model` parsing shared by the LLM glue scripts."""
from __future__ import annotations

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/"
MISTRAL_URL = "https://api.mistral.ai/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
BASETEN_URL = "https://inference.baseten.co/v1"
PROVIDERS = {
    "nebius": dict(url=NEBIUS_URL, key="NEBIUS_API_KEY"),
    "mistral": dict(url=MISTRAL_URL, key="MISTRAL_API_KEY"),
    "openrouter": dict(url=OPENROUTER_URL, key="OPENROUTER_API_KEY"),
    "baseten": dict(url=BASETEN_URL, key="BASETEN_API_KEY", auth_scheme="Api-Key"),  # header: Authorization: Api-Key <key>
}
# (provider, model) -> USD per 1M tokens (input, output, cached input); cached defaults to the input price when unknown
PRICES = {
    ("nebius", "deepseek-ai/DeepSeek-V4-Pro-0813"): (1.32, 3.96, 0.04),
    ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"): (0.30, 1.20, 0.006),
    ("nebius", "moonshotai/Kimi-K3.1-Pro"): (2.0, 10.0, 0.20),
    ("nebius", "zai-org/GLM-5.3-Flash"): (0.15, 0.50, 0.03),
    ("nebius", "zai-org/GLM-5.3"): (1.40, 4.40, 0.26),
    ("nebius", "zai-org/GLM-5.4"): (1.40, 4.40, 0.26),
    ("baseten", "deepseek-ai/DeepSeek-V4-Pro-0813"): (1.32, 3.96, 0.132),
    ("baseten", "zai-org/GLM-5.3-Flash"): (0.15, 0.50, 0.03),
    ("openrouter", "openai/gpt-6.2-sol"): (2.0, 10.0, None),
    # conservative list prices: real Mistral prices are lower, so tracked spend is an upper bound
    ("mistral", "mistral-large-latest"): (2.0, 6.0, None),
    ("mistral", "codestral-latest"): (0.3, 0.9, None),
    ("mistral", "mistral-small-latest"): (0.2, 0.6, None),
}
DEFAULT_PRICE = (2.0, 10.0, None)


def parse_model(spec: str, default_provider: str | None = None) -> tuple[str, str]:
    """'nebius:deepseek-ai/X' -> ('nebius', 'deepseek-ai/X'). A bare name must be a known model or a mistral name."""
    head, sep, rest = spec.partition(":")
    if sep and head in PROVIDERS:
        return head, rest
    known = [p for (p, m) in PRICES if m == spec]
    if known:
        return known[0], spec
    if default_provider:
        return default_provider, spec
    if spec.startswith(("mistral", "codestral", "ministral", "magistral", "devstral")):
        return "mistral", spec
    raise ValueError(f"unknown model {spec!r}: write it as provider:model with provider in {sorted(PROVIDERS)}")


def price_for(provider: str, model: str) -> tuple[float, float, float]:
    pi, po, pc = PRICES.get((provider, model), DEFAULT_PRICE)
    return pi, po, pi if pc is None else pc


def cost_usd(provider: str, model: str, tin: int, tout: int, cached: int = 0) -> float:
    """USD for one call; `tin` is the full prompt token count, `cached` of which were billed at the cached rate."""
    pi, po, pc = price_for(provider, model)
    cached = min(max(cached, 0), tin)
    return ((tin - cached) * pi + cached * pc + tout * po) / 1e6


def cached_tokens(usage) -> int:
    d = getattr(usage, "prompt_tokens_details", None)
    return int(getattr(d, "cached_tokens", 0) or 0) if d is not None else 0
