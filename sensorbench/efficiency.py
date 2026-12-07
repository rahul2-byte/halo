"""Episode efficiency shaping for SensorBench RL: a length term on correct answers and a per-tool-call cost.

Research basis: the length penalty on correct answers in Kimi k1.5 (Team Kimi, 2025) and Arora & Zanette,
"Training Language Models to Reason Efficiently" (2025). Their group-normalised form needs every rollout's length in
the group, which the environment does not see, so this is the fixed-budget form: a correct answer loses
``length_penalty * min(1, tokens / budget)``. Tokens are estimated as characters / 4 (no tokenizer in the env).
Every tool turn costs ``tool_call_penalty``, correct or not. Both terms are 0.0 at the defaults.
"""

CHARS_PER_TOKEN = 4


def efficiency_terms(
    *,
    correct: bool,
    assistant_chars: int,
    tool_turns: int,
    length_penalty: float,
    length_budget_tokens: int,
    tool_call_penalty: float,
) -> tuple[float, float]:
    """Return ``(length_term, tool_term)``, both ``<= 0``; the caller adds them to the episode reward."""
    if length_budget_tokens < 1:
        raise ValueError(f"length_budget_tokens must be >= 1, got {length_budget_tokens}")
    length_term = 0.0
    if correct and length_penalty:
        est_tokens = assistant_chars / CHARS_PER_TOKEN
        length_term = -abs(length_penalty) * min(1.0, est_tokens / length_budget_tokens)
    tool_term = -abs(tool_call_penalty) * max(0, tool_turns) if tool_call_penalty else 0.0
    return length_term, tool_term


def overlong_term(*, truncated: bool, penalty: float) -> float:
    """``-penalty`` for an episode the token budget or the engine cut short, else 0.0.

    DAPO's overlong penalty (Yu et al. 2025, arXiv:2503.14476). A cut episode answers nothing, so its objective is 0
    like a wrong answer's; this term makes it score strictly below one, so the policy learns to stop rather than run
    to the cap. A ``penalty`` below 0 is refused.
    """
    if penalty < 0:
        raise ValueError(f"overlong penalty must be >= 0, got {penalty}")
    return -penalty if truncated and penalty else 0.0


NO_ANSWER_PENALTY = 0.2  # c3 value: below the worst wrong answer (10 tool turns + forced reply cost 0.11 at 0.01 each)


def no_answer_term(*, answered: bool, truncated: bool, penalty: float) -> float:
    """``-penalty`` for an episode that ended without a parseable FINAL_ANSWER and was not cut short, else 0.0.

    A cut episode already takes ``overlong_term``; this covers the rest (the forced final reply with no answer line, a
    reply that stops calling tools without answering). Its objective is 0 like a wrong answer's, so without this term
    giving up ties with guessing. A ``penalty`` below 0 is refused.
    """
    if penalty < 0:
        raise ValueError(f"no-answer penalty must be >= 0, got {penalty}")
    return -penalty if penalty and not answered and not truncated else 0.0
