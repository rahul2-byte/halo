"""Why a truncated episode ended, one cause per episode, so the rollout metrics say what bound it.

Each cause is logged as a 0/1 episode metric; the round's mean is that cause's share of the episodes. Causes are
exclusive and checked in this order: the output budget ran out (it ends the episode on its last turn), then the turn
cap, then a turn the engine cut that was not recovered. Stdlib only.
"""

TRUNC_TURN_CAP = "trunc_turn_cap"
TRUNC_TOKEN_BUDGET = "trunc_token_budget"
TRUNC_TURN_LENGTH = "trunc_turn_length"
TRUNC_OTHER = "trunc_other"
TRUNCATION_CAUSES = (TRUNC_TURN_CAP, TRUNC_TOKEN_BUDGET, TRUNC_TURN_LENGTH, TRUNC_OTHER)


def truncation_cause(
    *, truncated: bool, num_turns: int, max_turns: int, budget_exhausted: bool, cut_turns: int
) -> str | None:
    """The cause of a truncated episode, or None when it was not truncated."""
    if not truncated:
        return None
    if budget_exhausted:
        return TRUNC_TOKEN_BUDGET
    if num_turns >= max_turns:
        return TRUNC_TURN_CAP
    if cut_turns > 0:
        return TRUNC_TURN_LENGTH
    return TRUNC_OTHER


def cause_indicators(cause: str | None) -> dict[str, float]:
    """A 0/1 value per cause, 1.0 only for ``cause``."""
    return {name: float(cause == name) for name in TRUNCATION_CAUSES}
