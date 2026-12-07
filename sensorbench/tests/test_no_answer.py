"""No-answer shaping (sensorbench/efficiency.py no_answer_term, env.py _apply_no_answer): an episode that ends without
a parseable FINAL_ANSWER must score strictly below a wrong answer, and the term must stay out of the objective."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sensorbench.efficiency import NO_ANSWER_PENALTY, no_answer_term

HERE = Path(__file__).resolve().parent


def test_unanswered_untruncated_episode_is_penalised():
    assert no_answer_term(answered=False, truncated=False, penalty=0.2) == pytest.approx(-0.2)


def test_answered_episode_has_no_term():
    assert no_answer_term(answered=True, truncated=False, penalty=0.2) == 0.0


def test_truncated_episode_is_left_to_the_overlong_term():
    assert no_answer_term(answered=False, truncated=True, penalty=0.2) == 0.0


def test_zero_penalty_is_off_and_negative_is_refused():
    assert no_answer_term(answered=False, truncated=False, penalty=0.0) == 0.0
    with pytest.raises(ValueError):
        no_answer_term(answered=False, truncated=False, penalty=-0.1)


def test_penalty_is_below_the_worst_wrong_answer():
    # worst wrong answer under c2b/c3 shaping: 10 tool turns + forced final at 0.01 each, no length term
    assert -NO_ANSWER_PENALTY < -0.01 * 11


def _total(components):
    return sum(v for k, v in components.items() if k != "reward/objective") + components["reward/objective"]


def test_halo_layer_no_answer_ranks_below_wrong():
    res = subprocess.run([sys.executable, str(HERE / "halo_layer_check.py")], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    if out.get("unavailable"):
        pytest.skip("Halo not importable here")
    na = out["no_answer"]
    assert na["no_answer"]["components"]["reward/no_answer"] == pytest.approx(-0.2)
    assert na["wrong"]["components"]["reward/no_answer"] == 0.0
    assert na["right"]["components"]["reward/no_answer"] == 0.0
    # the objective (what the degenerate-group filter reads) is untouched: 0 for both no-answer and wrong
    assert na["no_answer"]["components"]["reward/objective"] == 0.0 == na["wrong"]["components"]["reward/objective"]
    assert _total(na["no_answer"]["components"]) < _total(na["wrong"]["components"]) < _total(na["right"]["components"])
    assert (na["no_answer"]["answered"], na["wrong"]["answered"]) == (0.0, 1.0)
