"""Overlong penalty on budget-cut episodes (sensorbench/efficiency.py). Fails without the overlong term: the import breaks,
and a truncated episode would score the same as an answered wrong one."""

import pytest

from sensorbench.efficiency import overlong_term


def test_truncated_episode_loses_the_penalty():
    assert overlong_term(truncated=True, penalty=0.2) == pytest.approx(-0.2)


def test_answered_episode_has_no_overlong_term():
    assert overlong_term(truncated=False, penalty=0.2) == 0.0


def test_default_penalty_is_off():
    assert overlong_term(truncated=True, penalty=0.0) == 0.0


def test_negative_penalty_is_refused():
    with pytest.raises(ValueError):
        overlong_term(truncated=True, penalty=-0.1)
