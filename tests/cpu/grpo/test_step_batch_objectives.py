"""rollout_objectives: a settled trajectory without the objective component reads 0 and is counted, not a crash."""

from types import SimpleNamespace

import pytest
import torch

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.trainers.grpo.environmental.step_batch import OBJECTIVE_COMPONENT, rollout_objectives


def _settled(components):
    return SimpleNamespace(trajectory=SimpleNamespace(info={REWARD_COMPONENTS_KEY: components}))


def test_missing_objective_component_reads_zero_and_is_counted():
    results = [_settled({OBJECTIVE_COMPONENT: 0.9}), _settled({"tool_turns": -0.1}), SimpleNamespace(trajectory=None)]
    values, missing = rollout_objectives(results, torch.device("cpu"))
    assert values.tolist() == pytest.approx([0.9, 0.0, 0.0])
    assert missing == 1


def test_complete_rollouts_count_nothing_missing():
    results = [_settled({OBJECTIVE_COMPONENT: 1.0}), _settled({OBJECTIVE_COMPONENT: 0.0})]
    values, missing = rollout_objectives(results, torch.device("cpu"))
    assert values.tolist() == pytest.approx([1.0, 0.0])
    assert missing == 0
