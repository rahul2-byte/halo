"""The --frozen guard of build_sft_mix.final: SensorBench rows must be in the frozen SFT pool, never in the RL pool."""

import json

import pytest

from sensorbench.scripts import build_sft_mix as b


@pytest.fixture
def frozen(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"sft_ids": ["an-hard-010198"], "rl_ids": ["rs-easy-000007"]}))
    return tmp_path


def _row(item_id, template="anomaly.robust_z_assets", family="anomaly"):
    return {"id": item_id, "template": template, "family": family}


def test_frozen_sft_item_passes(frozen):
    b.guard_frozen([_row("an-hard-010198")], "teacher", frozen)


def test_replay_rows_are_not_checked(frozen):
    b.guard_frozen([{"id": "replay-chat-1", "template": None, "family": "replay"}], "replay", frozen)


def test_item_outside_frozen_pool_is_refused(frozen):
    with pytest.raises(SystemExit, match="not in the frozen SFT pool"):
        b.guard_frozen([_row("an-hard-999999")], "teacher", frozen)


def test_rl_pool_item_is_refused(frozen):
    with pytest.raises(SystemExit, match="frozen RL-pool"):
        b.guard_frozen([_row("rs-easy-000007", template="resample.bucket_mean", family="resample")], "teacher", frozen)
