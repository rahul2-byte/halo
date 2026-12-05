"""The frozen-set guard of build_sft_mix: SensorBench rows must be frozen SFT items with the frozen prompt.

Refused: a frozen-RL id, an id outside the frozen SFT pool, a prompt whose hash differs from the frozen wording,
and a non-replay row with no template. Only general-skills replay rows may lack a template. The guard is on by
default when the frozen set exists, and --no-frozen turns it off.
"""

import hashlib
import json

import pytest

from sensorbench.scripts import build_sft_mix as b

FROZEN_PROMPT = "You are given `readings.csv`. Return the asset ids with at least 3 outliers."
STALE_PROMPT = "You are given `readings.csv`. Return the asset ids with at least 2 outliers."


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def frozen(tmp_path):
    man = {"sft_ids": ["an-hard-010198"], "rl_ids": ["rs-easy-000007"],
           "prompt_sha": {"an-hard-010198": _sha(FROZEN_PROMPT)}}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    return tmp_path


def _row(item_id, prompt=FROZEN_PROMPT, template="anomaly.robust_z_assets", family="anomaly", **extra):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": prompt},
            {"role": "assistant", "content": "ok"}]
    return {"id": item_id, "template": template, "family": family, "prompt": msgs, **extra}


def test_frozen_item_with_frozen_prompt_passes(frozen):
    b.guard_frozen([_row("an-hard-010198")], "teacher", frozen)


def test_stale_wording_row_is_refused(frozen):
    with pytest.raises(SystemExit, match="stale trace"):
        b.guard_frozen([_row("an-hard-010198", prompt=STALE_PROMPT)], "teacher", frozen)


def test_template_less_non_replay_row_is_refused(frozen):
    row = {"id": "an-hard-010198", "family": "anomaly", "prompt": _row("x")["prompt"]}
    with pytest.raises(SystemExit, match="no template"):
        b.guard_frozen([row], "teacher", frozen)


def test_general_skill_rows_without_template_pass(frozen):
    replay = {"id": "replay-chat-1", "family": "replay", "generated_with": "x", "prompt": "hi"}
    gsm = {"id": "gsm-1", "generated_with": "openai/gsm8k", "prompt": "2+2?"}
    smol = {"id": "smol-1", "generated_with": "smoltalk/smol-magpie-ultra", "prompt": "hi"}
    b.guard_frozen([replay, gsm, smol], "replay", frozen)


def test_rl_pool_item_is_refused(frozen):
    with pytest.raises(SystemExit, match="frozen RL-pool"):
        b.guard_frozen([_row("rs-easy-000007", template="resample.bucket_mean", family="resample")],
                       "teacher", frozen)


def test_item_outside_frozen_pool_is_refused(frozen):
    with pytest.raises(SystemExit, match="not in the frozen SFT pool"):
        b.guard_frozen([_row("an-hard-999999")], "teacher", frozen)


def test_guard_is_on_by_default_when_frozen_set_exists(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    assert b.frozen_guard_dir(None, False, default=tmp_path) == tmp_path


def test_guard_is_off_without_frozen_set_or_with_no_frozen(tmp_path):
    assert b.frozen_guard_dir(None, False, default=tmp_path / "missing") is None
    (tmp_path / "manifest.json").write_text("{}")
    assert b.frozen_guard_dir(None, True, default=tmp_path) is None


def test_explicit_frozen_dir_wins_over_default(tmp_path):
    other = tmp_path / "other"
    assert b.frozen_guard_dir(other, False, default=tmp_path) == other
