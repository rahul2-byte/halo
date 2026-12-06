"""Last healthy checkpoint from Hub commit titles (sensorbench/scripts/restart_point.py). Pure functions, no network."""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import restart_point as rp  # noqa: E402

REPO = "rahulsingh22/sensorbench-q35-rl-c2"
C2 = [
    ("a62f4ee71a440b84005d17697302f74bb746f865", "Training in progress, step 20"),
    ("2624fe171e540a7d9e16efd55ae59fcdc6ac4a65", "Training in progress, step 10"),
    ("ac2745691967" + "0" * 28, "initial commit"),
]


def test_checkpoints_are_read_from_commit_titles_newest_first():
    assert rp.checkpoints_from_commits(C2) == [(20, C2[0][0]), (10, C2[1][0])]


def test_c2_has_no_healthy_checkpoint_when_the_watch_stopped_at_step_9():
    rec = rp.restart_record(REPO, "rl_c2", rp.checkpoints_from_commits(C2), violation_step=9)
    assert rec["restart_from"] is None and rec["restart_step"] is None


def test_newest_checkpoint_before_the_violation_is_the_restart_point():
    cks = rp.checkpoints_from_commits(C2)
    assert rp.last_healthy(cks, 15) == (10, C2[1][0])
    assert rp.last_healthy(cks, 25) == (20, C2[0][0])
    assert rp.last_healthy(cks, None) == (20, C2[0][0])
    assert rp.last_healthy(cks, 10) is None, "a violation at the checkpoint's own step is not healthy"


def test_restart_from_is_repo_at_full_commit():
    rec = rp.restart_record(REPO, "rl_c2", rp.checkpoints_from_commits(C2), violation_step=15)
    assert rec["restart_from"] == f"{REPO}@2624fe171e540a7d9e16efd55ae59fcdc6ac4a65"
    assert rec["restart_step"] == 10
