"""The in-image guard: it runs after the overlay and before the config check and any GPU work, lists only test files
that exist, and ships with the code (push_code.sh). Checked on the scripts' text, so no image or GPU is needed."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
HF_JOBS = ROOT / "sensorbench" / "scripts" / "hf_jobs"


def _line_of(text: str, needle: str) -> int:
    hits = [i for i, line in enumerate(text.splitlines()) if needle in line and not line.lstrip().startswith("#")]
    assert len(hits) == 1, f"want exactly one live line with {needle!r}, found {len(hits)}"
    return hits[0]


def test_the_guard_runs_after_the_overlay_and_before_the_config_check_and_training():
    text = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    overlay = _line_of(text, "halo_overlay.py --manifest")
    guard = _line_of(text, "python3 -m pytest")
    config_check = _line_of(text, "config_check.py")
    train = _line_of(text, "train_env_grpo.py")
    assert overlay < guard < config_check < train


def test_the_guard_is_bounded_and_aborts_on_failure():
    text = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    assert re.search(r"^timeout \d+ python3 -m pytest", text, re.MULTILINE)
    assert "set -euo pipefail" in text


def test_every_listed_guard_file_exists_in_the_repo():
    listed = [
        line.strip()
        for line in (HF_JOBS / "halo_guard_tests.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert listed, "the guard list is empty"
    missing = [rel for rel in listed if not (ROOT / rel).is_file()]
    assert not missing, f"guard lists files that do not exist: {missing}"


def test_the_overlay_carries_the_micro_batch_helper_and_the_tests_ship():
    push = (HF_JOBS / "push_code.sh").read_text()
    assert "halo/diagnostics/micro_batch_shape.py" in push
    assert 'cp -r tests/. "$STAGE/tests/"' in push


def test_no_guard_file_imports_a_tree_the_snapshot_does_not_ship():
    """push_code.sh ships sensorbench/, examples/, docker/ and tests/ only: a guard file importing scripts/ fails collection in the job."""
    listed = [
        line.strip()
        for line in (HF_JOBS / "halo_guard_tests.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    unshipped = re.compile(r"^\s*(from|import) (scripts|docker|examples|skills)\b", re.MULTILINE)
    offenders = [rel for rel in listed if unshipped.search((ROOT / rel).read_text())]
    assert not offenders, f"guard files import a tree the snapshot does not ship: {offenders}"
