"""The in-image guard: it runs after the overlay and before the config check and any GPU work, lists only test files
that exist, and ships with the code (push_code.sh). Checked on the scripts' text, so no image or GPU is needed."""

import importlib.util
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
HF_JOBS = ROOT / "sensorbench" / "scripts" / "hf_jobs"
_spec = importlib.util.spec_from_file_location("guard_closure", HF_JOBS / "guard_closure.py")
guard_closure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard_closure)


def _line_of(text: str, needle: str) -> int:
    hits = [i for i, line in enumerate(text.splitlines()) if needle in line and not line.lstrip().startswith("#")]
    assert len(hits) == 1, f"want exactly one live line with {needle!r}, found {len(hits)}"
    return hits[0]


def _guard_list() -> list[str]:
    return [
        line.strip()
        for line in (HF_JOBS / "halo_guard_tests.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_the_guard_runs_after_the_overlay_and_before_the_config_check_and_training():
    pre = (HF_JOBS / "pre_gpu.sh").read_text()
    overlay = _line_of(pre, "halo_overlay.py --manifest")
    guard = _line_of(pre, "python3 -m pytest")
    config_check = _line_of(pre, "config_check.py")
    assert overlay < guard < config_check
    trainer = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    sourced = _line_of(trainer, "pre_gpu.sh")
    train = _line_of(trainer, "train_env_grpo.py")
    assert sourced < train, "the trainer must run the pre-GPU path before training"


def test_the_trainer_and_the_cpu_preflight_share_one_pre_gpu_path():
    trainer = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    preflight = (HF_JOBS / "preflight_cpu_inner.sh").read_text()
    assert ". /workspace/sensorbench/scripts/hf_jobs/pre_gpu.sh" in trainer
    assert ". /jobs/pre_gpu.sh" in preflight


def test_the_guard_is_bounded_and_aborts_on_failure():
    text = (HF_JOBS / "pre_gpu.sh").read_text()
    assert re.search(r"^timeout \d+ python3 -m pytest", text, re.MULTILINE)
    assert "set -euo pipefail" in (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()


def test_every_listed_guard_file_exists_in_the_repo():
    listed = _guard_list()
    assert listed, "the guard list is empty"
    missing = [rel for rel in listed if not (ROOT / rel).is_file()]
    assert not missing, f"guard lists files that do not exist: {missing}"


def test_the_overlay_carries_the_micro_batch_helper_and_the_tests_ship():
    push = (HF_JOBS / "push_code.sh").read_text()
    assert "halo/diagnostics/micro_batch_shape.py" in push
    assert "halo/diagnostics/diagnostic_guard.py" in push
    assert 'git archive "$COMMIT" -- "${PATHS[@]}"' in push  # the snapshot is a commit's tree, not the working tree
    assert re.search(r"^\s+tests docker/vllm ", push, re.M), "tests/ must be in the snapshot's SHIP list"


def test_no_guard_file_imports_a_tree_the_snapshot_does_not_ship():
    """push_code.sh ships sensorbench/, examples/, docker/ and tests/ only: a guard file importing scripts/ fails collection in the job."""
    unshipped = re.compile(r"^\s*(from|import) (scripts|docker|examples|skills)\b", re.MULTILINE)
    offenders = [rel for rel in _guard_list() if unshipped.search((ROOT / rel).read_text())]
    assert not offenders, f"guard files import a tree the snapshot does not ship: {offenders}"


def test_every_guard_file_runs_only_code_the_image_has():
    """guard_closure: each guard file's halo imports (transitively) hold no file this repo changed from v1.3.0 without
    overlaying it. Skipped where the v1.3.0 tag is not in this clone."""
    tag = subprocess.run(["git", "rev-parse", "-q", "--verify", "v1.3.0"], cwd=ROOT, capture_output=True)
    if shutil.which("git") is None or tag.returncode != 0:
        pytest.skip("the v1.3.0 tag is not in this clone")
    found = guard_closure.offenders(ROOT)
    assert not found, f"guard files reach changed Halo code the image does not have: {found}"
