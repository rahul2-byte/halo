"""snapshot_hash.py: the hash covers the /jobs files the job mounts, the mount list matches what the job scripts reference,
and the job's --expect check refuses any mismatch. Also: pre_gpu.sh checks the hash before anything else runs."""

import pathlib
import re
import subprocess
import sys

import pytest

HF_JOBS = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "hf_jobs"
sys.path.insert(0, str(HF_JOBS))
import snapshot_hash as snap  # noqa: E402

JOB_SCRIPTS = ["env_grpo_ng.sh", "env_grpo_ng_trainer.sh", "pre_gpu.sh", "preflight_cpu.sh", "preflight_cpu_inner.sh",
               "job_bootstrap.sh", "vllm_serve_job.sh", "compile_cache.sh"]


def _tree(root: pathlib.Path) -> pathlib.Path:
    (root / "sensorbench").mkdir(parents=True)
    (root / "sensorbench" / "a.py").write_text("print(1)\n")
    (root / "README.md").write_text("top-level readme, ignored\n")
    return root


def _jobs(root: pathlib.Path) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in snap.JOB_MOUNT_FILES:
        (root / name).write_text(f"# {name}\n")
    (root / "launcher_only.sh").write_text("not mounted by the job\n")
    return root


def test_jobs_files_change_the_hash(tmp_path):
    code, jobs = _tree(tmp_path / "sb"), _jobs(tmp_path / "jobs")
    with_jobs = snap.snapshot_sha(code, jobs)
    assert with_jobs != snap.snapshot_sha(code)           # the mounted files are part of the hash
    (jobs / "halo_guard_tests.txt").write_text("tests/cpu/other.py\n")
    assert snap.snapshot_sha(code, jobs) != with_jobs     # an edited mounted file changes it


def test_a_file_the_job_does_not_mount_does_not_change_the_hash(tmp_path):
    code, jobs = _tree(tmp_path / "sb"), _jobs(tmp_path / "jobs")
    before = snap.snapshot_sha(code, jobs)
    (jobs / "launcher_only.sh").write_text("edited, not mounted\n")
    assert snap.snapshot_sha(code, jobs) == before


def test_a_missing_mounted_file_is_an_error_not_a_silent_pass(tmp_path):
    code, jobs = _tree(tmp_path / "sb"), _jobs(tmp_path / "jobs")
    (jobs / "pre_gpu.sh").unlink()
    with pytest.raises(FileNotFoundError, match="pre_gpu.sh"):
        snap.snapshot_sha(code, jobs)


def test_mount_list_covers_every_jobs_file_the_job_scripts_reference():
    referenced = set()
    for name in JOB_SCRIPTS:
        text = (HF_JOBS / name).read_text()
        referenced |= {m.split("/")[-1] for m in re.findall(r"/jobs/[A-Za-z0-9_.-]+\.(?:py|sh|txt)", text)}
    missing = referenced - set(snap.JOB_MOUNT_FILES)
    assert not missing, f"the job reads these /jobs files but the hash does not cover them: {sorted(missing)}"


def test_expect_passes_on_match_and_refuses_on_mismatch(tmp_path):
    code, jobs = _tree(tmp_path / "sb"), _jobs(tmp_path / "jobs")
    sha = snap.snapshot_sha(code, jobs)
    script = str(HF_JOBS / "snapshot_hash.py")
    ok = subprocess.run([sys.executable, script, str(code), "--jobs", str(jobs), "--expect", sha],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run([sys.executable, script, str(code), "--jobs", str(jobs), "--expect", "0" * 64],
                         capture_output=True, text=True)
    assert bad.returncode == 1
    assert "SNAPSHOT MISMATCH" in bad.stderr and "Refusing before any GPU work" in bad.stderr


def test_pre_gpu_checks_the_hash_before_any_download_or_gpu_work():
    text = (HF_JOBS / "pre_gpu.sh").read_text()
    check = text.index("snapshot_hash.py /workspace/sb --jobs /jobs --expect")
    assert check < text.index("hf download"), "the hash check must come before the data download"
    assert check < text.index("install_sci_libs.sh"), "the hash check must come before the sci-lib install"
    assert "EXPECT_SNAPSHOT_SHA:?" in text, "a missing expected hash must stop the job, not skip the check"


def test_trainer_command_carries_the_expected_hash(tmp_path):
    text = (HF_JOBS / "env_grpo_ng.sh").read_text()
    assert '-e EXPECT_SNAPSHOT_SHA="$SNAP_SHA"' in text
    assert "--jobs-only" in text and '"$JOBS_SHA"' in text  # the laptop's /jobs files are checked at launch too
