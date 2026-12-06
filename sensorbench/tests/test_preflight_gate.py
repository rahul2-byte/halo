"""The CPU preflight gate (preflight_gate.py) and the snapshot hash (snapshot_hash.py): a GPU launch needs a pass for the
snapshot now on CODE_REPO and for its config. Stdlib only, no HF or job."""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

HF_JOBS = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "hf_jobs"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HF_JOBS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = _load("preflight_gate")
snap = _load("snapshot_hash")
SHA = "a" * 64
CFG = "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml"


COMMIT = "b" * 40


def _record(path, **over):
    rec = {"passed": True, "snapshot_sha": SHA, "commit": COMMIT, "config": CFG}
    rec.update(over)
    path.write_text(json.dumps(rec))
    return path


def test_refused_without_a_pass_record(tmp_path):
    assert "no preflight record" in gate.refusal(tmp_path / "missing.json", SHA, CFG)


def test_refused_when_the_record_is_not_json(tmp_path):
    p = tmp_path / "p.json"
    p.write_text("{not json")
    assert "unreadable" in gate.refusal(p, SHA, CFG)


def test_refused_when_the_last_preflight_failed(tmp_path):
    assert "did not pass" in gate.refusal(_record(tmp_path / "p.json", passed=False), SHA, CFG)


def test_accepted_with_a_matching_snapshot_and_config(tmp_path):
    assert gate.refusal(_record(tmp_path / "p.json"), SHA, CFG) is None


def test_refused_with_a_stale_snapshot_hash(tmp_path):
    reason = gate.refusal(_record(tmp_path / "p.json", snapshot_sha="b" * 64), SHA, CFG)
    assert reason is not None and "stale" in reason


def test_refused_for_another_config(tmp_path):
    assert "config" in gate.refusal(_record(tmp_path / "p.json", config="x.yaml"), SHA, CFG)


def test_refused_when_the_current_hash_is_not_a_sha(tmp_path):
    assert "could not be read" in gate.refusal(_record(tmp_path / "p.json"), "", CFG)


def test_cli_exit_codes(tmp_path):
    p = _record(tmp_path / "p.json")
    ok = subprocess.run([sys.executable, str(HF_JOBS / "preflight_gate.py"), str(p), SHA, CFG], capture_output=True)
    bad = subprocess.run([sys.executable, str(HF_JOBS / "preflight_gate.py"), str(p), "c" * 64, CFG], capture_output=True)
    assert ok.returncode == 0 and bad.returncode == 1 and b"stale" in bad.stderr


def test_the_hash_is_stable_and_changes_with_the_code(tmp_path):
    (tmp_path / "sensorbench").mkdir()
    (tmp_path / "sensorbench" / "a.py").write_text("x = 1\\n")
    first = snap.snapshot_sha(tmp_path)
    assert snap.snapshot_sha(tmp_path) == first
    (tmp_path / "sensorbench" / "a.py").write_text("x = 2\\n")
    assert snap.snapshot_sha(tmp_path) != first


def test_hub_and_download_files_do_not_change_the_hash(tmp_path):
    (tmp_path / "halo").mkdir()
    (tmp_path / "halo" / "m.py").write_text("y = 1\\n")
    first = snap.snapshot_sha(tmp_path)
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / "x").write_text("c")
    (tmp_path / "README.md").write_text("hub readme")
    (tmp_path / ".gitattributes").write_text("* filter=lfs")
    (tmp_path / "snapshot.sha256").write_text(first)
    assert snap.snapshot_sha(tmp_path) == first


def test_a_nested_readme_is_code_and_counts(tmp_path):
    (tmp_path / "sensorbench").mkdir()
    (tmp_path / "sensorbench" / "README.md").write_text("one")
    first = snap.snapshot_sha(tmp_path)
    (tmp_path / "sensorbench" / "README.md").write_text("two")
    assert snap.snapshot_sha(tmp_path) != first


@pytest.mark.parametrize("name", ["preflight_cpu.sh", "preflight_cpu_inner.sh", "pre_gpu.sh", "snapshot_hash.py"])
def test_the_preflight_files_exist(name):
    assert (HF_JOBS / name).is_file()


JOBS = "c" * 64


def test_refused_when_the_jobs_files_changed_since_the_preflight(tmp_path):
    p = _record(tmp_path / "p.json", jobs_sha=JOBS)
    reason = gate.refusal(p, SHA, CFG, "d" * 64)
    assert reason is not None and "/jobs files changed" in reason and "re-run preflight_cpu.sh" in reason


def test_accepted_when_the_jobs_files_match_the_pass(tmp_path):
    assert gate.refusal(_record(tmp_path / "p.json", jobs_sha=JOBS), SHA, CFG, JOBS) is None


def test_a_pass_without_a_jobs_sha_is_refused_when_the_jobs_are_checked(tmp_path):
    # Records written before the /jobs hash existed carry no jobs_sha: they cannot prove the mounted files.
    assert gate.refusal(_record(tmp_path / "p.json"), SHA, CFG, JOBS) is not None


def test_the_cli_takes_the_jobs_sha_as_an_optional_fourth_argument(tmp_path):
    p = _record(tmp_path / "p.json", jobs_sha=JOBS)
    script = str(HF_JOBS / "preflight_gate.py")
    ok = subprocess.run([sys.executable, script, str(p), SHA, CFG, JOBS], capture_output=True, text=True)
    bad = subprocess.run([sys.executable, script, str(p), SHA, CFG, "d" * 64], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert bad.returncode == 1 and "/jobs files changed" in bad.stderr


def test_refused_when_the_pass_was_built_from_another_commit(tmp_path):
    rec = _record(tmp_path / "p.json", commit="c" * 40)
    reason = gate.refusal(rec, SHA, CFG, None, COMMIT)
    assert reason and "commit" in reason


def test_refused_when_the_record_has_no_commit(tmp_path):
    rec = _record(tmp_path / "p.json", commit=None)
    assert gate.refusal(rec, SHA, CFG, None, COMMIT) is not None


def test_refused_when_the_code_repo_commit_cannot_be_read(tmp_path):
    rec = _record(tmp_path / "p.json")
    reason = gate.refusal(rec, SHA, CFG, None, "")
    assert reason and "could not be read" in reason


def test_accepted_with_a_matching_commit(tmp_path):
    rec = _record(tmp_path / "p.json")
    assert gate.refusal(rec, SHA, CFG, None, COMMIT) is None


def test_cli_takes_the_commit_as_a_fifth_argument(tmp_path):
    jobs = snap.jobs_sha(HF_JOBS)
    rec = _record(tmp_path / "p.json", jobs_sha=jobs)
    script = str(HF_JOBS / "preflight_gate.py")
    ok = subprocess.run([sys.executable, script, str(rec), SHA, CFG, jobs, COMMIT], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run([sys.executable, script, str(rec), SHA, CFG, jobs, "c" * 40], capture_output=True, text=True)
    assert bad.returncode == 1 and "commit" in bad.stderr
