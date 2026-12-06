"""images.py / images.lock: every HF Jobs image is a digest-pinned ref from the lock, and the digests match the saved manifests."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # halo-private
HF_JOBS = ROOT / "sensorbench/scripts/hf_jobs"
MANIFESTS = ROOT / "docker/sb-images/manifests"
sys.path.insert(0, str(HF_JOBS))
import images  # noqa: E402

BLACKWELL = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
HOPPER = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VLLM = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_resolve_returns_the_locked_digest_ref():
    assert images.resolve("trainer", "rtx-pro-6000") == BLACKWELL
    assert images.resolve("trainer", "h200") == HOPPER
    assert images.resolve("vllm", "rtx-pro-6000") == VLLM


def test_locked_digests_match_the_saved_manifests():
    # The digest is the sha256 of the manifest bytes; a wrong copy-paste in the lock fails here.
    for name, ref in (("blackwell-1.3.0", BLACKWELL), ("hopper-1.3.0", HOPPER), ("vllm-0.32.0-1.3.0", VLLM)):
        assert ref.split("@sha256:")[1] == _sha256(MANIFESTS / f"{name}.manifest.json"), name


def test_unknown_flavor_is_refused():
    with pytest.raises(images.ImageRefused, match="unknown flavor"):
        images.resolve("trainer", "a100-large")


def test_unknown_role_is_refused():
    with pytest.raises(images.ImageRefused, match="unknown role"):
        images.resolve("mistral", "h200")


def test_tag_only_ref_is_refused(tmp_path):
    with pytest.raises(images.ImageRefused, match="digest-pinned"):
        images.check_digest_ref("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    lock = tmp_path / "images.lock"
    lock.write_text("trainer h200 public.ecr.aws/whitecircle/halo:hopper-1.3.0\n")
    with pytest.raises(images.ImageRefused, match="digest-pinned"):
        images.resolve("trainer", "h200", lock_path=lock)


def test_ref_missing_from_the_lock_is_refused():
    unlisted = "public.ecr.aws/whitecircle/halo@sha256:" + "0" * 64
    with pytest.raises(images.ImageRefused, match="not in images.lock"):
        images.assert_locked(unlisted)
    assert images.assert_locked(HOPPER) == HOPPER


def test_flavor_without_a_lock_line_is_refused(tmp_path):
    lock = tmp_path / "images.lock"
    lock.write_text(f"trainer rtx-pro-6000 {BLACKWELL}\n")
    with pytest.raises(images.ImageRefused, match="no image for trainer/h200"):
        images.resolve("trainer", "h200", lock_path=lock)


def test_duplicate_lock_line_is_refused(tmp_path):
    lock = tmp_path / "images.lock"
    lock.write_text(f"trainer h200 {HOPPER}\ntrainer h200 {HOPPER}\n")
    with pytest.raises(images.ImageRefused, match="duplicate"):
        images.load_lock(lock)


def test_every_lock_line_uses_a_known_role_and_flavor():
    entries = images.load_lock()
    assert entries, "lock is empty"
    for role, flavor in entries:
        assert role in images.ROLES and flavor in images.FLAVORS, (role, flavor)


def test_cli_refuses_with_exit_1():
    script = str(HF_JOBS / "images.py")
    ok = subprocess.run([sys.executable, script, "resolve", "trainer", "h200"], capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == HOPPER
    bad = subprocess.run([sys.executable, script, "resolve", "trainer", "a100-large"], capture_output=True, text=True)
    assert bad.returncode == 1 and "refused" in bad.stderr


def _code_lines(path):
    return [line for line in path.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]


def test_every_script_that_runs_a_job_gets_its_image_from_the_lock():
    # A launcher either checks the image it passes (check_image) or takes it from images.py through flavor_image.
    offenders = []
    for path in sorted(HF_JOBS.glob("*.sh")):
        body = "\n".join(_code_lines(path))
        if "hf jobs run" in body and not any(k in body for k in ("check_image", "flavor_image", "images.py")):
            offenders.append(path.name)
    assert not offenders, f"these run HF jobs without the image lock: {offenders}"


def test_no_tag_only_image_ref_in_any_launch_script():
    import re
    tag = re.compile(r"public\.ecr\.aws/whitecircle/halo:[^\s\"']+")
    hits = []
    for path in sorted(HF_JOBS.glob("*.sh")):
        for line in _code_lines(path):
            if tag.search(line) and "images.lock" not in line:
                hits.append(f"{path.name}: {line.strip()[:120]}")
    assert not hits, "tag-only image refs (use images.py resolve or check_image):\n" + "\n".join(hits)
