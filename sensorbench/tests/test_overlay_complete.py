"""HALO_OVERLAY completeness: every halo/ file that differs from v1.3.0 must ship through the overlay.

A changed halo/ file that is missing from HALO_OVERLAY is not shipped, so the job runs the image's v1.3.0 copy against
our changed code (the f49bb7ed bug). push_code.sh refuses such a commit; these tests catch it before a launch.
"""

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
PUSH = ROOT / "sensorbench" / "scripts" / "hf_jobs" / "push_code.sh"
BASE = "v1.3.0"


def _array(name):
    m = re.search(rf"^{name}=\(\n(.*?)^\)", PUSH.read_text(), re.S | re.M)
    assert m, f"{name}=( ... ) not found in push_code.sh"
    return [tok for tok in m.group(1).split() if not tok.startswith("#")]


def _git_lines(*args):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def _changed_halo_files():
    committed = _git_lines("diff", "--name-only", f"{BASE}..HEAD", "--", "halo/")
    uncommitted = _git_lines("diff", "--name-only", "HEAD", "--", "halo/")
    untracked = _git_lines("ls-files", "--others", "--exclude-standard", "--", "halo/")
    return sorted(set(committed) | set(uncommitted) | set(untracked))


def test_overlay_list_parses():
    overlay = _array("HALO_OVERLAY")
    assert len(overlay) >= 14, overlay
    assert "halo/trainers/grpo/online.py" in overlay
    assert "halo/trainers/grpo/environmental/async_rollouts.py" in overlay


def test_every_changed_halo_file_is_in_overlay():
    overlay = set(_array("HALO_OVERLAY"))
    # The one halo/ entry SHIP carries outside the overlay ships on its own, so it is not a gap.
    shipped_extra = {tok for tok in _array("SHIP") if tok.startswith("halo/")} - overlay
    missing = [p for p in _changed_halo_files() if p not in overlay and p not in shipped_extra]
    assert not missing, (
        f"{len(missing)} halo/ file(s) differ from {BASE} but are not in HALO_OVERLAY "
        "(the job would run the image's v1.3.0 copy):\n  " + "\n  ".join(missing)
    )


def test_every_overlay_file_exists():
    for p in _array("HALO_OVERLAY"):
        assert (ROOT / p).is_file(), f"HALO_OVERLAY entry missing from the working tree: {p}"
        assert subprocess.run(["git", "cat-file", "-e", f"HEAD:{p}"], cwd=ROOT).returncode == 0, (
            f"HALO_OVERLAY entry not in HEAD: {p}"
        )
