"""HALO_OVERLAY completeness: every halo/ file our branch changed must ship through the overlay.

"Ours" means changed since the fork point with the `halo/competition` branch. Upstream maintainers' halo/ commits merged
into that branch ship in the image's own Halo and are not compared. A changed halo/ file missing from HALO_OVERLAY is not
shipped, so the job runs the image's v1.3.0 copy against our changed code (the f49bb7ed bug). push_code.sh refuses such a
commit; these tests catch it before a launch.
"""

import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PUSH = ROOT / "sensorbench" / "scripts" / "hf_jobs" / "push_code.sh"
COMP_REF = "halo/competition"


def _array(name):
    m = re.search(rf"^{name}=\(\n(.*?)^\)", PUSH.read_text(), re.S | re.M)
    assert m, f"{name}=( ... ) not found in push_code.sh"
    return [tok for tok in m.group(1).split() if not tok.startswith("#")]


def _git_lines(*args):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def _fork_point():
    ref = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", f"{COMP_REF}^{{commit}}"], cwd=ROOT, capture_output=True, text=True
    )
    if ref.returncode != 0:
        pytest.fail(
            f"branch ref {COMP_REF} is missing; cannot find our fork point to check the Halo overlay. "
            "Create or fetch it; the check is not skipped."
        )
    return _git_lines("merge-base", "HEAD", COMP_REF)[0]


def _changed_halo_files():
    base = _fork_point()
    committed = _git_lines("diff", "--name-only", f"{base}..HEAD", "--", "halo/")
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
        f"{len(missing)} halo/ file(s) changed since our fork point on {COMP_REF} but are not in HALO_OVERLAY "
        "(the job would run the image's v1.3.0 copy):\n  " + "\n  ".join(missing)
    )


def test_every_overlay_file_exists():
    for p in _array("HALO_OVERLAY"):
        assert (ROOT / p).is_file(), f"HALO_OVERLAY entry missing from the working tree: {p}"
        assert subprocess.run(["git", "cat-file", "-e", f"HEAD:{p}"], cwd=ROOT).returncode == 0, (
            f"HALO_OVERLAY entry not in HEAD: {p}"
        )
