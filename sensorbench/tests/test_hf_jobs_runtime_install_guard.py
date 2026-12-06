"""No HF Jobs script installs packages or builds vLLM at job runtime.

Runtime installs are the cold-start cost the pinned images remove. The scan covers every script under
sensorbench/scripts/hf_jobs/ (full-line and trailing comments ignored). The LEGACY table lists each existing
(file, category) pair with its reason; a new hit fails the test, and an entry whose hit is gone fails too, so the
table shrinks to empty as the integration patch lands.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private
HF_JOBS = ROOT / "sensorbench/scripts/hf_jobs"
REFUSED = {"env_grpo_inner.sh"}  # exits 1 at its top; the rest of the file is dead history

CATEGORIES = {
    "install": re.compile(r"\b(?:uv\s+pip|pip3?|python\S*\s+-m\s+pip)\s+install\b"),
    "vllm_env": re.compile(r"\bvllm_env\.sh\b"),
    "sci_libs": re.compile(r"\binstall_sci_libs\.sh\b"),
}

LEGACY = {
    ("eval_job.sh", "install"): "eval venv installed at runtime; moves to a pinned eval image",
    ("install_sci_libs.sh", "install"): "the installer itself; retired once every trainer image carries the pins",
    ("job_bootstrap.sh", "install"): "EXTRA_PIP leaf installs for sft_job.sh callers; drop once their images bake them",
    ("pre_gpu.sh", "sci_libs"): "sci libs installed per run until the trainer image carries them",
    ("vllm_env.sh", "install"): "builds vLLM in the job; the vLLM image is pinned in images.lock",
    ("vllm_env_check.sh", "vllm_env"): "check harness for vllm_env.sh; retired with it",
}


def _code(line):
    """The line without a full-line or trailing comment."""
    stripped = line.strip()
    if stripped.startswith("#"):
        return ""
    return re.sub(r"\s#.*$", "", line)


def _hits():
    found = set()
    for path in sorted([*HF_JOBS.glob("*.sh"), *HF_JOBS.glob("*.py")]):
        for number, raw in enumerate(path.read_text().splitlines(), 1):
            code = _code(raw)
            for category, pattern in CATEGORIES.items():
                if pattern.search(code):
                    found.add((path.name, category, number, code.strip()))
    return found


def test_no_runtime_install_or_vllm_build_in_hf_jobs_scripts():
    unexpected, matched_legacy = [], set()
    for name, category, number, text in sorted(_hits()):
        if (name, category) in LEGACY:
            matched_legacy.add((name, category))
        elif name not in REFUSED:
            unexpected.append(f"{name}:{number}: {category}: {text}")
    assert not unexpected, "runtime install or vLLM build in an HF Jobs script:\n" + "\n".join(unexpected)
    stale = sorted(set(LEGACY) - matched_legacy)
    assert not stale, f"LEGACY entries with no remaining hit (remove them): {stale}"


def test_legacy_vllm_path_refuses_at_its_top():
    lines = [line.strip() for line in (HF_JOBS / "env_grpo_inner.sh").read_text().splitlines()]
    code = [line for line in lines if line and not line.startswith("#")]
    assert code[0].startswith("echo") and "refused" in code[0], code[0]
    assert code[1] == "exit 1", code[1]
