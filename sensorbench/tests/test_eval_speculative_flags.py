"""vllm_speculative_flags in eval.sh (sourced in bash, no GPU/network): the speculative-decoding serve flag is opt-in."""
import subprocess
import sys
from pathlib import Path

EVAL_SH = Path(__file__).resolve().parents[1] / "scripts" / "eval.sh"


def _bash(script: str, **env):
    return subprocess.run(["bash", "-c", f'. "{EVAL_SH}"\n{script}'], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PY": sys.executable, **env})


def test_speculative_flags_unset_is_empty():
    r = _bash("vllm_speculative_flags")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""


def test_speculative_flags_pass_json_as_one_argument():
    cfg = '{"method":"mtp","num_speculative_tokens":2}'
    r = _bash("mapfile -t F < <(vllm_speculative_flags); printf '[%s]\\n' \"${F[@]}\"",
              VLLM_SPECULATIVE_CONFIG=cfg)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["[--speculative-config]", f"[{cfg}]"]
