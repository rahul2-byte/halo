"""LoRA-sweep helpers in eval.sh (sourced in bash, no GPU/network): LORA_ADAPTERS parsing and the sweep summary."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_SH = Path(__file__).resolve().parents[1] / "scripts" / "eval.sh"


def _bash(script: str, **env):
    return subprocess.run(["bash", "-c", f'. "{EVAL_SH}"\n{script}'], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PY": sys.executable, **env})


def test_parse_lora_adapters():
    r = _bash('parse_lora_adapters " a=org/repoA, b-2=org/sensorbench-sft-B-lr1e-4-ep1 ,"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["a org/repoA", "b-2 org/sensorbench-sft-B-lr1e-4-ep1"]


@pytest.mark.parametrize("spec", ["noequals", "=org/x", "a=", "base=org/x", "a=org/x,a=org/y", "a b=org/x"])
def test_parse_lora_adapters_rejects(spec):
    r = _bash(f'parse_lora_adapters "{spec}"')
    assert r.returncode != 0 and "LORA_ADAPTERS" in r.stderr


def _result(out: Path, name: str, acc: float, ok: bool = True):
    (out / name).mkdir(parents=True)
    (out / name / "result.json").write_text(json.dumps({
        "summary": {"accuracy_mean": acc, "accuracy_std": 0.0, "accuracy_excl_failures": acc, "n_episodes": 10},
        "status": {"ok": ok, "partial": False}}))


def test_write_sweep_summary(tmp_path):
    _result(tmp_path, "base", 0.4)
    _result(tmp_path, "sft", 0.55)
    _result(tmp_path, "bad", 0.1, ok=False)  # run_eval exited 2 with a partial result
    r = _bash(f'write_sweep_summary "{tmp_path}" base:0 sft:0 bad:2 crashed:1 late:skip')
    assert r.returncode == 0, r.stderr
    line = next(l for l in r.stdout.splitlines() if l.startswith("SWEEP_RESULT_JSON: "))
    printed = json.loads(line.split(": ", 1)[1])
    saved = json.loads((tmp_path / "sweep_summary.json").read_text())
    assert printed == saved
    assert saved["base"]["status"] == "ok" and saved["base"]["accuracy"] == 0.4
    assert saved["sft"]["accuracy"] == 0.55
    assert saved["bad"]["status"] == "failed" and saved["bad"]["accuracy"] == 0.1
    assert saved["crashed"] == {"rc": 1, "status": "failed", "accuracy": None}
    assert saved["late"]["status"] == "skipped" and saved["late"]["rc"] is None
