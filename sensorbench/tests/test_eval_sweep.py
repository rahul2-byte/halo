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


def test_parse_eval_variants():
    r = _bash('parse_eval_variants "t8=; t16=--max_turns 16 ;t16e=--max_turns 16 --prompt_variant efficient --turn_reminder;"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["t8\t", "t16\t--max_turns 16",
                                     "t16e\t--max_turns 16 --prompt_variant efficient --turn_reminder"]


@pytest.mark.parametrize("spec", ["noequals", "=--max_turns 2", "a b=--x", "a=;a=--y", "a_b=--x"])
def test_parse_eval_variants_rejects(spec):
    r = _bash(f'parse_eval_variants "{spec}"')
    assert r.returncode != 0 and "EVAL_VARIANTS" in r.stderr


def test_select_models():
    assert _bash('select_models "A C"').stdout.split() == ["base", "A", "C"]
    assert _bash('select_models "A C" "" 1').stdout.split() == ["A", "C"]
    assert _bash('select_models "A B C" "C,base"').stdout.split() == ["base", "C"]
    r = _bash('select_models "A" "Z"')
    assert r.returncode != 0 and "RUN_MODELS" in r.stderr
    assert _bash('select_models "" "" 1').returncode != 0


def test_summary_records_cost_columns(tmp_path):
    (tmp_path / "base__t8").mkdir()
    (tmp_path / "base__t8" / "result.json").write_text(json.dumps({
        "summary": {"accuracy_mean": 0.5, "avg_tool_calls": 3.5, "avg_completion_tokens": 1200.0, "n_episodes": 4},
        "status": {"ok": True}}))
    r = _bash(f'write_sweep_summary "{tmp_path}" base__t8:0')
    assert r.returncode == 0, r.stderr
    row = json.loads((tmp_path / "sweep_summary.json").read_text())["base__t8"]
    assert row["avg_tool_calls"] == 3.5 and row["avg_completion_tokens"] == 1200.0 and row["status"] == "ok"


def test_vllm_reasoning_flags():
    # unset (instruct models): no flags, the serve line is unchanged
    r = _bash("vllm_reasoning_flags")
    assert r.returncode == 0 and r.stdout == ""
    # set (thinking models): --reasoning-parser <name>, one word per line
    r = _bash("vllm_reasoning_flags", VLLM_REASONING_PARSER="qwen3")
    assert r.returncode == 0 and r.stdout.split() == ["--reasoning-parser", "qwen3"]
    r = _bash("vllm_reasoning_flags", VLLM_REASONING_PARSER="deepseek_r1")
    assert r.stdout.split() == ["--reasoning-parser", "deepseek_r1"]


def test_vllm_tool_parser_and_serve_extra_flags():
    # default stays hermes (instruct and Qwen3-Thinking runs are unchanged)
    r = _bash("vllm_tool_parser_flags")
    assert r.returncode == 0 and r.stdout.split() == ["--tool-call-parser", "hermes"]
    r = _bash("vllm_tool_parser_flags", VLLM_TOOL_PARSER="qwen3_coder")
    assert r.stdout.split() == ["--tool-call-parser", "qwen3_coder"]
    # extra serve flags: one word per line, unset = nothing
    r = _bash("vllm_serve_extra_flags")
    assert r.returncode == 0 and r.stdout == ""
    r = _bash("vllm_serve_extra_flags", VLLM_SERVE_EXTRA="--language-model-only  --max-num-seqs 128")
    assert r.stdout.split() == ["--language-model-only", "--max-num-seqs", "128"]


def test_keep_reasoning_default_follows_reasoning_parser():
    # instruct runs (no reasoning parser): nothing, unchanged
    r = _bash("keep_reasoning_flags", SB_KEEP_REASONING="", VLLM_REASONING_PARSER="")
    assert r.returncode == 0 and r.stdout == ""
    # reasoning parser active: on by default
    r = _bash("keep_reasoning_flags", SB_KEEP_REASONING="", VLLM_REASONING_PARSER="qwen3")
    assert r.stdout.split() == ["--keep_reasoning"]
    # explicit override wins in both directions
    r = _bash("keep_reasoning_flags", SB_KEEP_REASONING="0", VLLM_REASONING_PARSER="qwen3")
    assert r.returncode == 0 and r.stdout == ""
    r = _bash("keep_reasoning_flags", SB_KEEP_REASONING="1", VLLM_REASONING_PARSER="")
    assert r.stdout.split() == ["--keep_reasoning"]


def test_upload_prefix_is_split():
    import importlib.util
    spec = importlib.util.spec_from_file_location("upload_run", EVAL_SH.parent / "hf_jobs" / "upload_run.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.split_name(["--out", "/x", "--split", "unseen", "--n", "5"]) == "unseen"
    assert m.split_name(["--split=fresh"]) == "fresh" and m.split_name(["--n", "5"]) == "eval"
