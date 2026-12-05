"""check_vllm_lora.sh must fail on a vLLM log that reports an unloaded LoRA module and pass on a clean one."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_vllm_lora.sh"


def _run(tmp_path, text):
    log = tmp_path / "vllm.log"
    log.write_text(text)
    return subprocess.run(["bash", str(SCRIPT), str(log)], capture_output=True, text=True)


def test_fails_on_unsupported_lora_module(tmp_path):
    res = _run(tmp_path, "INFO LoRA sft_v3 loaded\nWARNING LoRA module in_proj_qkvz not supported, skipped\n")
    assert res.returncode == 1
    assert "in_proj_qkvz" in res.stdout


def test_fails_on_unmatched_lora_module(tmp_path):
    res = _run(tmp_path, "ERROR lora adapter sft_v3: unmatched module model.layers.0.linear_attn.in_proj_qkv\n")
    assert res.returncode == 1


def test_passes_on_clean_log(tmp_path):
    res = _run(tmp_path, "INFO Loading LoRA adapter sft_v3 done\nINFO Application startup complete\n")
    assert res.returncode == 0


def test_fails_on_missing_log(tmp_path):
    res = subprocess.run(["bash", str(SCRIPT), str(tmp_path / "absent.log")], capture_output=True, text=True)
    assert res.returncode == 1
