"""Modal app: general-skills check (IFEval, GSM8K, MMLU, BFCL tool use) of a base model and LoRA adapters.

Launched by general_bench.sh (do not run by hand). Env at launch: MODEL, LORA_ADAPTERS ("name=org/repo,..."), GPU, TIMEOUT_MIN,
LIMIT (smoke: items per subset), OUT_REPO. HF_TOKEN is passed as a call argument (never printed). The app ends when the call returns.
"""
import base64
import os
import subprocess
import time
from pathlib import Path

import modal

GPU = os.environ.get("GPU", "L40S")
if GPU not in ("L40S", "A100-80GB", "H100"):
    raise SystemExit("GPU must be L40S, A100-80GB or H100")
TIMEOUT_MIN = int(os.environ.get("TIMEOUT_MIN") or 0)
if not TIMEOUT_MIN and modal.is_local():
    raise SystemExit("TIMEOUT_MIN is required")
IMAGE = os.environ.get("VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
PINS = ("pandas==2.3.3 numpy==2.4.6 openai==3.63.0 huggingface_hub==2.5.0 pyarrow==22.0.0 "
        "langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.1 absl-py==2.3.1")
SRC = Path(__file__).resolve().parents[2] / "genbench" if modal.is_local() else Path("/work/genbench")

BUILD_SH = f"""set -e
VLLM_PY="$(head -1 /usr/local/bin/vllm | sed 's/^#!//')"; [ -x "$VLLM_PY" ] || VLLM_PY=python3
mkdir -p /work
if command -v uv >/dev/null 2>&1; then
  uv venv -q /work/evalenv --python "$VLLM_PY"
  uv pip install --python /work/evalenv/bin/python -q {PINS}
  uv pip install --python /work/evalenv/bin/python -q --no-deps lm_eval==0.4.9.1
else
  "$VLLM_PY" -m venv /work/evalenv
  /work/evalenv/bin/python -m pip install -q {PINS}
  /work/evalenv/bin/python -m pip install -q --no-deps lm_eval==0.4.9.1
fi
/work/evalenv/bin/python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab')]"
"""
BUILD = "echo " + base64.b64encode(BUILD_SH.encode()).decode() + " | base64 -d | bash"
image = (modal.Image.from_registry(IMAGE, add_python="3.12").entrypoint([]).pip_install("modal==1.7.0").run_commands(BUILD)
         .add_local_dir(str(SRC), "/work/genbench"))
lora_cache = modal.Volume.from_name("sb-lora-cache", create_if_missing=True)
hf_cache = modal.Volume.from_name("sensorbench-hf-cache", create_if_missing=True)
app = modal.App("sb-genbench", image=image)


@app.function(volumes={"/var/tmp/sb_lora": lora_cache, "/cache": hf_cache}, gpu=GPU, timeout=max(TIMEOUT_MIN, 1) * 60, cpu=8, memory=65536)
def run_bench(model: str, adapters: str, hf_token: str, out_repo: str, limit: int) -> dict:
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    cmd = ["/work/evalenv/bin/python", "/work/genbench/run.py", "--base", model, "--adapters", adapters, "--out", "/tmp/gb_out",
           "--upload-repo", out_repo, "--upload-path", f"genbench/{ts}"] + (["--limit", str(limit)] if limit else [])
    p = subprocess.Popen(cmd, env={**os.environ, "HF_TOKEN": hf_token, "SB_VOLUME_COMMIT": "1", "HF_HUB_DISABLE_XET": "1", "HF_HOME": "/cache/hf", "HF_HUB_CACHE": "/cache/hf/hub", "VLLM_ENGINE_READY_TIMEOUT_S": "1800", "HF_HUB_DOWNLOAD_TIMEOUT": "60"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    result = ""
    for line in p.stdout:
        print(line, end="", flush=True)
        if line.startswith("GENBENCH_JSON:"):
            result = line.strip()
    rc = p.wait()
    # commit from the container's own python (it has modal/grpclib; the eval venv, where run.py runs, does not)
    lora_cache.commit()
    hf_cache.commit()
    return {"rc": rc, "result": result}


@app.local_entrypoint()
def main():
    out = run_bench.remote(os.environ["MODEL"], os.environ.get("LORA_ADAPTERS", ""), os.environ["HF_TOKEN"],
                           os.environ.get("OUT_REPO", "rahulsingh22/sensorbench-runs"), int(os.environ.get("LIMIT") or 0))
    print("MODAL_RC:", out["rc"])
    print(out["result"] or "NO GENBENCH_JSON LINE")
