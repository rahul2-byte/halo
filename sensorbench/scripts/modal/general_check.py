"""Modal app: general-skills check v2 of ONE model (genbench/run_v2.py), one container per model.

Launched by general_check.sh (do not run by hand). Env at launch: MODEL, NAME, GPU, TIMEOUT_MIN, LIMIT (smoke), OUT_DIR
(local dir for the slim per-item rows and summary), OUT_REPO. HF_TOKEN is passed as a call argument (never printed).
"""
import json
import os
import subprocess
import time
from pathlib import Path

import base64

import modal

GPU = os.environ.get("GPU", "L40S")
if GPU not in ("L40S", "A100-80GB", "H100"):
    raise SystemExit("GPU must be L40S, A100-80GB or H100")
TIMEOUT_MIN = int(os.environ.get("TIMEOUT_MIN") or 0)
if not TIMEOUT_MIN and modal.is_local():
    raise SystemExit("TIMEOUT_MIN is required")
IMAGE = os.environ.get("VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
# Same eval venv as general_bench.py (lm-eval 0.4.9.1 IFEval checker, pinned deps), so the image layer is shared.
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
hf_cache = modal.Volume.from_name("sensorbench-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("sensorbench-vllm-cache", create_if_missing=True)
app = modal.App("sb-genbench2", image=image)
MARGIN_S = 360  # in-flight 8192-token replies may still need minutes after the submit cutoff
SLIM_DROP = ("content", "reasoning", "call")


@app.function(volumes={"/cache": hf_cache, "/vcache": vllm_cache}, gpu=GPU, timeout=max(TIMEOUT_MIN, 1) * 60, cpu=8, memory=65536)
def run_check(model: str, name: str, hf_token: str, out_repo: str, limit: int, timeout_min: int, gpu: str,
              only_json: str = "") -> dict:
    t0 = time.time()
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    cmd = ["/work/evalenv/bin/python", "/work/genbench/run_v2.py", "--model", model, "--name", name, "--out", "/tmp/gc_out",
           "--deadline-s", str(timeout_min * 60 - MARGIN_S)]
    if limit:
        cmd += ["--limit", str(limit)]
    if only_json:
        cmd += ["--only-json", only_json]
    if out_repo:
        cmd += ["--upload-repo", out_repo, "--upload-path", f"genbench_v2/{ts}_{name}{'_smoke' if limit else ''}"]
    env = {**os.environ, "HF_TOKEN": hf_token, "HF_HOME": "/cache/hf", "HF_HUB_CACHE": "/cache/hf/hub", "HF_HUB_DISABLE_XET": "0",
           "HF_HUB_DOWNLOAD_TIMEOUT": "60", "VLLM_ENGINE_READY_TIMEOUT_S": "1500",
           "VLLM_CACHE_ROOT": f"/vcache/{gpu}/vllm", "TORCHINDUCTOR_CACHE_DIR": f"/vcache/{gpu}/inductor"}
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    result = ""
    for line in p.stdout:
        print(line, end="", flush=True)
        if line.startswith("GENBENCH2_JSON:"):
            result = line.strip()
    rc = p.wait()
    try:
        hf_cache.commit()
    except Exception as exc:  # noqa: BLE001
        print(f"hf cache commit failed: {exc}", flush=True)
    out = Path("/tmp/gc_out")
    items = out / f"{name}_items.jsonl"
    rows = [{k: v for k, v in json.loads(x).items() if k not in SLIM_DROP} for x in items.read_text().splitlines()] if items.exists() else []
    summ = out / f"{name}_summary.json"
    return {"rc": rc, "result": result, "rows": rows, "summary": json.loads(summ.read_text()) if summ.exists() else None,
            "container_s": round(time.time() - t0)}


@app.local_entrypoint()
def main():
    name = os.environ["NAME"]
    out_repo = os.environ.get("OUT_REPO", "")
    limit = int(os.environ.get("LIMIT") or 0)
    if not limit and not out_repo:
        raise SystemExit("OUT_REPO is required for a full run: per-item outputs are needed for the failure breakdown")
    only_json = os.environ.get("ONLY_JSON", "")
    out = run_check.remote(os.environ["MODEL"], name, os.environ["HF_TOKEN"], out_repo, limit, TIMEOUT_MIN, GPU, only_json)
    d = Path(os.environ["OUT_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out["rows"]))
    (d / f"{name}_summary.json").write_text(json.dumps({**(out["summary"] or {}), "container_s": out["container_s"]}, indent=1))
    print("MODAL_RC:", out["rc"], "container_s:", out["container_s"])
    print(out["result"] or "NO GENBENCH2_JSON LINE")
