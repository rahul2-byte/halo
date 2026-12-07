"""Modal app that runs sensorbench/scripts/eval.sh exactly like hf_jobs/eval_job.sh (same image, env-var interface).

Launched by eval_modal.sh (do not run by hand). Config comes from env vars read at launch time:
  MODEL, EVAL_ARGS (shell-quoted string), GPU (L40S|A100-80GB|H100), TIMEOUT_MIN (required),
  LORA_ADAPTERS, EVAL_VARIANTS, SKIP_BASE, RUN_MODELS, ITEMS_TAR, DATA_REPO, EVAL_DEADLINE_S, CODE_REPO,
  VLLM_REASONING_PARSER, VLLM_TOOL_PARSER, VLLM_SERVE_EXTRA, VLLM_MAX_MODEL_LEN, GPU_UTIL (model-specific serve settings).
  EVAL_SAFETY_MARGIN_S (default 240): the eval stops this long before Modal's timeout. EVAL_UPLOAD_EVERY_S (unset = off):
  upload the partial run dir this often. Both are read in the container.
  EVAL_CPU (default 12 cores) and SB_SANDBOX_SLOTS (default EVAL_CPU - 4): see the CPU note below.
  Speed knobs already in eval.sh: --offset K, --n N (sharding), --concurrency C; GPU=H100 selects the H100.
HF_TOKEN is passed to the function as a call argument over Modal's encrypted channel (never written to disk or printed).
The container stdout is the log; the RESULT_JSON / SWEEP_RESULT_JSON line is also returned and printed locally.
"""
import base64
import os
import re
import shlex
import subprocess
import sys
import time

import modal

GPU = os.environ.get("GPU", "L40S")
if GPU not in ("L40S", "A100-80GB", "H100"):
    raise SystemExit("GPU must be L40S, A100-80GB or H100")
TIMEOUT_MIN = int(os.environ.get("TIMEOUT_MIN") or 0)
if not TIMEOUT_MIN and modal.is_local():
    raise SystemExit("TIMEOUT_MIN is required")
IMAGE = os.environ.get("VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
PINS = "pandas==2.3.3 numpy==2.4.6 openai==3.63.0 huggingface_hub==2.5.0 scipy==1.17.0 statsmodels==0.14.6 scikit-learn==1.8.0"

# Eval venv is built at image-build time (cached) on the image's own Python; the image's vLLM python is never modified.
BUILD_SH = f"""set -e
VLLM_PY="$(head -1 /usr/local/bin/vllm | sed 's/^#!//')"; [ -x "$VLLM_PY" ] || VLLM_PY=python3
mkdir -p /work
if command -v uv >/dev/null 2>&1; then
  uv venv -q /work/evalenv --python "$VLLM_PY"
  uv pip install --python /work/evalenv/bin/python -q {PINS}
else
  "$VLLM_PY" -m venv /work/evalenv
  /work/evalenv/bin/python -m pip install -q {PINS}
fi
/work/evalenv/bin/python -c "import numpy, pandas, scipy, statsmodels, sklearn"
/work/evalenv/bin/python -m compileall -q /work/evalenv/lib >/dev/null 2>&1 || true
"""
# run_commands is parsed as a Dockerfile line: pass the script as one base64 one-liner.
BUILD = "echo " + base64.b64encode(BUILD_SH.encode()).decode() + " | base64 -d | bash"
image = modal.Image.from_registry(IMAGE, add_python="3.12").entrypoint([]).pip_install("modal==1.7.0").run_commands(BUILD)
app = modal.App("sb-eval", image=image)
# Persistent cache: base model weights (HF hub cache) + LoRA adapters (LORA_DIR) survive across runs.
CACHE = "/cache"
hf_cache = modal.Volume.from_name("sensorbench-hf-cache", create_if_missing=True)
# vLLM torch.compile cache + inductor cache, kept per GPU type so a cache built on one card is never read on another.
# Not TRITON_CACHE_DIR: setting it next to vLLM's AOT compile cache broke cubin restore (rl_speed/research.md).
VCACHE = "/vcache"
vllm_cache = modal.Volume.from_name("sensorbench-vllm-cache", create_if_missing=True)
MODAL_TIMEOUT_S = max(TIMEOUT_MIN, 1) * 60
# CPU per concurrent sandbox (2026-12-07): with cpu=8 and 40 episodes in flight, 25 of 1493 rl_c1 tool calls (1.7%)
# hit the 10 s wall-clock kill; the same items at concurrency 1 had 0. Modal's cpu= is physical cores. Sandbox calls
# that execute at once are capped at SB_SANDBOX_SLOTS (run_eval --sandbox_slots); episodes still run --concurrency at
# once and only code execution queues, outside the 10 s timer. EVAL_CPU - slots cores stay free for vLLM + the loop.
# Cost: +4 cores over the old cpu=8, about $0.05 per 15-min eval (Modal CPU ~ $0.047/core/h; not re-fetched).
EVAL_CPU = int(os.environ.get("EVAL_CPU") or 12)
SANDBOX_SLOTS = int(os.environ.get("SB_SANDBOX_SLOTS") or max(1, EVAL_CPU - 4))
if not 1 <= SANDBOX_SLOTS <= EVAL_CPU:
    raise SystemExit(f"SB_SANDBOX_SLOTS={SANDBOX_SLOTS} must be 1..EVAL_CPU={EVAL_CPU} (one core per executing sandbox)")
# Modal's timeout counts from container start; the eval deadline is derived from this moment (eval.sh reads it through
# sensorbench/eval/deadline.py, so the deadline cannot outlive the container).
_CONTAINER_START = time.time()

# Parallel prefetch of base model + adapters into the volume (runs on the eval venv; no-op for files already cached).
PREFETCH = r'''
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download as d
base = sys.argv[1]
jobs = [(base, None)]
for e in filter(None, (x.strip() for x in os.environ.get("LORA_ADAPTERS", "").split(","))):
    name, repo = e.split("=", 1)
    jobs.append((repo, os.path.join(os.environ["LORA_DIR"], name)))
def go(j):
    t = time.time()
    d(repo_id=j[0], local_dir=j[1], max_workers=16)
    print(f"[prefetch] {j[0]} done in {time.time()-t:.0f}s", flush=True)
with ThreadPoolExecutor(len(jobs)) as ex:
    list(ex.map(go, jobs))
'''

# Same body as the HF job, minus venv creation (done in the image).
RUN = r'''
set -uo pipefail
: "${HF_TOKEN:?HF_TOKEN missing}"
VLLM_PY="$(head -1 /usr/local/bin/vllm | sed "s/^#!//")"; [ -x "$VLLM_PY" ] || VLLM_PY=python3
EVAL_PY=/work/evalenv/bin/python
UPLOAD=/work/sb/sensorbench/scripts/hf_jobs/upload_run.py
# Upload what exists so far. Runs on exit (also on TERM/INT, which the trap turns into an exit) and, when
# EVAL_UPLOAD_EVERY_S is set, periodically, so a kill loses at most the episodes still in flight.
upload_out() { [ -f "$UPLOAD" ] && timeout 240 "$EVAL_PY" "$UPLOAD" /tmp/sb_eval_out "$@" || true; }
UPLOAD_LOOP_PID=""
on_exit() { [ -n "$UPLOAD_LOOP_PID" ] && kill "$UPLOAD_LOOP_PID" 2>/dev/null; upload_out "$@"; }
trap 'on_exit "$@"' EXIT
trap 'exit 143' TERM INT HUP
echo "sandbox-probe: uid=$(id -u) bwrap=$(command -v bwrap || echo none)"
"$VLLM_PY" -c "import vllm; print('vllm', vllm.__version__, '(image python, untouched)')"
if [ -n "${CODE_TAR:-}" ]; then
  # One file instead of a snapshot: a snapshot does one HEAD per file, and parallel shards hit the Hub rate limit.
  "$EVAL_PY" -c "import os, tarfile; from huggingface_hub import hf_hub_download as h; t = h(repo_id=os.environ['CODE_TAR_REPO'], repo_type='dataset', filename=os.environ['CODE_TAR']); os.makedirs('/work/sb', exist_ok=True); tarfile.open(t).extractall('/work/sb')"
else
  "$EVAL_PY" -c "import os; from huggingface_hub import snapshot_download as d; d(repo_id=os.environ['CODE_REPO'], repo_type='dataset', local_dir='/work/sb')"
fi
export PYTHON="$EVAL_PY" PYTHONPATH="/work/sb:${PYTHONPATH:-}"
cd /work/sb
: "${CONTAINER_START_EPOCH:?set by the Modal wrapper}" "${MODAL_TIMEOUT_S:?set by the Modal wrapper}"
CAP_S="${EVAL_DEADLINE_S:-}"   # an explicit EVAL_DEADLINE_S can only lower the derived deadline
CAP_ARG=(); [ -n "$CAP_S" ] && CAP_ARG=(--cap-s "$CAP_S")
EVAL_DEADLINE_S="$("$EVAL_PY" -m sensorbench.eval.deadline --container-start "$CONTAINER_START_EPOCH" \
  --timeout-s "$MODAL_TIMEOUT_S" --margin-s "${EVAL_SAFETY_MARGIN_S:-240}" ${CAP_ARG[@]+"${CAP_ARG[@]}"})"
export EVAL_DEADLINE_S
echo "[modal] eval deadline ${EVAL_DEADLINE_S}s from now (Modal timeout ${MODAL_TIMEOUT_S}s from container start, margin ${EVAL_SAFETY_MARGIN_S:-240}s)"
if [ -n "${EVAL_UPLOAD_EVERY_S:-}" ]; then
  ( while sleep "$EVAL_UPLOAD_EVERY_S"; do upload_out "$@"; done ) &
  UPLOAD_LOOP_PID=$!
fi
bash sensorbench/scripts/eval.sh "$@"
'''


def _commit(vol: modal.Volume, what: str) -> None:
    # A failed commit only costs the next boot its warm cache; it must not fail the eval.
    try:
        vol.commit()
    except Exception as exc:  # noqa: BLE001
        print(f"[modal] {what} commit failed: {type(exc).__name__}: {exc}", flush=True)


@app.function(volumes={CACHE: hf_cache, VCACHE: vllm_cache}, gpu=GPU, timeout=MODAL_TIMEOUT_S, cpu=EVAL_CPU, memory=65536)
def run_eval(model: str, eval_args: list[str], env: dict) -> dict:
    t0 = time.time()
    full_env = {**os.environ, **env, "HF_HOME": f"{CACHE}/hf", "HF_HUB_CACHE": f"{CACHE}/hf/hub", "LORA_DIR": f"{CACHE}/sb_lora",
                "HF_HUB_DISABLE_XET": env.get("HF_HUB_DISABLE_XET", "1"), "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HUB_DOWNLOAD_TIMEOUT": "60",
                "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
                "VLLM_CACHE_ROOT": f"{VCACHE}/{GPU}/vllm", "TORCHINDUCTOR_CACHE_DIR": f"{VCACHE}/{GPU}/inductor",
                "CONTAINER_START_EPOCH": repr(_CONTAINER_START)}
    print(f"[modal] container start; prefetching model + adapters into volume {CACHE}", flush=True)
    pf = subprocess.run(["/work/evalenv/bin/python", "-c", PREFETCH, model], env=full_env)
    hf_cache.commit()
    print(f"[modal] prefetch rc={pf.returncode}, volume committed after {time.time()-t0:.0f}s", flush=True)
    if pf.returncode != 0:
        return {"rc": 3, "result": "", "msg": "prefetch of model/adapters failed"}
    cmd = ["bash", "-c", RUN, "eval_job", model, "--out", "/tmp/sb_eval_out", *eval_args]
    p = subprocess.Popen(cmd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    result = ""
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if line.startswith("[eval.sh] vLLM healthy"):  # the compile cache is complete once the engine is up
                _commit(vllm_cache, "vLLM cache")
            if re.match(r"(SWEEP_)?RESULT_JSON:", line):
                result = line.strip()
        return {"rc": p.wait(), "result": result}
    finally:
        _commit(vllm_cache, "vLLM cache")


@app.local_entrypoint()
def main():
    model = os.environ["MODEL"]
    eval_args = shlex.split(os.environ.get("EVAL_ARGS", ""))
    env = {"HF_TOKEN": os.environ["HF_TOKEN"], "CODE_REPO": os.environ.get("CODE_REPO", "rahulsingh22/sensorbench-code")}
    for k in ("LORA_ADAPTERS", "EVAL_VARIANTS", "SKIP_BASE", "RUN_MODELS", "ITEMS_TAR", "DATA_REPO", "EVAL_DEADLINE_S",
              "VLLM_REASONING_PARSER", "VLLM_TOOL_PARSER", "VLLM_SERVE_EXTRA", "SB_KEEP_REASONING", "VLLM_MAX_MODEL_LEN",
              "GPU_UTIL", "VLLM_SPECULATIVE_CONFIG", "EVAL_UPLOAD_EVERY_S", "EVAL_SAFETY_MARGIN_S", "CODE_TAR", "CODE_TAR_REPO"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    # The container re-imports this file without TIMEOUT_MIN, so its own MODAL_TIMEOUT_S would be the 60 s fallback.
    env["MODAL_TIMEOUT_S"] = str(MODAL_TIMEOUT_S)
    env["SB_SANDBOX_SLOTS"] = str(SANDBOX_SLOTS)  # read by run_eval (default of --sandbox_slots)
    # EVAL_HF_XET=1 turns the Hub xet path on for the download. Default 0 keeps HF_HUB_DISABLE_XET=1 for every other model.
    # Why: the r3 merged shard failed with xet off (peer closed at 73413 of 3990429408 bytes) and downloaded in 22 s with xet on.
    if os.environ.get("EVAL_HF_XET") == "1":
        env["HF_HUB_DISABLE_XET"] = "0"
    print(f"[modal] cpu={EVAL_CPU} cores, sandbox slots={SANDBOX_SLOTS}", flush=True)
    if env.get("ITEMS_TAR") and "DATA_REPO" not in env:
        env["DATA_REPO"] = "rahulsingh22/sensorbench"
    out = run_eval.remote(model, eval_args, env)
    print("MODAL_RC:", out["rc"])
    print(out["result"] or "NO RESULT_JSON LINE")
    if out["rc"] != 0 or not out["result"]:
        print("MODAL_FAILED: " + (out.get("msg") or "eval exited non-zero or printed no result (vLLM died or never became healthy?)"), file=sys.stderr)
        sys.exit(1)
