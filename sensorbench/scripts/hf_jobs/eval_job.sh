#!/usr/bin/env bash
# Eval a model on HF Jobs: ./eval_job.sh <model> [eval.sh args], e.g. ./eval_job.sh Qwen/Qwen3-4B-Instruct-2507 --split eval --n 100 --seeds 0
# Uses Halo's vLLM image (the trainer image has no vllm). FLAVOR default rtx-pro-6000 ($2.75/h); FLAVOR=l40sx1 ($1.80/h, 48 GB, untested) is allowed,
# TIMEOUT default 45m. The job prints a RESULT_JSON: line at the end. Needs a prior ./push_code.sh.
# LoRA sweep (one vLLM server, base + adapters on the same items): LORA_ADAPTERS="nameA=org/repoA,nameB=org/repoB" TIMEOUT=90m
#   ./eval_job.sh Qwen/Qwen3-4B-Instruct-2507 --n 100 --seeds 0   -> prints SWEEP_RESULT_JSON: (see eval.sh). Set EVAL_DEADLINE_S
#   a few minutes under TIMEOUT so results are written before the job is killed.
# Prepared items: ITEMS_TAR=sets/selfdistill_set.tar [DATA_REPO=rahulsingh22/sensorbench] -> eval.sh untars that set (train items) instead of building a split.
# Variants: EVAL_VARIANTS="t8=;t16=--max_turns 16" (models x settings, see eval.sh), plus optional SKIP_BASE=1, RUN_MODELS="base,A".
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN missing (expected in halo-private/.env)" >&2; exit 1; }
MODEL="${1:?model id}"; shift
FLAVOR="${FLAVOR:-rtx-pro-6000}"; TIMEOUT="${TIMEOUT:-45m}"
case "$FLAVOR" in rtx-pro-6000|l40sx1) ;; *) echo "eval_job.sh: FLAVOR must be rtx-pro-6000 or l40sx1" >&2; exit 1;; esac
# The vLLM image comes from images.lock for this flavor (a flavor the lock does not list is refused by images.py).
VLLM_IMAGE="${VLLM_IMAGE:-$(python3 "$HERE/images.py" resolve vllm "$FLAVOR")}"; check_image "$VLLM_IMAGE"
echo "MAX COST: ${TIMEOUT} x \$$(flavor_rate "$FLAVOR")/h (${FLAVOR})"
spend_guard_check "$(python3 -c "print(round(${TIMEOUT%m}/60*$(flavor_rate "$FLAVOR"),2))")"
JOB_ENV=(-e CODE_REPO="$CODE_REPO"); NAME=sb-eval
[ -n "${LORA_ADAPTERS:-}" ] && { JOB_ENV+=(-e LORA_ADAPTERS="$LORA_ADAPTERS"); NAME=sb-eval-sweep; echo "LoRA sweep: $LORA_ADAPTERS"; }
for v in EVAL_VARIANTS SKIP_BASE RUN_MODELS ITEMS_TAR VLLM_MAX_MODEL_LEN; do if [ -n "${!v:-}" ]; then JOB_ENV+=(-e "$v=${!v}"); fi; done
[ -n "${ITEMS_TAR:-}" ] && JOB_ENV+=(-e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}")
[ -n "${EVAL_DEADLINE_S:-}" ] && JOB_ENV+=(-e EVAL_DEADLINE_S="$EVAL_DEADLINE_S")
hf jobs run --detach --name "$NAME" --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --secrets HF_TOKEN "${JOB_ENV[@]}" "$VLLM_IMAGE" -- bash -c '
set -euo pipefail
: "${HF_TOKEN:?HF_TOKEN secret missing in the job}"
VLLM_PY="$(head -1 /usr/local/bin/vllm | sed "s/^#!//")"; [ -x "$VLLM_PY" ] || VLLM_PY=python3
# The image'"'"'s own Python (vLLM + its openai/numpy/huggingface_hub) is NEVER modified. Everything else (code download,
# item build/oracle, run_eval, sandbox) runs in a separate venv built on the same interpreter; only `vllm serve` uses the image.
if command -v uv >/dev/null 2>&1; then
  uv venv -q /work/evalenv --python "$VLLM_PY"
  uv pip install --python /work/evalenv/bin/python -q pandas==2.3.3 numpy==2.4.6 openai==3.63.0 huggingface_hub==2.5.0 scipy==1.17.0 statsmodels==0.14.6 scikit-learn==1.8.0
else  # fallback when the image has no uv
  "$VLLM_PY" -m venv /work/evalenv
  /work/evalenv/bin/python -m pip install -q pandas==2.3.3 numpy==2.4.6 openai==3.63.0 huggingface_hub==2.5.0 scipy==1.17.0 statsmodels==0.14.6 scikit-learn==1.8.0
fi
EVAL_PY=/work/evalenv/bin/python
"$EVAL_PY" -m compileall -q /work/evalenv/lib >/dev/null 2>&1 || true  # precompiled pandas/numpy: the jail runs with PYTHONDONTWRITEBYTECODE
# keep the run even on failure: print 3 trajectories and upload /tmp/sb_eval_out to the PRIVATE dataset repo (see upload_run.py)
trap "[ -f /work/sb/sensorbench/scripts/hf_jobs/upload_run.py ] && \"$EVAL_PY\" /work/sb/sensorbench/scripts/hf_jobs/upload_run.py /tmp/sb_eval_out \"\$1\" \"\${@:2}\" || true" EXIT
"$VLLM_PY" -c "import vllm; print(\"vllm\", vllm.__version__, \"(image python, untouched)\")"
"$EVAL_PY" -c "import scipy, statsmodels, sklearn; print(\"evalenv sci: scipy\", scipy.__version__, \"statsmodels\", statsmodels.__version__, \"sklearn\", sklearn.__version__)"
"$EVAL_PY" -c "import numpy, pandas, openai, huggingface_hub; print(\"evalenv: numpy\", numpy.__version__, \"pandas\", pandas.__version__, \"openai\", openai.__version__, \"huggingface_hub\", huggingface_hub.__version__)"
"$EVAL_PY" -c "import os; from huggingface_hub import snapshot_download as d; d(repo_id=os.environ[\"CODE_REPO\"], repo_type=\"dataset\", local_dir=\"/work/sb\")"
export PYTHON="$EVAL_PY" PYTHONPATH="/work/sb:${PYTHONPATH:-}"
cd /work/sb
bash sensorbench/scripts/eval.sh "$@"
' eval_job "$MODEL" --out /tmp/sb_eval_out "$@"
