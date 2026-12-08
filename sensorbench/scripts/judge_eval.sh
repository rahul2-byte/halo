#!/usr/bin/env bash
# Judged SensorBench eval, one command, on the public Halo image (one H100/H200/B200/B300, no tokens needed):
#   bash sensorbench/scripts/judge_eval.sh --model <hub id> --seed <int> [--n <int>] [--dry-run]
# Runs all 320 items of eval-hard-v1 with the t16libs recipe (stateful confined sandbox, sci libs, thinking on) through
# sensorbench/scripts/eval.sh, then prints accuracy / precision / coverage / cut-off (sensorbench.eval.judge_summary).
# --n is for smoke tests only (default and judged value: 320). --dry-run runs the preflight and prints the command.
# Env (all optional): VLLM_SERVER_URL (existing endpoint serving the model name exactly; no local GPU/vLLM needed),
#   EVAL_ITEMS_TAR (local tar, skips the download), EVAL_ITEMS_REPO, EVAL_ITEMS_FILE, EVAL_ITEMS_SHA256, EVAL_DEADLINE_S
#   (default 5400, includes vLLM start-up), EVAL_SANDBOX (default auto: bwrap if its real probe passes, else uidjail as root, else fail loud, never unconfined), EVAL_CONCURRENCY (default 48),
#   JUDGE_OUT (results dir), JUDGE_WORK (venv + downloaded tar, outside the repo, default /var/tmp/judge_eval/work).
[ -n "${BASH_VERSION:-}" ] || { echo "[judge] run this with bash: bash sensorbench/scripts/judge_eval.sh ..." >&2; exit 2; }
set -euo pipefail

die() { echo "[judge] ERROR: $*" >&2; exit 2; }

MODEL=""; SEED=""; N=320; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2;;
    --seed) SEED="${2:-}"; shift 2;;
    --n) N="${2:-}"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) die "unknown argument '$1' (usage: --model <hub id> --seed <int> [--n <int>] [--dry-run])";;
  esac
done
[ -n "$MODEL" ] || die "--model <hub id> is required"
case "$MODEL" in *[[:space:]]*) die "--model must not contain spaces";; esac
[[ "$SEED" =~ ^[0-9]+$ ]] || die "--seed is required and must be a non-negative integer"
[[ "$N" =~ ^[0-9]+$ ]] && [ "$N" -ge 1 ] && [ "$N" -le 320 ] || die "--n must be an integer in 1..320"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SHA_PIN="884b0ee2ef4b84108a138b887707f4bd853c2bde6f7af3a2546f1c600e128305"
ITEMS_REPO="${EVAL_ITEMS_REPO:-rahulsingh22/sensorbench}"
ITEMS_FILE="${EVAL_ITEMS_FILE:-items/eval_hard_v1.tar}"
ITEMS_SHA="${EVAL_ITEMS_SHA256:-$SHA_PIN}"
DEADLINE="${EVAL_DEADLINE_S:-5400}"
SANDBOX="${EVAL_SANDBOX:-auto}"
case "$SANDBOX" in auto|bwrap|uidjail) ;; *) die "EVAL_SANDBOX must be auto, bwrap or uidjail (got '$SANDBOX')";; esac
CONCURRENCY="${EVAL_CONCURRENCY:-48}"
SLUG="$(echo "$MODEL" | tr '/: ' '___')"
JUDGE_WORK="${JUDGE_WORK:-/var/tmp/judge_eval/work}"
JUDGE_OUT="${JUDGE_OUT:-/var/tmp/judge_eval/${SLUG}_s${SEED}_$(date -u +%Y%m%dT%H%M%SZ)}"
PINS="pandas==2.3.3 numpy==2.4.6 openai==3.63.0 huggingface_hub==2.5.0 scipy==1.17.0 statsmodels==0.14.6 scikit-learn==1.8.0"
VARIANTS="t16libs=--max_turns 16 --stateful_sandbox --sci_libs --prompt_variant efficient_libs --turn_reminder --final_answer_on_limit --max_tokens 8192"

# ---- preflight
BASE_PY=python3
if command -v vllm >/dev/null 2>&1; then   # same interpreter the vllm launcher uses (as the Modal build does)
  VP="$(head -1 "$(command -v vllm)" | sed 's/^#!//')"
  [ -x "$VP" ] && BASE_PY="$VP"
fi
command -v "$BASE_PY" >/dev/null 2>&1 || die "python3 not found; install Python >= 3.12"
"$BASE_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
  || die "$BASE_PY is $("$BASE_PY" --version 2>&1); need Python >= 3.12 (run inside the Halo image)"
if [ -n "${VLLM_SERVER_URL:-}" ]; then
  SERVER_DESC="existing endpoint VLLM_SERVER_URL (no local vLLM started)"
  GPU_DESC="not needed (VLLM_SERVER_URL set)"
elif [ "$DRY" = 1 ]; then
  SERVER_DESC="local vLLM (vllm + GPU checks skipped in dry-run)"
  GPU_DESC="skipped in dry-run"
else
  command -v vllm >/dev/null 2>&1 || die "vllm not on PATH; run inside the Halo image or set VLLM_SERVER_URL"
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; a Hopper or Blackwell GPU is required"
  GPU_DESC="$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -E 'H100|H200|B200|B300' | head -1 || true)"
  [ -n "$GPU_DESC" ] || die "no H100/H200/B200/B300 GPU found (nvidia-smi shows: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ';'))"
  echo "[judge] GPU: $GPU_DESC"
  SERVER_DESC="local vLLM (started by eval.sh)"
fi

# ---- eval venv (outside the repo)
VENV="$JUDGE_WORK/venv"; PY="$VENV/bin/python"
if [ "$DRY" = 1 ]; then
  echo "[judge] venv: skipped in dry-run (would use $VENV)"
else
  mkdir -p "$JUDGE_WORK"
  if ! "$PY" -c 'import pandas, numpy, openai, scipy, statsmodels, sklearn' >/dev/null 2>&1; then
    [ -x "$PY" ] || "$BASE_PY" -m venv "$VENV"
    "$PY" -m pip install -q $PINS || die "pip install of the pinned eval packages failed (needs network access to PyPI)"
  fi
fi

# ---- sandbox (resolved to a concrete confined backend; never "auto" and never unconfined)
if [ "$DRY" = 1 ]; then
  RESOLVED="$SANDBOX"
  echo "[judge] sandbox: resolved at run time (mode $SANDBOX)"
else
  SB_OUT="$(PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m sensorbench.eval.judge_sandbox --mode "$SANDBOX")" \
    || die "no usable confined sandbox for mode '$SANDBOX' (see JUDGE_SANDBOX_FAIL above)"
  RESOLVED="$(printf '%s\n' "$SB_OUT" | sed -n 's/^SANDBOX=//p')"
  echo "[judge] sandbox: $RESOLVED ($(printf '%s\n' "$SB_OUT" | sed -n 's/^REASON=//p'))"
fi

# ---- items
if [ -n "${EVAL_ITEMS_TAR:-}" ]; then
  TAR="$EVAL_ITEMS_TAR"
elif [ "$DRY" = 1 ]; then
  TAR=""
else
  TAR="$("$PY" -c '
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id=sys.argv[1], repo_type="dataset", filename=sys.argv[2], local_dir=sys.argv[3]))
' "$ITEMS_REPO" "$ITEMS_FILE" "$JUDGE_WORK/items")" || die "download of $ITEMS_REPO:$ITEMS_FILE failed (is the dataset public yet?)"
fi
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
echo "[judge] token variables cleared before the eval"
echo "[judge] token variables left in the eval environment: $(env | grep -cE '^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HF_HUB_TOKEN)=' || true)"
if [ -n "$TAR" ]; then
  [ -f "$TAR" ] || die "items tar not found: $TAR"
  GOT="$(sha256sum "$TAR" | cut -d' ' -f1)"
  [ "$GOT" = "$ITEMS_SHA" ] || die "items sha256 mismatch for $TAR: got $GOT, expected $ITEMS_SHA"
  SHA_RESULT="ok ($ITEMS_SHA)"
else
  SHA_RESULT="not checked (no tar in dry-run)"
fi

# ---- banner + command
echo "[judge] model=$MODEL seed=$SEED n=$N sandbox=$RESOLVED concurrency=$CONCURRENCY deadline_s=$DEADLINE"
echo "[judge] items sha256: $SHA_RESULT | server: $SERVER_DESC | gpu: $GPU_DESC | out: $JUDGE_OUT"

EVAL_ENV=(ITEMS_TAR="${TAR:-<downloaded tar>}" PYTHON="$PY" PYTHONUNBUFFERED=1 VLLM_REASONING_PARSER=qwen3
  VLLM_TOOL_PARSER=qwen3_coder VLLM_SERVE_EXTRA=--language-model-only VLLM_MAX_MODEL_LEN=32768
  EVAL_DEADLINE_S="$DEADLINE" EVAL_VARIANTS="$VARIANTS")
[ -z "${VLLM_SERVER_URL:-}" ] || EVAL_ENV+=(VLLM_SERVER_URL="$VLLM_SERVER_URL")
CMD=(bash sensorbench/scripts/eval.sh "$MODEL" --split eval --n "$N" --seeds "$SEED" --enable_thinking on
  --sandbox "$RESOLVED" --concurrency "$CONCURRENCY" --out "$JUDGE_OUT")

if [ "$DRY" = 1 ]; then
  echo "[judge] dry-run: would run"
  printf '  env'; printf ' %q' "${EVAL_ENV[@]}"; echo
  printf ' '; printf ' %q' "${CMD[@]}"; echo
  echo "  then: PYTHONPATH=$ROOT $PY -m sensorbench.eval.judge_summary --run-dir $JUDGE_OUT/base__t16libs --model $MODEL --seed $SEED --n $N"
  exit 0
fi

# ---- run
mkdir -p "$JUDGE_OUT"
START=$SECONDS
set +e
env "${EVAL_ENV[@]}" "${CMD[@]}" 2>&1 | tee "$JUDGE_OUT/judge.log"
EVAL_RC=${PIPESTATUS[0]}
set -e
echo "[judge] eval.sh exit status $EVAL_RC, wall time $((SECONDS - START)) s"

set +e
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m sensorbench.eval.judge_summary \
  --run-dir "$JUDGE_OUT/base__t16libs" --model "$MODEL" --seed "$SEED" --n "$N" 2>&1 | tee -a "$JUDGE_OUT/judge.log"
SUM_RC=${PIPESTATUS[0]}
set -e
[ "$EVAL_RC" -eq 0 ] || exit "$EVAL_RC"
exit "$SUM_RC"
