#!/usr/bin/env bash
# One-command SensorBench eval (run inside the Halo image, repo root on PYTHONPATH, 1 GPU):
#   bash sensorbench/scripts/eval.sh <hf_model_id> [--split eval|fresh] [--n N] [--seeds 0,1,2] [--out DIR] [--fresh-seed S]
# Builds the split deterministically (eval: seed 0; fresh: --fresh-seed, default 0) into a temp dir, serves the model
# with vLLM (hermes tool parser, 16k context), runs the multi-turn tool loop with the training sandbox + grader.
#
# Endpoint mode (preferred by the competition guide): set VLLM_SERVER_URL=http://host:8000[/v1] and no server is
# started here; the endpoint must serve <hf_model_id> under that exact name. Launch it like this:
#   vllm serve <hf_model_id> --port 8000 --served-model-name <hf_model_id> --max-model-len 16384 \
#     --enable-auto-tool-choice --tool-call-parser hermes --gpu-memory-utilization 0.85
# Model and seed go in as arguments: first arg = model, --seeds 0,1,2 (sampling seeds), --fresh-seed S (data seed for
# --split fresh). Wall clock is capped at EVAL_DEADLINE_S (default 6600 s, under the 2 h limit); partial results are
# written if it is hit. Exit status is non-zero if the server is dead or >20% of calls fail at the API.
set -euo pipefail
MODEL="${1:?usage: eval.sh <hf_model_id> [--split eval|fresh] [--n N] [--seeds 0,1,2] [--out DIR]}"; shift
SPLIT=eval; N=""; SEEDS="0,1,2"; OUT=""; FRESH_SEED=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2;; --n) N="$2"; shift 2;; --seeds) SEEDS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;; --fresh-seed) FRESH_SEED="$2"; shift 2;;
    --sandbox) EXTRA+=(--sandbox "$2"); shift 2;; --concurrency) EXTRA+=(--concurrency "$2"); shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PY="${PYTHON:-python}"
SLUG="$(echo "$MODEL" | tr '/:' '__')"
OUT="${OUT:-$HOME/sb_eval/${SLUG}_${SPLIT}_$(date -u +%Y%m%dT%H%M%S)}"
mkdir -p "$OUT"
# data lives outside the repo, in a temp dir (answers jsonl must not sit in a path the sandbox can read)
DATA="$(mktemp -d /var/tmp/sb_eval_data.XXXXXX)"
PORT="${VLLM_PORT:-8000}"
# vLLM runs in its own session (setsid), so the whole group (API server + engine workers) is killed on exit.
cleanup() { [ -n "${VPID:-}" ] && { kill -TERM -- "-$VPID" 2>/dev/null || kill "$VPID" 2>/dev/null; wait "$VPID" 2>/dev/null; } || true; rm -rf "$DATA"; }
trap cleanup EXIT

SEED=0; [ "$SPLIT" = fresh ] && SEED="$FRESH_SEED"
"$PY" -c "
import pandas, sys
v = pandas.__version__
print('pandas', v)
if v != '2.3.3':
    print('WARNING: pandas', v, '!= 2.3.3: item answers were validated under 2.3.3 and some (timezone ties) differ', file=sys.stderr)
"
BUILD_N=(); [ -n "$N" ] && BUILD_N=(--n "$N")
"$PY" -m sensorbench.generator.build --split "$SPLIT" --seed "$SEED" ${BUILD_N[@]+"${BUILD_N[@]}"} --out "$DATA"

if [ -n "${VLLM_SERVER_URL:-}" ]; then
  BASE="${VLLM_SERVER_URL%/}"; BASE="${BASE%/v1}"; BASE_URL="$BASE/v1"
  echo "[eval.sh] using existing endpoint $BASE_URL (no server started)"
else
  VLLM_LOG="$OUT/vllm.log"
  BASE_URL="http://localhost:$PORT/v1"
  echo "[eval.sh] serving $MODEL (log: $VLLM_LOG)"
  setsid vllm serve "$MODEL" --port "$PORT" --served-model-name "$MODEL" --max-model-len 16384 \
    --enable-auto-tool-choice --tool-call-parser hermes --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
    >"$VLLM_LOG" 2>&1 &
  VPID=$!
  for i in $(seq 1 240); do   # up to 20 min
    curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$VPID" 2>/dev/null || { echo "[eval.sh] vLLM died:"; tail -40 "$VLLM_LOG"; exit 1; }
    sleep 5
  done
  curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "[eval.sh] vLLM never became healthy"; tail -40 "$VLLM_LOG"; exit 1; }
  echo "[eval.sh] vLLM healthy"
fi

# the budget covers data build + server startup too (SECONDS = time since this script began)
DEADLINE=$(( ${EVAL_DEADLINE_S:-6600} - SECONDS )); [ "$DEADLINE" -ge 60 ] || DEADLINE=60
"$PY" -m sensorbench.eval.run_eval --base_url "$BASE_URL" --model "$MODEL" --data_root "$DATA" \
  --split "$SPLIT" ${N:+--n "$N"} --seeds "$SEEDS" --out "$OUT" --deadline_s "$DEADLINE" \
  ${EXTRA[@]+"${EXTRA[@]}"}
echo "[eval.sh] results in $OUT"
