#!/usr/bin/env bash
# One-command SensorBench eval (run inside the Halo image, repo root on PYTHONPATH, 1 GPU):
#   bash sensorbench/scripts/eval.sh <hf_model_id> [--split eval|fresh|eval_v1|fresh_v1|unseen|train|...] [--n N] [--seeds 0,1,2] [--out DIR] [--fresh-seed S] [--offset K] [--templates a,b]
# --split train --offset K --templates a,b: eval on TRAIN items (self-distillation); skips the first K, keeps only those
# templates, refuses held-out templates. Builds the split deterministically (eval: seed 0; fresh/unseen: --fresh-seed, default 0; unseen = v2-only question types never seen in training) into a temp dir, serves the model
# with vLLM (hermes tool parser, 16k context), runs the multi-turn tool loop with the training sandbox + grader.
#
# Splits (what changed): `--split eval|fresh` now covers ALL 40 registered v2 question types (33 trained + 7 held out,
# round-robin over ALL_V2, held-out schemas only, no paraphrases, two-oracle agreement per item where a second oracle
# exists); the default --n is 200 = exactly 5 items per type. `--split eval_v1|fresh_v1` keeps the old v1-only 15-type
# eval/fresh (default --n 600, same seed bases: eval 1e6+, fresh 2e6+) so earlier numbers stay reproducible. Seed bases
# are unchanged (eval 1,000,000 / fresh 2,000,000), so eval items never collide with train seeds or ids.
# Packaged 40-type eval sets: --items_tar data/items/eval40_batch{1..8}.tar (5 types each, split label `eval`) with
# --split eval; --templates "a,b,..." still filters inside a tar.
#
# Endpoint mode (preferred by the competition guide): set VLLM_SERVER_URL=http://host:8000[/v1] and no server is
# started here; the endpoint must serve <hf_model_id> under that exact name. Launch it like this:
#   vllm serve <hf_model_id> --port 8000 --served-model-name <hf_model_id> --max-model-len 32768 \
#     --enable-auto-tool-choice --tool-call-parser hermes --gpu-memory-utilization 0.85
# Thinking models (Qwen3-*-Thinking): also set VLLM_REASONING_PARSER=qwen3 (or deepseek_r1, whichever this
# vLLM build lists) — eval.sh then adds --reasoning-parser <name> to the serve line; the hermes tool-call
# parser is unchanged. The reasoning is kept hidden: run_eval never sends reasoning_content back in later
# turns and grades only the visible final answer + tool calls (it does count reasoning tokens per turn).
# Model and seed go in as arguments: first arg = model, --seeds 0,1,2 (sampling seeds), --fresh-seed S (data seed for
# --split fresh). Wall clock is capped at EVAL_DEADLINE_S (default 6600 s, under the 2 h limit); partial results are
# written if it is hit. Episodes run concurrently (run_eval --concurrency, default 32); models/variants run one after
# another and share the one EVAL_DEADLINE_S budget. Exit status is non-zero if the server is dead or >20% of calls fail at the API.
#
# LoRA sweep: LORA_ADAPTERS="nameA=org/repoA,nameB=org/repoB" downloads each adapter repo, serves vLLM ONCE on the base
# <hf_model_id> with --enable-lora --lora-modules, then runs run_eval for the base (into $OUT/base) and for each adapter
# (served name = its short name, into $OUT/<name>), sharing the one EVAL_DEADLINE_S budget. A failed run does not stop the
# others. Writes $OUT/sweep_summary.json and prints a SWEEP_RESULT_JSON: line. Unset = the single-model behavior above.
#
# Real-data splits: --split train_real|eval_real|heldout_real builds items with `python -m sensorbench.generator.real.build`
# (needs the raw data under data/real/, which job/Modal images do NOT have). There, package the split locally with
# `python -m sensorbench.scripts.package_items --split heldout_real --n 200 --out items_heldout_real.tar`, upload it, and
# pass it as --items_tar with --split heldout_real (ITEMS_TAR works for any split label; the tar holds <split>.jsonl + files/).
#
# Prepared item set: --items_tar <path in DATA_REPO> (or env ITEMS_TAR; a local file path also works) downloads the tar
# (made by scripts/select_items.py: train.jsonl + files/) from the private dataset repo DATA_REPO (default
# rahulsingh22/sensorbench), untars it into the data dir instead of building a split, and evaluates those items under the --split label given
# (default train: held-out templates are still refused; the tar's <split>.jsonl must match the label). --n/--offset/--templates still apply.
#
# Variants (no-training settings): EVAL_VARIANTS="t8=;t16=--max_turns 16;t16e=--max_turns 16 --prompt_variant efficient --turn_reminder"
# (name=extra run_eval flags, ';'-separated) runs every selected model x every variant on the same server and items, into
# $OUT/<model>__<variant>, summarized under the same key (plus mean n_tool_calls / completion_tokens). Models = base (unless
# SKIP_BASE=1) + each LORA_ADAPTERS name, optionally filtered by RUN_MODELS="base,A". One shared EVAL_DEADLINE_S budget.
set -euo pipefail

# parse_eval_variants "t8=;t16=--max_turns 16" -> prints "name<TAB>flags" lines; non-zero on a malformed or duplicate name
parse_eval_variants() {
  local spec="$1" entry name flags seen=" "
  IFS=';' read -r -a _ventries <<<"$spec"
  for entry in "${_ventries[@]}"; do
    entry="${entry#"${entry%%[![:space:]]*}"}"; entry="${entry%"${entry##*[![:space:]]}"}"; [ -z "$entry" ] && continue
    name="${entry%%=*}"; flags="${entry#*=}"
    if [ "$name" = "$entry" ] || [[ ! "$name" =~ ^[A-Za-z0-9.-]+$ ]]; then
      echo "bad EVAL_VARIANTS entry '$entry' (want name=flags, name of letters/digits/./-)" >&2; return 2
    fi
    case "$seen" in *" $name "*) echo "duplicate EVAL_VARIANTS name '$name'" >&2; return 2;; esac
    seen="$seen$name "
    flags="${flags#"${flags%%[![:space:]]*}"}"; flags="${flags%"${flags##*[![:space:]]}"}"
    printf '%s\t%s\n' "$name" "$flags"
  done
}

# select_models "A B" ["base,A"] [skip_base] -> prints the model names to run (base first); non-zero on an unknown RUN_MODELS name
select_models() {
  local adapters="$1" filter="${2:-}" skip_base="${3:-}" all=() m f ok out=()
  [ "$skip_base" = 1 ] || all+=(base)
  for m in $adapters; do all+=("$m"); done
  if [ -n "$filter" ]; then
    IFS=',' read -r -a _want <<<"$filter"
    for f in "${_want[@]}"; do
      f="${f#"${f%%[![:space:]]*}"}"; f="${f%"${f##*[![:space:]]}"}"; [ -z "$f" ] && continue
      ok=0; for m in "${all[@]}"; do [ "$m" = "$f" ] && ok=1; done
      [ "$ok" = 1 ] || { echo "RUN_MODELS name '$f' is not among the available models (${all[*]:-none})" >&2; return 2; }
    done
    for m in "${all[@]}"; do for f in "${_want[@]}"; do [ "$m" = "$f" ] && { out+=("$m"); break; }; done; done
    all=("${out[@]+"${out[@]}"}")
  fi
  [ ${#all[@]} -gt 0 ] || { echo "no models selected (SKIP_BASE/RUN_MODELS leave nothing to run)" >&2; return 2; }
  printf '%s\n' "${all[@]}"
}

# parse_lora_adapters "a=org/x,b=org/y" -> prints "a org/x" lines; returns non-zero on a malformed or duplicate entry
# (callers use it inside $(...) under set -e, so any error aborts eval.sh before vLLM starts)
parse_lora_adapters() {
  local spec="$1" entry name repo seen=" "
  IFS=',' read -r -a _entries <<<"$spec"
  for entry in "${_entries[@]}"; do
    entry="${entry#"${entry%%[![:space:]]*}"}"; entry="${entry%"${entry##*[![:space:]]}"}"; [ -z "$entry" ] && continue
    name="${entry%%=*}"; repo="${entry#*=}"
    if [ "$name" = "$entry" ] || [ -z "$name" ] || [ -z "$repo" ] || [[ ! "$name" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$repo" =~ [[:space:]] ]] || [ "$name" = base ]; then
      echo "bad LORA_ADAPTERS entry '$entry' (want name=org/repo, name not 'base')" >&2; return 2
    fi
    case "$seen" in *" $name "*) echo "duplicate LORA_ADAPTERS name '$name'" >&2; return 2;; esac
    seen="$seen$name "
    echo "$name $repo"
  done
}

# vllm_reasoning_flags -> prints the vLLM reasoning-parser flags for VLLM_REASONING_PARSER (nothing when unset).
# Thinking models (e.g. Qwen3-*-Thinking) need --reasoning-parser so vLLM splits the chain of thought into
# message.reasoning_content and keeps the visible answer + hermes-parsed tool calls in content/tool_calls.
# Instruct models leave VLLM_REASONING_PARSER unset: the flag list stays empty and the serve line is unchanged.
vllm_reasoning_flags() {
  local p="${VLLM_REASONING_PARSER:-}"
  [ -n "$p" ] || return 0
  printf '%s\n' --reasoning-parser "$p"
}

# vllm_tool_parser_flags -> prints the tool-call parser flag. VLLM_TOOL_PARSER defaults to hermes (every instruct and
# Qwen3-Thinking run). Qwen3.5's model card names qwen3_coder, so its runs set VLLM_TOOL_PARSER=qwen3_coder.
vllm_tool_parser_flags() {
  printf '%s\n' --tool-call-parser "${VLLM_TOOL_PARSER:-hermes}"
}

# vllm_serve_extra_flags -> prints each word of VLLM_SERVE_EXTRA (extra vllm serve flags, space-separated, e.g.
# --language-model-only for a text-only run of a vision-language checkpoint). Unset = no words, serve line unchanged.
vllm_serve_extra_flags() {
  local words=()
  read -r -a words <<<"${VLLM_SERVE_EXTRA:-}"
  [ ${#words[@]} -eq 0 ] || printf '%s\n' "${words[@]}"
}

# vllm_speculative_flags -> prints --speculative-config with the JSON in VLLM_SPECULATIVE_CONFIG (e.g.
# '{"method":"mtp","num_speculative_tokens":2}' for the MTP head a Qwen3.5 checkpoint ships). Unset = nothing.
vllm_speculative_flags() {
  [ -n "${VLLM_SPECULATIVE_CONFIG:-}" ] || return 0
  printf '%s\n' --speculative-config "$VLLM_SPECULATIVE_CONFIG"
}

# keep_reasoning_flags -> prints --keep_reasoning when earlier turns' reasoning goes back into the context. Default:
# on whenever a reasoning parser is active (interleaved-thinking models such as Qwen3.5). SB_KEEP_REASONING=1 / 0
# forces it on / off. Instruct runs have no reasoning parser, so they print nothing and stay unchanged.
keep_reasoning_flags() {
  local keep="${SB_KEEP_REASONING:-}"
  [ -n "$keep" ] || { [ -n "${VLLM_REASONING_PARSER:-}" ] && keep=1; }
  [ "$keep" = 1 ] && printf '%s\n' --keep_reasoning
  return 0
}

# write_sweep_summary OUT "name:rc" ... -> writes OUT/sweep_summary.json and prints SWEEP_RESULT_JSON: (rc "skip" = not run)
write_sweep_summary() {
  local out="$1"; shift
  "${PY:-python}" - "$out" "$@" <<'PYSUM'
import json, sys
from pathlib import Path
out, rows = Path(sys.argv[1]), {}
for arg in sys.argv[2:]:
    name, rc = arg.rsplit(":", 1)
    row = {"rc": None if rc == "skip" else int(rc), "status": "skipped" if rc == "skip" else "failed", "accuracy": None}
    res = out / name / "result.json"
    if res.exists():
        try:
            r = json.loads(res.read_text())
            s = r.get("summary", {})
            row.update(accuracy=s.get("accuracy_mean"), accuracy_std=s.get("accuracy_std"),
                       accuracy_excl_failures=s.get("accuracy_excl_failures"), n_episodes=s.get("n_episodes"),
                       avg_tool_calls=s.get("avg_tool_calls"), avg_completion_tokens=s.get("avg_completion_tokens"),
                       partial=r.get("status", {}).get("partial"))
            if row["rc"] == 0 and r.get("status", {}).get("ok"):
                row["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"unreadable result.json: {exc}"
    rows[name] = row
(out / "sweep_summary.json").write_text(json.dumps(rows, indent=2))
print("SWEEP_RESULT_JSON: " + json.dumps(rows, separators=(",", ":")), flush=True)
PYSUM
}

# fetch_items_tar <tar path in DATA_REPO | local file> <dest dir> [split=train]: untars a prepared item set into dest (<split>.jsonl + files/)
fetch_items_tar() {
  local src="$1" dest="$2" local_tar="$1"
  if [ ! -f "$src" ]; then
    local_tar="$("${PY:-python}" -c "import os, sys; from huggingface_hub import hf_hub_download as d; print(d(repo_id=os.environ.get('DATA_REPO') or 'rahulsingh22/sensorbench', repo_type='dataset', filename=sys.argv[1]))" "$src")" || return 1
  fi
  tar -xf "$local_tar" -C "$dest" || return 1
  local want="${3:-train}"
  [ -f "$dest/$want.jsonl" ] || { echo "items tar has no $want.jsonl (split label must match the tar)" >&2; return 1; }
}

# sourced (tests): only define the helpers above
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi
MODEL="${1:?usage: eval.sh <hf_model_id> [--split eval|fresh|eval_v1|fresh_v1|unseen] [--n N] [--seeds 0,1,2] [--out DIR]}"; shift
SPLIT=eval; SPLIT_GIVEN=0; ITEMS_TAR_ARG="${ITEMS_TAR:-}"; N=""; SEEDS="0,1,2"; OUT=""; FRESH_SEED=0; EXTRA=(); OFFSET=0; TEMPLATES=""
while [ $# -gt 0 ]; do
  case "$1" in
    --split) SPLIT="$2"; SPLIT_GIVEN=1; shift 2;; --n) N="$2"; shift 2;; --seeds) SEEDS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;; --fresh-seed) FRESH_SEED="$2"; shift 2;;
    --offset) OFFSET="$2"; EXTRA+=(--offset "$2"); shift 2;; --templates) TEMPLATES="$2"; EXTRA+=(--templates "$2"); shift 2;;
    --items_tar) ITEMS_TAR_ARG="$2"; shift 2;;
    --sandbox) EXTRA+=(--sandbox "$2"); shift 2;; --concurrency) EXTRA+=(--concurrency "$2"); shift 2;;
    --enable_thinking) EXTRA+=(--enable_thinking "$2"); shift 2;;
    --only_ids) EXTRA+=(--only_ids "$2"); shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
if [ -n "$(keep_reasoning_flags)" ]; then EXTRA+=(--keep_reasoning); fi
[ -z "$ITEMS_TAR_ARG" ] || [ "$SPLIT_GIVEN" = 1 ] || SPLIT=train   # a prepared set without --split is evaluated as train items
case "$SPLIT" in eval|fresh|eval_v1|fresh_v1|unseen|train|train_real|eval_real|heldout_real) ;; *) echo "unknown --split $SPLIT" >&2; exit 2;; esac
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

SEED=0; { [ "$SPLIT" = fresh ] || [ "$SPLIT" = fresh_v1 ] || [ "$SPLIT" = unseen ]; } && SEED="$FRESH_SEED"
if { [ "$SPLIT" = train ] || [ "$SPLIT" = train_real ]; } && [ -n "$TEMPLATES" ]; then   # refuse held-out question types before building anything
  "$PY" -c "
import sys
from sensorbench.eval.run_eval import forbidden_train_templates
bad = {t for t in sys.argv[1].split(',') if t} & forbidden_train_templates()
sys.exit('refusing held-out templates for train: %s' % sorted(bad) if bad else 0)" "$TEMPLATES"
fi
"$PY" -c "
import pandas, sys
v = pandas.__version__
print('pandas', v)
if v != '2.3.3':
    print('WARNING: pandas', v, '!= 2.3.3: item answers were validated under 2.3.3 and some (timezone ties) differ', file=sys.stderr)
"
BUILD_N=(); [ -n "$N" ] && BUILD_N=(--n "$N")
if [ -n "$ITEMS_TAR_ARG" ]; then
  echo "[eval.sh] items from tar $ITEMS_TAR_ARG (no split build)"
  fetch_items_tar "$ITEMS_TAR_ARG" "$DATA" "$SPLIT"
elif [ "$SPLIT" = train ] && [ -n "$N" ]; then
  # --offset K / --templates: the train items are built as a prefix of the split, so build enough of them (K + N * ratio)
  BUILD_N=(--n "$("$PY" -c "
import sys
from sensorbench.generator.templates import TRAIN_TEMPLATES
off, n, sel = int(sys.argv[1]), int(sys.argv[2]), [t for t in sys.argv[3].split(',') if t]
T = len(TRAIN_TEMPLATES)
print(off + n * (-(-T // len(sel)) if sel else 1) + (T if sel else 0))" "$OFFSET" "$N" "$TEMPLATES")")
fi
if [ -z "$ITEMS_TAR_ARG" ]; then
  case "$SPLIT" in
    train_real|eval_real|heldout_real)
      [ -d "${SENSORBENCH_REAL_RAW:-data/real/raw}" ] || { echo "[eval.sh] $SPLIT needs raw data under data/real/ (not in job images): package locally with sensorbench/scripts/package_items.py and pass --items_tar" >&2; exit 2; }
      "$PY" -m sensorbench.generator.real.build --split "$SPLIT" --seed "$SEED" ${BUILD_N[@]+"${BUILD_N[@]}"} --out "$DATA";;
    *) "$PY" -m sensorbench.generator.build --split "$SPLIT" --seed "$SEED" ${BUILD_N[@]+"${BUILD_N[@]}"} --out "$DATA";;
  esac
fi

LORA_NAMES=(); LORA_ARGS=()
if [ -n "${LORA_ADAPTERS:-}" ]; then
  LORA_PAIRS="$(parse_lora_adapters "$LORA_ADAPTERS")"
  [ -n "$LORA_PAIRS" ] || { echo "[eval.sh] LORA_ADAPTERS set but empty" >&2; exit 2; }
  LORA_DIR="${LORA_DIR:-/var/tmp/sb_lora}"
  while read -r name repo; do
    LORA_NAMES+=("$name")
    if [ -z "${VLLM_SERVER_URL:-}" ]; then
      echo "[eval.sh] downloading adapter $name <- $repo"
      "$PY" -c "import sys; from huggingface_hub import snapshot_download as d; d(repo_id=sys.argv[1], local_dir=sys.argv[2])" \
        "$repo" "$LORA_DIR/$name" >/dev/null
      LORA_ARGS+=("$name=$LORA_DIR/$name")
    fi
  done <<<"$LORA_PAIRS"
fi
VLLM_LORA_FLAGS=()
[ ${#LORA_ARGS[@]} -gt 0 ] && VLLM_LORA_FLAGS=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --max-loras "${#LORA_ARGS[@]}" --lora-modules "${LORA_ARGS[@]}")

if [ -n "${VLLM_SERVER_URL:-}" ]; then
  BASE="${VLLM_SERVER_URL%/}"; BASE="${BASE%/v1}"; BASE_URL="$BASE/v1"
  echo "[eval.sh] using existing endpoint $BASE_URL (no server started)"
else
  VLLM_LOG="$OUT/vllm.log"
  BASE_URL="http://localhost:$PORT/v1"
  mapfile -t REASONING_FLAGS < <(vllm_reasoning_flags)
  if [ ${#REASONING_FLAGS[@]} -gt 0 ]; then
    echo "[eval.sh] reasoning parser ${REASONING_FLAGS[*]}; choices supported by this vLLM build:"
    vllm serve --help 2>&1 | grep -i -A8 'reasoning.parser' || true
  fi
  mapfile -t TOOL_FLAGS < <(vllm_tool_parser_flags)
  mapfile -t SERVE_EXTRA < <(vllm_serve_extra_flags)
  mapfile -t SPEC_FLAGS < <(vllm_speculative_flags)
  echo "[eval.sh] serving $MODEL${LORA_ARGS[0]:+ with LoRA ${LORA_ARGS[*]}} (log: $VLLM_LOG)"
  setsid vllm serve "$MODEL" --port "$PORT" --served-model-name "$MODEL" --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" \
    --enable-auto-tool-choice ${TOOL_FLAGS[@]+"${TOOL_FLAGS[@]}"} --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
    ${REASONING_FLAGS[@]+"${REASONING_FLAGS[@]}"} \
    ${SERVE_EXTRA[@]+"${SERVE_EXTRA[@]}"} \
    ${SPEC_FLAGS[@]+"${SPEC_FLAGS[@]}"} \
    ${VLLM_LORA_FLAGS[@]+"${VLLM_LORA_FLAGS[@]}"} >"$VLLM_LOG" 2>&1 &
  VPID=$!
  for i in $(seq 1 240); do   # up to 20 min
    curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$VPID" 2>/dev/null || { echo "[eval.sh] vLLM died:"; tail -40 "$VLLM_LOG"; exit 1; }
    sleep 5
  done
  curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "[eval.sh] vLLM never became healthy"; tail -40 "$VLLM_LOG"; exit 1; }
  echo "[eval.sh] vLLM healthy"
  # with LoRA adapters, abort unless vLLM's log shows every adapter module loaded; the full log goes to stdout
  if [ ${#LORA_NAMES[@]} -gt 0 ]; then
    bash "$(dirname "${BASH_SOURCE[0]}")/check_vllm_lora.sh" "$VLLM_LOG" || { echo "[eval.sh] aborting: vLLM did not load every LoRA module"; exit 1; }
  fi
  echo "[eval.sh] ---- vLLM log begin ($VLLM_LOG) ----"; cat "$VLLM_LOG"; echo "[eval.sh] ---- vLLM log end ----"
fi

if [ ${#LORA_NAMES[@]} -gt 0 ] || [ -n "${EVAL_VARIANTS:-}" ]; then
  # sweep: models x variants; the remaining budget is split evenly over the runs still to go
  VAR_NAMES=(""); VAR_FLAGS=("")
  if [ -n "${EVAL_VARIANTS:-}" ]; then
    VAR_PAIRS="$(parse_eval_variants "$EVAL_VARIANTS")"
    [ -n "$VAR_PAIRS" ] || { echo "[eval.sh] EVAL_VARIANTS set but empty" >&2; exit 2; }
    VAR_NAMES=(); VAR_FLAGS=()
    while IFS=$'\t' read -r vname vflags; do VAR_NAMES+=("$vname"); VAR_FLAGS+=("$vflags"); done <<<"$VAR_PAIRS"
  fi
  MODEL_LIST="$(select_models "${LORA_NAMES[*]:-}" "${RUN_MODELS:-}" "${SKIP_BASE:-}")"
  RUNS=(); RUN_VI=(); RUN_MODEL=()
  while read -r m; do
    for vi in "${!VAR_NAMES[@]}"; do
      if [ -n "${VAR_NAMES[$vi]}" ]; then RUNS+=("${m}__${VAR_NAMES[$vi]}"); else RUNS+=("$m"); fi
      RUN_VI+=("$vi"); RUN_MODEL+=("$m")
    done
  done <<<"$MODEL_LIST"
  RCS=(); i=0
  for name in "${RUNS[@]}"; do
    vi="${RUN_VI[$i]}"; model_name="${RUN_MODEL[$i]}"
    served="$model_name"; [ "$model_name" = base ] && served="$MODEL"
    read -r -a vextra <<<"${VAR_FLAGS[$vi]}"
    left=$(( ${EVAL_DEADLINE_S:-6600} - SECONDS )); todo=$(( ${#RUNS[@]} - i )); i=$((i + 1))
    if [ "$left" -lt 120 ]; then echo "[eval.sh] skip $name: only ${left}s left"; RCS+=("$name:skip"); continue; fi
    share=$(( left / todo ))
    echo "[eval.sh] === run $i/${#RUNS[@]}: $name (served as $served, deadline ${share}s${VAR_FLAGS[$vi]:+, flags ${VAR_FLAGS[$vi]}}) ==="
    rc=0
    "$PY" -m sensorbench.eval.run_eval --base_url "$BASE_URL" --model "$served" --data_root "$DATA" \
      --split "$SPLIT" ${N:+--n "$N"} --seeds "$SEEDS" --out "$OUT/$name" --deadline_s "$share" \
      ${EXTRA[@]+"${EXTRA[@]}"} ${vextra[@]+"${vextra[@]}"} || rc=$?
    RCS+=("$name:$rc")
    [ "$rc" -eq 0 ] || echo "[eval.sh] run $name failed (rc=$rc); continuing" >&2
  done
  write_sweep_summary "$OUT" "${RCS[@]}"
  echo "[eval.sh] sweep results in $OUT"
  for r in "${RCS[@]}"; do [ "${r##*:}" = 0 ] || exit 2; done
  exit 0
fi

# the budget covers data build + server startup too (SECONDS = time since this script began)
DEADLINE=$(( ${EVAL_DEADLINE_S:-6600} - SECONDS )); [ "$DEADLINE" -ge 60 ] || DEADLINE=60
"$PY" -m sensorbench.eval.run_eval --base_url "$BASE_URL" --model "$MODEL" --data_root "$DATA" \
  --split "$SPLIT" ${N:+--n "$N"} --seeds "$SEEDS" --out "$OUT" --deadline_s "$DEADLINE" \
  ${EXTRA[@]+"${EXTRA[@]}"}
echo "[eval.sh] results in $OUT"
