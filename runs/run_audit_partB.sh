#!/usr/bin/env bash
# Part B of the answer-key audit (part A: /home/zeek/Project/slop/white/runs/run_audit.sh).
# Audits the real-data sets that part A did not cover, with the same teacher settings:
#   eval_real_extra = items 101-200 of data/items/items_eval_real.tar (cap $0.90)
#   heldout_real    = data/real/built/heldout_real.jsonl, 60 items (cap $0.60)
# Sets are built by sensorbench/scripts/build_audit_items.py (data/audit/sets.json).
#
#   bash runs/run_audit_partB.sh launch eval_real_extra   # systemd-run --user --collect --unit=audit_eval_real_extra
#   bash runs/run_audit_partB.sh launch heldout_real
#   bash runs/run_audit_partB.sh run <set> <cap_usd>      # the actual teacher_traces run (used by launch)
#   bash runs/run_audit_partB.sh report                   # regenerate data/audit/report.md
# Logs: /home/zeek/Project/slop/white/runs/audit_<set>.log. API keys come from .env, never printed.
set -euo pipefail

WHITE=/home/zeek/Project/slop/white
HP=$WHITE/halo-private
UV=/home/zeek/.local/bin/uv
LOGDIR=$WHITE/runs
cd "$HP"

set -a; . "$HP/.env"; set +a
export PATH="/home/zeek/.local/bin:$PATH"

DEPS="pandas==2.3.3,numpy==2.4.6,openai,scipy==1.17.0,statsmodels==0.14.6,scikit-learn==1.8.0"
py() { "$UV" run --no-project --python 3.12 --with "$DEPS" python "$@"; }

MODEL=deepseek-ai/DeepSeek-V4-Pro-0813   # llm_models.py PRICES: ($1.32, $3.96, $0.04) per 1M tok
CONC=6

run_set() {
  local set="$1" cap="$2"
  local s
  s=$(py -c 'import json; s=json.load(open("data/audit/sets.json"))["sets"]["'"$set"'"]; print("{}|{}|{}".format(s["items"], s["data_root"], s["n"]))')
  local items root n
  IFS='|' read -r items root n <<< "$s"
  echo "[audit-B] === set=$set items=$n cap=\$$cap data_root=$root ==="
  py sensorbench/scripts/teacher_traces.py \
    --items "$items" --data-root "$root" --n "$n" \
    --paths 1 --provider nebius --model "$MODEL" --fallback baseten \
    --max-turns 16 --stateful_sandbox --sci_libs --prompt_variant efficient_libs \
    --turn_reminder --final_answer_on_limit \
    --max-usd "$cap" --concurrency "$CONC" --max-requests $((60 * n)) \
    --out "data/audit/${set}_out" >> "$LOGDIR/audit_${set}.log" 2>&1
  echo "[audit-B] set=$set done (log: $LOGDIR/audit_${set}.log)"
}

case "${1:-}" in
  launch)
    set="$2"; cap="$3"
    systemd-run --user --collect --unit="audit_$set" \
      bash "$HP/runs/run_audit_partB.sh" run "$set" "$cap"
    echo "[audit-B] launched unit audit_$set (cap \$$cap); watch: systemctl --user status audit_$set"
    ;;
  run)
    run_set "$2" "$3"
    ;;
  report)
    py -m sensorbench.scripts.audit_report --audit-dir data/audit --out data/audit/report.md
    echo "[audit-B] report: $HP/data/audit/report.md"
    ;;
  *)
    echo "usage: $0 launch <set> <cap_usd> | run <set> <cap_usd> | report" >&2
    exit 2
    ;;
esac
