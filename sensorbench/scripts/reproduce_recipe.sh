#!/usr/bin/env bash
# Reproduces the SensorBench final model chain (see competition/RECIPE.md for the record behind each step).
#
#   Qwen3.5-4B -> SFT v3 -> WiSE-FT 0.75 (wise075) -> RL c1 -> merge (rl-c1-merged)
#   -> c2 step-10 adapter merged (rl-c1-merged-r10) -> RL c3 pilot (9 steps) -> merge (rl-c3-pilot-merged)
#   -> WiSE-FT 0.4 over base (blend-s040, the FINAL MODEL)
#
# WARNING: every training step launches a paid HF job or a Modal job. Nothing runs without --yes.
# Usage:  bash sensorbench/scripts/reproduce_recipe.sh            # prints the plan and exits
#         bash sensorbench/scripts/reproduce_recipe.sh --yes      # runs all steps in order
#         bash sensorbench/scripts/reproduce_recipe.sh --yes --from <step>   # resume at a step name
# Steps: sft_v3, merge_wise075, rl_c1, merge_rl_c1, restart_c2b, rl_c3_pilot, merge_rl_c3, blend_s040
#
# Each step is a function. A step that fails stops the chain (set -e). Costs in RECIPE.md are the recorded ones.
set -euo pipefail

ROOT=/home/zeek/Project/slop/white
HP="$ROOT/halo-private"
MODAL="uvx --offline --from modal==1.7.0 modal"
STEPS=(sft_v3 merge_wise075 rl_c1 merge_rl_c1 restart_c2b rl_c3_pilot merge_rl_c3 blend_s040)

usage() {
  cat <<'EOF'
Plan (nothing runs without --yes):
  1 sft_v3         HF job, h200x4, ~40 min cap (~$13 cap, ~$6.2 recorded)
  2 merge_wise075  Modal CPU, ~$0.08
  3 rl_c1          HF jobs, 2 x rtx-pro-6000, cap $9.26 (~$8.96 recorded)
  4 merge_rl_c1    Modal CPU, ~$0.10
  5 restart_c2b    Modal CPU (fp32 merge of the c2 step-10 adapter), ~$0.02
  6 rl_c3_pilot    HF jobs, 2 x rtx-pro-6000, cap $3 (~$1.86 recorded)
  7 merge_rl_c3    Modal CPU, ~$0.10
  8 blend_s040     Modal CPU, ~$0.07
EOF
}

load_env() {
  # Secrets stay in the environment only. Never echo them.
  cd "$HP"
  set -a
  . ./.env >/dev/null
  set +a
}

# 1. SFT v3: LoRA r64/a128 on the 4,266-row teacher mix, 3 epochs, seed 42 (yaml). Output: rahulsingh22/sensorbench-q35-sft-v3.
# Input traces path is inferred (see RECIPE.md step 1). Dry-run first if unsure: DRY_RUN=1 is honoured by sft_job.sh.
sft_v3() {
  load_env
  FLAVOR=h200x4 HALO_TORCH_GATED_BACKWARD=1 TIMEOUT_MIN=40 \
    TRACES="$HP/data/final_mix/q35/sft_final_t16_q35v3.jsonl" \
    bash sensorbench/scripts/hf_jobs/sft_job.sh \
    examples/sft/sensorbench/qwen3.5-4b-sensorbench-sft.yaml \
    --hub_model_id=rahulsingh22/sensorbench-q35-sft-v3
}

# 2. WiSE-FT 0.75 of SFT v3 over Qwen3.5-4B. Output: rahulsingh22/sensorbench-q35-sft-v3-wise075.
# merge_modal.py lives in the lab repo runs/ folder, not in halo-private (copy it into the fork first).
merge_wise075() {
  load_env
  cd "$ROOT"
  $MODAL run runs/q35_sft_v3_merged/merge_modal.py \
    --mult 0.75 --out-repo rahulsingh22/sensorbench-q35-sft-v3-wise075
}

# 3. RL cycle 1: 60 steps from wise075, LR 5e-6, seed 42, data rahulsingh22/sensorbench-q35-rl-c1.
# TAG and STEP_S_EST are inferred (RECIPE.md step 3). CAP_USD is the recorded trainer cap.
rl_c1() {
  load_env
  systemd-run --user --collect --unit sb-q35_rl_c1 --setenv=PATH="$PATH" bash -c \
    "cd $HP && set -a && . ./.env && set +a && \
     TAG=q35_rl_c1 DATA_REPO=rahulsingh22/sensorbench-q35-rl-c1 CAP_USD=9.26 STEP_S_EST=94 \
     TRAINER_FLAVOR=rtx-pro-6000 VLLM_FLAVOR=rtx-pro-6000 \
     bash sensorbench/scripts/hf_jobs/env_grpo_ng.sh examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c1.yaml"
}

# 4. Merge RL c1 (step 60 adapter) into wise075. Output: rahulsingh22/sensorbench-q35-rl-c1-merged.
merge_rl_c1() {
  load_env
  cd "$ROOT"
  $MODAL run runs/rl_c1_merged/merge_modal.py
}

# 5. Start model #2: the RL c2 step-10 adapter (revision 2624fe171e5...) merged into rl-c1-merged, plus the
# remaining-data repo. Output: rahulsingh22/sensorbench-q35-rl-c1-merged-r10. Rewrites the c2b yaml in place.
# Needs the c2 run's step-10 adapter on the hub (its launch is not recorded; see RECIPE.md step 4).
restart_c2b() {
  load_env
  bash sensorbench/scripts/restart.sh c2b \
    "rahulsingh22/sensorbench-q35-rl-c2@2624fe171e540a7d9e16efd55ae59fcdc6ac4a65" \
    rahulsingh22/sensorbench-q35-rl-c1-merged
}

# 6. RL c3 pilot: 9 steps from r10, LR 1e-5, seed 42, data rahulsingh22/sensorbench-q35-rl-c3.
# Run this on the commit recorded for the final model (best reconstruction a0bfbc29, see RECIPE.md step 6).
rl_c3_pilot() {
  load_env
  bash sensorbench/scripts/hf_jobs/push_code.sh
  bash sensorbench/scripts/hf_jobs/preflight_cpu.sh \
    examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c3-pilot.yaml
  systemd-run --user --collect --unit sb-q35_rl_c3_pilot --setenv=PATH="$PATH" bash -c \
    "cd $HP && set -a && . ./.env && set +a && \
     TAG=q35_rl_c3_pilot DATA_REPO=rahulsingh22/sensorbench-q35-rl-c3 CAP_USD=3 STEP_S_EST=110 \
     TRAINER_MIN=30 VLLM_MIN=33 TRAINER_FLAVOR=rtx-pro-6000 VLLM_FLAVOR=rtx-pro-6000 \
     bash sensorbench/scripts/hf_jobs/env_grpo_ng.sh examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c3-pilot.yaml"
}

# 7. Merge the c3 pilot adapter onto rl-c1-merged-r10. Output: rahulsingh22/sensorbench-q35-rl-c3-pilot-merged.
merge_rl_c3() {
  load_env
  cd "$ROOT"
  $MODAL run runs/q35_sft_v3_merged/merge_modal.py \
    --base-repo rahulsingh22/sensorbench-q35-rl-c1-merged-r10 \
    --adapter-repo rahulsingh22/sensorbench-q35-rl-c3-pilot \
    --out-repo rahulsingh22/sensorbench-q35-rl-c3-pilot-merged
}

# 8. WiSE-FT blend over Qwen3.5-4B: factors 0.4 / 0.6 / 0.8. The s040 repo is the FINAL MODEL.
# Output: rahulsingh22/sensorbench-q35-blend-s040 (plus s060 and s080).
blend_s040() {
  load_env
  $MODAL run sensorbench/scripts/modal/blend_app.py
}

run_chain() {
  local start="$1" go=0 s
  for s in "${STEPS[@]}"; do
    [ "$s" = "$start" ] && go=1
    if [ "$go" = 1 ]; then
      echo "== step: $s ($(date -u +%FT%TZ))"
      "$s"
    fi
  done
}

main() {
  local yes=0 from="sft_v3" arg
  while [ $# -gt 0 ]; do
    arg="$1"; shift
    case "$arg" in
      --yes) yes=1 ;;
      --from) from="${1:?step name}"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "unknown argument: $arg" >&2; usage; exit 2 ;;
    esac
  done
  if [ "$yes" != 1 ]; then
    usage
    echo
    echo "Refusing to run: pass --yes to launch the paid chain (starting at $from)."
    exit 2
  fi
  local ok=0 s
  for s in "${STEPS[@]}"; do [ "$s" = "$from" ] && ok=1; done
  [ "$ok" = 1 ] || { echo "unknown step: $from" >&2; exit 2; }
  run_chain "$from"
}

main "$@"
