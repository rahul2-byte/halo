#!/usr/bin/env bash
# Fail when vLLM's startup log reports a LoRA module it did not load (unsupported, unmatched, skipped, or an error
# that names LoRA). usage: check_vllm_lora.sh <vllm.log>. Exit 0 = no such line; exit 1 = lines printed.
# Limit: matches vLLM's wording only; it cannot prove the adapter weights changed the output.
set -u
LOG="${1:?usage: check_vllm_lora.sh <vllm.log>}"
[ -f "$LOG" ] || { echo "[lora-check] no vLLM log at $LOG" >&2; exit 1; }
BAD="$(grep -i 'lora' "$LOG" | grep -i -E 'unsupported|not supported|unmatched|no matching|not found|skip|fail|error' || true)"
if [ -n "$BAD" ]; then
  echo "[lora-check] vLLM log reports LoRA modules it did not load:"
  echo "$BAD" | head -20
  exit 1
fi
echo "[lora-check] no unmatched or unsupported LoRA lines in $LOG"
