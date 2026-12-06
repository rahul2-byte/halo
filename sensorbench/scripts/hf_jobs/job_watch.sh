# Sourced by env_grpo_ng.sh after common.sh. The watch's helpers: what counts as a trainer fault, and cancels that are
# verified. Every function here is safe under set -euo pipefail.

strip_ansi() { sed 's/\x1b\[[0-9;?]*[A-Za-z]//g'; }

# trainer_fatal_line <log>: the first line that is a fault of the trainer process, or nothing. Two kinds count: a torchrun
# rank line ("[rank0]: ... Traceback/Error") and a driver traceback with no prefix. Ray prefixes every line of an
# EnvironmentActor, and sandbox PythonRunFailed output is the model's own failure, so both are excluded.
trainer_fatal_line() {
  strip_ansi < "$1" | grep -Ev 'EnvironmentActor|PythonRunFailed|\(pid=' \
    | grep -E '^(\[rank[0-9]+\]: .*(Traceback|Error)|Traceback \(most recent call last\))' | head -n 1 || true
}

# count_phase <log>: how many PHASE timing lines the trainer has written so far.
count_phase() { strip_ansi < "$1" | grep -c ' PHASE step=' || true; }

# cancel_verified <job id>: cancel, then poll until the job reads a terminal stage. Up to 3 cancels; each gets
# CANCEL_POLLS polls, CANCEL_WAIT_S apart. Returns 1 and prints UNVERIFIED CANCEL when no terminal stage is seen.
# Output is captured with $(...), never redirected on the hf call: hf is a shell function, and a redirect on a function call
# stays in force while a signal trap runs, so a trap message would land in the redirect target instead of the console.
cancel_verified() {
  local id="$1" try n s="" out
  for try in 1 2 3; do
    out="$(hf jobs cancel "$id" 2>&1)" || echo "cancel attempt $try: hf jobs cancel failed for $id: ${out:0:200}" >&2
    for n in $(seq 1 "${CANCEL_POLLS:-6}"); do
      s="$(job_stage "$id")"
      case "$s" in CANCELED|CANCELLED|COMPLETED|ERROR|FAILED|TIMEOUT|DELETED)
        echo "cancel verified: $id stage=$s (attempt $try)"; return 0;;
      esac
      sleep "${CANCEL_WAIT_S:-10}"
    done
  done
  echo "UNVERIFIED CANCEL: job $id still reads '$s' after 3 cancels. Check hf jobs ps and cancel it by hand." >&2
  return 1
}
