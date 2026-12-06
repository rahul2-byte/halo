# Sourced by env_grpo_ng.sh after common.sh. The watch's helpers: what counts as a trainer fault, and cancels that are
# sent together and verified. Every function here is safe under set -euo pipefail. Every hf call is bounded by hf()'s
# timeout (common.sh), so a hung call is an ERR, never a freeze.

strip_ansi() { sed 's/\x1b\[[0-9;?]*[A-Za-z]//g'; }

# trainer_fatal_line <log>: the first line that is a fault of the trainer process, or nothing. Kinds: a torchrun rank line
# ("[rank0]: ... Traceback/Error"), a driver traceback with no prefix, and the fast-path markers torchrun and the NCCL
# watchdog print when a rank dies without a traceback (ChildFailedError, Watchdog caught). Ray prefixes every line of an
# EnvironmentActor, and sandbox PythonRunFailed output is the model's own failure, so both are excluded first.
trainer_fatal_line() {
  strip_ansi < "$1" | grep -Ev 'EnvironmentActor|PythonRunFailed|\(pid=' \
    | grep -E '^(\[rank[0-9]+\]: .*(Traceback|Error)|Traceback \(most recent call last\)|.*\b(ChildFailedError|Watchdog caught)\b)' \
    | head -n 1 || true
}

# count_phase <log>: how many PHASE timing lines the trainer has written so far.
count_phase() { strip_ansi < "$1" | grep -c ' PHASE step=' || true; }

# cancel_jobs_verified <job id>...: send every cancel first, then poll all of them together, so one slow job does not
# delay the other's cancel. A round is one cancel per pending job plus CANCEL_POLLS polls CANCEL_WAIT_S apart; up to 3
# rounds. Returns 0 only when every job reads a terminal stage; otherwise prints UNVERIFIED CANCEL per job still open.
# A cancel call is bounded at CANCEL_TIMEOUT (30 s) by its own hf timeout.
cancel_jobs_verified() {
  local try n id s still pending=()
  for id in "$@"; do [ -n "$id" ] && pending+=("$id"); done
  for try in 1 2 3; do
    [ "${#pending[@]}" -gt 0 ] || return 0
    for id in "${pending[@]}"; do
      HF_TIMEOUT="${CANCEL_TIMEOUT:-30}" hf jobs cancel "$id" >/dev/null 2>&1 \
        || echo "cancel round $try: hf jobs cancel failed or timed out for $id" >&2
    done
    for n in $(seq 1 "${CANCEL_POLLS:-6}"); do
      still=()
      for id in "${pending[@]}"; do
        s="$(job_stage "$id")"
        case "$s" in
          CANCELED|CANCELLED|COMPLETED|ERROR|FAILED|TIMEOUT|DELETED) echo "cancel verified: $id stage=$s (round $try)" ;;
          *) still+=("$id") ;;
        esac
      done
      pending=("${still[@]}")
      [ "${#pending[@]}" -gt 0 ] || break
      sleep "${CANCEL_WAIT_S:-10}"
    done
  done
  for id in "${pending[@]}"; do
    echo "UNVERIFIED CANCEL: job $id still not terminal after 3 cancel rounds. Check hf jobs ps and cancel it by hand." >&2
  done
  [ "${#pending[@]}" -eq 0 ]
}

# cancel_verified <job id>: the single-job form.
cancel_verified() { cancel_jobs_verified "$1"; }
