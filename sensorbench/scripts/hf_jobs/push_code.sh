#!/usr/bin/env bash
# Snapshot a COMMIT of our code into a PRIVATE HF dataset repo (no GitHub token needed in jobs).
# Usage: [SB_REV=<rev>] [SB_ALLOW_DIRTY=1] push_code.sh      (SB_REV defaults to HEAD)
# The snapshot is built by `git archive` from that commit, so working-tree edits are never shipped. If a shipped file
# differs from the commit (edited, or untracked), the push is refused unless SB_ALLOW_DIRTY=1, which ships the commit
# anyway and names the files it left out. The commit is written to snapshot.commit and printed.
set -euo pipefail
. "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"
# Halo files our speed/logging changes need on top of the image's Halo 1.3.0. Each one ships with the git blob sha of its
# v1.3.0 version ("-" for a new file); the job (halo_overlay.py, run by env_grpo_ng_trainer.sh) aborts unless the image's copy
# hashes to that sha, so these files never land on a different Halo.
HALO_OVERLAY=(
  halo/callbacks/phase_timer_callback.py
  halo/diagnostics/phase_events.py
  halo/diagnostics/phase_timers.py
  halo/diagnostics/micro_batch_shape.py
  halo/diagnostics/diagnostic_guard.py
  halo/trainers/grpo/environmental/step_batch.py
  halo/trainers/grpo/environmental/loss/loss_forward_weights.py
  halo/trainers/grpo/phase_timing.py
  halo/trainers/grpo/rollout/push_parity.py
  halo/trainers/grpo/environmental/rollout_metrics.py
  halo/trainers/grpo/environmental/async_rollouts.py
  halo/trainers/grpo/environmental/prefetch_schedule.py
  halo/trainers/grpo/environmental/trainer.py
  halo/trainers/grpo/online.py
  halo/environments/rollouts/episode_loop.py
  halo/environments/episodes/messages.py
  halo/environments/episodes/truncation_causes.py
  halo/environments/environment_base.py
)
# Everything the snapshot holds. tests/ is the whole tree: the in-image guard's conftests import tests/common and
# tests/gpu/manifest.py. docker/vllm and its two files are used by vllm_env.sh to build the rollout server in-job.
SHIP=(
  sensorbench examples/grpo/environmental/sensorbench examples/sft/sensorbench
  halo/kernels/gated_delta_backward.py
  "${HALO_OVERLAY[@]}"
  tests docker/vllm docker/engine_source_patch.py docker/nccl_pin.py uv.lock
)
COMMIT="$(git rev-parse --verify "${SB_REV:-HEAD}^{commit}")"
PATHS=()
for p in "${SHIP[@]}"; do
  git cat-file -e "$COMMIT:$p" 2>/dev/null || { echo "REFUSED: $p is not in commit ${COMMIT:0:12}" >&2; exit 1; }
  PATHS+=("$p")
done
# Uncommitted edits to shipped files (against HEAD, whichever commit is shipped): they would be left out of the snapshot.
DIRTY="$({ git diff --name-only HEAD -- "${PATHS[@]}"; git ls-files --others --exclude-standard -- "${PATHS[@]}"; } | sort -u)"
if [ -n "$DIRTY" ]; then
  if [ "${SB_ALLOW_DIRTY:-0}" != 1 ]; then
    echo "REFUSED: shipped files have uncommitted changes. Commit them, or set SB_ALLOW_DIRTY=1 to ship commit ${COMMIT:0:12} without them:" >&2
    sed 's/^/  /' <<<"$DIRTY" >&2
    exit 1
  fi
  echo "WARNING: SB_ALLOW_DIRTY=1: shipping commit ${COMMIT:0:12} without these uncommitted edits:" >&2
  sed 's/^/  /' <<<"$DIRTY" >&2
fi

# Guard: a halo/ file that our branch changed in the shipped commit must be in HALO_OVERLAY, or the job silently runs the
# image's v1.3.0 copy against our changed code (f49bb7ed). "Ours" = changed since the fork point with halo/competition;
# upstream maintainers' halo/ commits merged into that branch are not compared. gated_delta_backward.py is the one halo/
# entry shipped by SHIP itself.
COMP_REF="halo/competition"
git rev-parse --verify -q "$COMP_REF^{commit}" >/dev/null || { echo "REFUSED: branch ref $COMP_REF is missing; cannot find our fork point to check the Halo overlay. Create or fetch it; the check is not skipped." >&2; exit 1; }
OVERLAY_BASE="$(git merge-base "$COMMIT" "$COMP_REF")" && [ -n "$OVERLAY_BASE" ] || { echo "REFUSED: no merge-base between commit ${COMMIT:0:12} and $COMP_REF; cannot check the Halo overlay" >&2; exit 1; }
UNSHIPPED_HALO=""
while IFS= read -r f; do
  [ -n "$f" ] || continue
  case " ${HALO_OVERLAY[*]} halo/kernels/gated_delta_backward.py " in *" $f "*) ;; *) UNSHIPPED_HALO+="$f"$'\n' ;; esac
done < <(git diff --name-only "$OVERLAY_BASE" "$COMMIT" -- halo/)
if [ -n "$UNSHIPPED_HALO" ]; then
  echo "REFUSED: these halo/ files changed since fork point ${OVERLAY_BASE:0:12} (on $COMP_REF) in commit ${COMMIT:0:12} but are not in HALO_OVERLAY (push_code.sh), so the job would run the image's v1.3.0 copy. Add them to HALO_OVERLAY or revert them:" >&2
  sed 's/^/  /' <<<"$UNSHIPPED_HALO" >&2
  exit 1
fi

STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
git archive "$COMMIT" -- "${PATHS[@]}" | tar -x -C "$STAGE"
: > "$STAGE/halo_overlay.tsv"
for f in "${HALO_OVERLAY[@]}"; do
  base="$(git rev-parse --verify -q "v1.3.0:$f" || true)"; [ -n "$base" ] || base="-"
  printf '%s\t%s\n' "$f" "$base" >> "$STAGE/halo_overlay.tsv"
done
find "$STAGE" \( -name __pycache__ -o -name .pytest_cache -o -name data -o -name checkpoints -o -name .git -o -name '.env*' \) -prune -exec rm -rf {} +
# The snapshot's hash (snapshot_hash.py): the CPU preflight recomputes it over its download and must match, and the GPU
# launcher refuses a pass for any other hash. Written after hashing, so the files themselves are not in the hash.
SNAP_SHA="$(python3 "$HERE/snapshot_hash.py" "$STAGE" --jobs "$HERE")"   # + the /jobs files the job mounts from this dir
echo "$SNAP_SHA" > "$STAGE/snapshot.sha256"
echo "$COMMIT" > "$STAGE/snapshot.commit"
echo "snapshot_sha=$SNAP_SHA"
echo "commit=$COMMIT"
hf repos create "$CODE_REPO" --repo-type dataset --private --exist-ok >/dev/null
hf upload "$CODE_REPO" "$STAGE" . --repo-type dataset --delete "*" --commit-message "code snapshot ${COMMIT:0:12} $(date -u +%FT%TZ)"
echo "pushed -> $CODE_REPO"
