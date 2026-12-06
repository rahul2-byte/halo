#!/usr/bin/env bash
# Snapshot our code into a PRIVATE HF dataset repo (no GitHub token needed in jobs).
set -euo pipefail
. "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
for d in sensorbench examples/grpo/environmental/sensorbench examples/sft/sensorbench; do
  [ -d "$d" ] && mkdir -p "$STAGE/$d" && cp -r "$d/." "$STAGE/$d/"
done
# Halo's torch gated backward module: the only Halo file a job takes (patch_torch_gated_backward.py applies it).
mkdir -p "$STAGE/halo/kernels" && cp halo/kernels/gated_delta_backward.py "$STAGE/halo/kernels/"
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
  halo/trainers/grpo/phase_timing.py
  halo/environments/rollouts/episode_loop.py
  halo/environments/episodes/messages.py
)
: > "$STAGE/halo_overlay.tsv"
for f in "${HALO_OVERLAY[@]}"; do
  mkdir -p "$STAGE/$(dirname "$f")" && cp "$f" "$STAGE/$f"
  base="$(git rev-parse --verify -q "v1.3.0:$f" || true)"; [ -n "$base" ] || base="-"
  printf '%s\t%s\n' "$f" "$base" >> "$STAGE/halo_overlay.tsv"
done
# The tests the in-image guard runs (env_grpo_ng_trainer.sh, list in halo_guard_tests.txt): the whole tests tree,
# since its conftests import tests/common and tests/gpu/manifest.py.
mkdir -p "$STAGE/tests" && cp -r tests/. "$STAGE/tests/"
# Halo's vLLM-server build files (not in the trainer image): used by vllm_env.sh to build the rollout server in-job.
mkdir -p "$STAGE/docker" && cp -r docker/vllm "$STAGE/docker/" && cp docker/engine_source_patch.py docker/nccl_pin.py "$STAGE/docker/" && cp uv.lock "$STAGE/"
find "$STAGE" \( -name __pycache__ -o -name .pytest_cache -o -name data -o -name checkpoints -o -name .git -o -name '.env*' \) -prune -exec rm -rf {} +
# The snapshot's hash (snapshot_hash.py): the CPU preflight recomputes it over its download and must match, and the GPU
# launcher refuses a pass for any other hash. Written after hashing, so the file itself is not in the hash.
SNAP_SHA="$(python3 "$HERE/snapshot_hash.py" "$STAGE" --jobs "$HERE")"   # + the /jobs files the job mounts from this dir
echo "$SNAP_SHA" > "$STAGE/snapshot.sha256"
echo "snapshot_sha=$SNAP_SHA"
hf repos create "$CODE_REPO" --repo-type dataset --private --exist-ok >/dev/null
hf upload "$CODE_REPO" "$STAGE" . --repo-type dataset --delete "*" --commit-message "code snapshot $(date -u +%FT%TZ)"
echo "pushed -> $CODE_REPO"
