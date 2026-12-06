#!/usr/bin/env bash
# Restart an env-GRPO run from its last good checkpoint by the merge path (no Halo resume).
#   restart.sh <run-tag> <hub-adapter-repo>@<40-hex commit> <base-model> [extra args, e.g. --already-trained ids.json]
# Writes the run yaml (sensorbench/.. examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-<tag>.yaml) in place
# after the stability gate passes. Needs the hf CLI python (huggingface_hub) and uvx with modal==1.7.0 cached.
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "usage: restart.sh <run-tag> <hub-adapter-repo>@<commit> <base-model> [extra args]" >&2
  exit 2
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${RESTART_PY:-$HOME/.hf-cli/venv/bin/python}"
TAG="$1"; ADAPTER="$2"; BASE="$3"; shift 3
exec "$PY" "$HERE/restart_from_checkpoint.py" --tag "$TAG" --adapter "$ADAPTER" --base "$BASE" "$@"
