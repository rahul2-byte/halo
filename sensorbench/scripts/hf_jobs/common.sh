# Sourced by the other scripts (run from anywhere). Loads HF_TOKEN from halo-private/.env, never prints it.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
set -a; . "$REPO_ROOT/.env"; set +a
export IMAGE="${IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
# The token's own account (whoami) is rahulsingh22; rahul2-byte is not writable with it. Override with SB_NS.
export SB_NS="${SB_NS:-rahulsingh22}"
export CODE_REPO="${CODE_REPO:-$SB_NS/sensorbench-code}"
hf() { uvx --from "huggingface_hub>=1.8.0" hf "$@"; }
