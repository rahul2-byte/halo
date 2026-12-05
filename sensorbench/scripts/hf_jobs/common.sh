# Sourced by the other scripts (run from anywhere). Loads HF_TOKEN from halo-private/.env, never prints it.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
set -a; . "$REPO_ROOT/.env"; set +a
IMAGE_OVERRIDE="${IMAGE:-}"   # explicit IMAGE=... wins over the per-flavor pick (flavor_image)
export IMAGE="${IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
# The token's own account (whoami) is rahulsingh22; rahul2-byte is not writable with it. Override with SB_NS.
export SB_NS="${SB_NS:-rahulsingh22}"
export CODE_REPO="${CODE_REPO:-$SB_NS/sensorbench-code}"
hf() { uvx --from "huggingface_hub>=1.8.0" hf "$@"; }
# Refuse a launch whose max cost (USD) could push HF Jobs past 80% of its credit (sensorbench/spend_guard.py).
spend_guard_check() { PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m sensorbench.spend_guard check "HF Jobs" "$1"; }

# Per-flavor knobs ($/h from `hf jobs hardware`). Every job picks its own flavor, rate, image and attention.
flavor_rate() { case "$1" in h200) echo 5;; h200x2) echo 10;; h200x4) echo 20;; rtx-pro-6000) echo 2.75;; a100-large) echo 2.5;; l40sx1) echo 1.8;; a10g-large) echo 1.5;;
  cpu-basic) echo 0;; *) echo "unknown flavor '$1': set the *_RATE variable" >&2; return 1;; esac; }
# GPUs per job: the x<N> suffix of a multi-GPU flavor (h200x4 -> 4), else 1 (rtx-pro-6000, h200). Halo's torchrun runs N data-parallel ranks.
flavor_gpus() { case "$1" in *x[0-9]) echo "${1##*x}";; *) echo 1;; esac; }
# Halo trainer image per flavor. Others (a100/l40s/a10g) are untested: pass IMAGE=... explicitly.
flavor_image() { case "$1" in h200|h200x*) echo public.ecr.aws/whitecircle/halo:hopper-1.3.0;;
  rtx-pro-6000) echo public.ecr.aws/whitecircle/halo:blackwell-1.3.0;;
  *) echo "no trainer image known for flavor '$1': set IMAGE=..." >&2; return 1;; esac; }
# Attention for the trainer: FA4 (auto) does not run on rtx-pro-6000, so force sdpa there. ATTN=<x> overrides, ATTN=auto keeps the yaml/auto pick.
flavor_attn() { local a="${ATTN:-}"; if [ -z "$a" ]; then case "$1" in rtx-pro-6000) a=sdpa;; *) a=auto;; esac; fi; [ "$a" = auto ] || echo "$a"; }
