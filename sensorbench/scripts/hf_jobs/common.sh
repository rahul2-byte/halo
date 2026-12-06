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
  cpu-basic) echo 0.01;; *) echo "unknown flavor '$1': set the *_RATE variable" >&2; return 1;; esac; }
# GPUs per job: the x<N> suffix of a multi-GPU flavor (h200x4 -> 4), else 1 (rtx-pro-6000, h200). Halo's torchrun runs N data-parallel ranks.
flavor_gpus() { case "$1" in *x[0-9]) echo "${1##*x}";; *) echo 1;; esac; }
# Halo trainer image per flavor. Others (a100/l40s/a10g) are untested: pass IMAGE=... explicitly.
flavor_image() { case "$1" in h200|h200x*) echo public.ecr.aws/whitecircle/halo:hopper-1.3.0;;
  rtx-pro-6000) echo public.ecr.aws/whitecircle/halo:blackwell-1.3.0;;
  *) echo "no trainer image known for flavor '$1': set IMAGE=..." >&2; return 1;; esac; }
# Attention for the trainer: FA4 (auto) does not run on rtx-pro-6000, so force sdpa there. ATTN=<x> overrides, ATTN=auto keeps the yaml/auto pick.
flavor_attn() { local a="${ATTN:-}"; if [ -z "$a" ]; then case "$1" in rtx-pro-6000) a=sdpa;; *) a=auto;; esac; fi; [ "$a" = auto ] || echo "$a"; }

# Job bookkeeping shared by the launchers. RUNS (the runs folder) must be set by the caller.
# register_job <job id> <what> <flavor> <$/h> <timeout minutes> <log, relative to the repo>: one entry in runs/jobs.json.
register_job() {
  python3 - "$RUNS/jobs.json" "$1" "$2" "$3" "$5" "$4" "$6" <<'PYEOF'
import sys,json,datetime,os
p,jid,what,flv,tmo,rate,log=sys.argv[1:]
try: d=json.load(open(p))
except Exception: d=[]
d.append(dict(job_id=jid,what=what,task=os.environ.get("TASK_ID","G1"),flavor=flv,timeout_min=int(tmo),cost_cap_usd=round(int(tmo)/60*float(rate),2),
  started_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),log=log))
json.dump(d,open(p,"w"),indent=1)
PYEOF
}
# job_stage <job id>: the job's stage string, or ERR when hf cannot inspect it. job_terminal <stage>: 0 once it has ended.
job_stage() {
  hf jobs inspect "$1" --json 2>/dev/null | python3 -c '
import sys,json
d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d
s=d.get("status",{}); print((s.get("stage") if isinstance(s,dict) else s) or "UNKNOWN")' 2>/dev/null || echo ERR
}
job_terminal() { case "$1" in COMPLETED|ERROR|CANCELED|CANCELLED|DELETED|TIMEOUT|FAILED) return 0;; *) return 1;; esac; }
# current_snapshot_sha: the code snapshot's hash as CODE_REPO holds it now (snapshot.sha256, written by push_code.sh).
# Prints nothing when it cannot be read; the caller's gate then refuses.
current_snapshot_sha() {
  local d; d="$(mktemp -d)"
  if hf download "$CODE_REPO" snapshot.sha256 --repo-type dataset --local-dir "$d" >/dev/null 2>&1; then tr -d '\n' < "$d/snapshot.sha256"; fi
  rm -rf "$d"
}
