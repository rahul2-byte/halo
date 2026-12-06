# Sourced by env_grpo_ng_trainer.sh (the GPU trainer job) and by preflight_cpu_inner.sh (the CPU preflight job): every step
# before the first GPU step, in the same order, so a pass of the preflight means the trainer's pre-GPU path passes too.
# Runs inside the job at /workspace (after job_bootstrap.sh). Args: <config> <rollout_server_url> [halo args...]
# Set -e and the job's env apply: a failing step stops the job before any GPU work.
CFG="${1:?config}"; SERVER_URL="${2:?rollout_server_url}"; shift 2
DATA=/workspace/data/sensorbench
# First step, before any download or GPU work: the snapshot this job downloaded (/workspace/sb) and the /jobs files it
# mounted must hash to the value the CPU preflight passed (EXPECT_SNAPSHOT_SHA, set by env_grpo_ng.sh from the pass record).
python3 /jobs/snapshot_hash.py /workspace/sb --jobs /jobs --expect "${EXPECT_SNAPSHOT_SHA:?set by the launcher from the preflight pass}" >/dev/null
echo "snapshot and /jobs files match the preflight pass"

mkdir -p "$DATA"
hf download "${DATA_REPO:?}" --repo-type dataset --local-dir "$DATA" >/dev/null
tar -xf "$DATA/files.tar" -C "$DATA"

bash /workspace/sensorbench/scripts/hf_jobs/install_sci_libs.sh "$(command -v python3)"   # sandbox libs in the job's env
cd /workspace
# Our Halo files over the image's v1.3.0, sha-checked: aborts (nothing copied) if the image's Halo is any other version.
# Runs before the config check, so the check and the trainer both import our code.
# Manifest paths are repo-relative (halo/...): the image root is /workspace, the snapshot root is /workspace/sb.
python3 /jobs/halo_overlay.py --manifest /workspace/sb/halo_overlay.tsv --image-root /workspace --source-root /workspace/sb
# In-image guard, before any GPU work: the CPU tests the guard list names, run on the overlaid code. Any failure stops
# the job here (set -e). The shipped tests/ tree overlays the image's, so the tests and their conftests are ours.
mkdir -p /workspace/tests && cp -r /workspace/sb/tests/. /workspace/tests/
mapfile -t GUARD_TESTS < <(grep -v '^#' /jobs/halo_guard_tests.txt | grep -v '^$')
echo "in-image guard: ${#GUARD_TESTS[@]} test files"
timeout 300 python3 -m pytest -q -p no:cacheprovider "${GUARD_TESTS[@]}"
echo "in-image guard passed"
# The same parse and refusals the trainer applies, against the live job env (set -e: a failure stops here, before the
# vLLM wait and training). It re-downloads the data, so the lock-down below comes after it.
python3 /jobs/config_check.py "$CFG" --rollout_server_url="$SERVER_URL" "$@"
echo "config check passed"

# The uidjail sandbox user must not read answers or CSVs: lock the data after the check has re-fetched it.
chown -R root:root "$DATA"; chmod -R go-rwx "$DATA"
