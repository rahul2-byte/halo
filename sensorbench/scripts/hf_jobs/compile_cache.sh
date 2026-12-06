#!/usr/bin/env bash
# Compile-cache warm start for HF Jobs. Triton, TorchInductor and vLLM compile caches travel as one tarball per
# (role, GPU flavor, model architecture, image digest) in a PRIVATE HF dataset repo.
# Usage: compile_cache.sh env | restore | save
#   env      print export lines for this role (eval "$(compile_cache.sh env)" in the job shell)
#   restore  at job start, before the first compile; a miss is a no-op
#   save     after step 1, once the caches are warm; a failure is a warning
# Never blocks the job: restore and save exit 0 on every failure (a warning on stderr).
# Env: IMAGE (digest-pinned ref, required), GPU_FLAVOR, MODEL_ARCH, COMPILE_ROLE (trainer|vllm),
#      CACHE_REPO (default ${SB_NS:-rahulsingh22}/sb-compile-cache), COMPILE_CACHE_BASE (default /workspace/cache),
#      CACHE_MAX_MB (save skipped above this, default 3072), CACHE_TIMEOUT_S (per hf call, default 300), HF_BIN (default hf).
# A vLLM role never sets TRITON_CACHE_DIR: community reports say it broke vLLM's AOT cubin restore.
set -uo pipefail

warn() { echo "compile cache: WARNING $*" >&2; }
BASE="${COMPILE_CACHE_BASE:-/workspace/cache}"
HF="${HF_BIN:-hf}"
TMO="${CACHE_TIMEOUT_S:-300}"
ROLE="${COMPILE_ROLE:-trainer}"

# Dirs per role, relative to BASE. Trainer: Triton + Inductor. vLLM: Inductor + vLLM root + FlashInfer (no Triton dir:
# vLLM's own AOT cache is the vLLM role's; a Triton dir beside it broke the AOT cubin restore).
role_dirs() {
  case "$ROLE" in
    trainer) echo "triton inductor" ;;
    vllm) echo "inductor vllm flashinfer" ;;
    *) return 1 ;;
  esac
}

# key_for: role__flavor__arch__digest. Each part must be a plain token, so it cannot escape the repo path.
key_for() {
  local digest="${IMAGE#*@sha256:}" part
  for part in "$ROLE" "${GPU_FLAVOR:-}" "${MODEL_ARCH:-}"; do
    [[ "$part" =~ ^[a-z0-9._-]+$ ]] || { warn "bad key part '$part'"; return 1; }
  done
  [[ "$IMAGE" == *@sha256:* && "$digest" =~ ^[0-9a-f]{64}$ ]] || { warn "IMAGE is not digest-pinned: '$IMAGE'"; return 1; }
  echo "${ROLE}__${GPU_FLAVOR}__${MODEL_ARCH}__${digest}"
}

cmd_env() {
  local dirs; dirs="$(role_dirs)" || { warn "unknown COMPILE_ROLE '$ROLE'"; return 1; }
  echo "export TORCHINDUCTOR_CACHE_DIR=$BASE/inductor"
  if [ "$ROLE" = trainer ]; then
    echo "export TRITON_CACHE_DIR=$BASE/triton"
  else
    echo "export VLLM_CACHE_ROOT=$BASE/vllm"
    echo "export FLASHINFER_WORKSPACE_BASE=$BASE/flashinfer"
  fi
  mkdir -p "$BASE" 2>/dev/null || true
}

cmd_restore() {
  local key remote tmp
  key="$(key_for)" || return 0
  remote="caches/$key.tar.gz"
  tmp="$(mktemp -d)" || { warn "mktemp failed"; return 0; }
  if ! timeout -k 5 "$TMO" "$HF" download "$CACHE_REPO" "$remote" --repo-type dataset --local-dir "$tmp" >/dev/null 2>&1; then
    echo "compile cache: miss $key"
    rm -rf "$tmp"; return 0
  fi
  local archive="$tmp/$remote" member
  if [ ! -f "$archive" ]; then warn "download produced no file for $key"; rm -rf "$tmp"; return 0; fi
  # Refuse absolute or parent-relative members: the archive may only fill BASE.
  while IFS= read -r member; do
    case "$member" in /*|../*|*/../*|..) warn "refused unsafe member '$member' in $key"; rm -rf "$tmp"; return 0 ;; esac
  done < <(tar -tzf "$archive" 2>/dev/null) || { warn "cannot list $key"; rm -rf "$tmp"; return 0; }
  mkdir -p "$BASE"
  if tar -xzf "$archive" -C "$BASE" 2>/dev/null; then
    echo "compile cache: restored $key"
  else
    warn "extract failed for $key (job continues with cold caches)"
  fi
  rm -rf "$tmp"
  return 0
}

cmd_save() {
  local key remote tmp dirs present=() size_mb d
  key="$(key_for)" || return 0
  remote="caches/$key.tar.gz"
  dirs="$(role_dirs)" || { warn "unknown COMPILE_ROLE '$ROLE'"; return 0; }
  for d in $dirs; do [ -d "$BASE/$d" ] && present+=("$d"); done
  if [ "${#present[@]}" -eq 0 ]; then warn "no cache dirs under $BASE to save"; return 0; fi
  size_mb="$(du -sm "${present[@]/#/$BASE/}" 2>/dev/null | awk '{s+=$1} END {print s+0}')"
  if [ "${size_mb:-0}" -gt "${CACHE_MAX_MB:-3072}" ]; then warn "cache ${size_mb} MB above CACHE_MAX_MB, not saved"; return 0; fi
  tmp="$(mktemp -d)" || { warn "mktemp failed"; return 0; }
  if ! tar -czf "$tmp/$key.tar.gz" -C "$BASE" "${present[@]}" 2>/dev/null; then
    warn "tar failed for $key"; rm -rf "$tmp"; return 0
  fi
  # The private store repo is created on first save; a repo that exists already is not an error.
  timeout -k 5 "$TMO" "$HF" repos create "$CACHE_REPO" --repo-type dataset --private --exist-ok >/dev/null 2>&1 || true
  if timeout -k 5 "$TMO" "$HF" upload "$CACHE_REPO" "$tmp/$key.tar.gz" "$remote" --repo-type dataset --private >/dev/null 2>&1; then
    echo "compile cache: saved $key (${size_mb} MB)"
  else
    warn "upload failed for $key (job continues)"
  fi
  rm -rf "$tmp"
  return 0
}

: "${CACHE_REPO:=${SB_NS:-rahulsingh22}/sb-compile-cache}"
case "${1:-}" in
  env) cmd_env ;;
  restore) cmd_restore ;;
  save) cmd_save ;;
  *) echo "usage: compile_cache.sh env|restore|save" >&2; exit 2 ;;
esac
exit 0
