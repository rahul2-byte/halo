#!/usr/bin/env python3
"""The code snapshot's hash: one sha256 over every file's relative path and content, in path order.

With --jobs <dir>, the hash also covers the /jobs files a GPU job runs (JOB_MOUNT_FILES, read from that dir and named
"jobs/<file>"), so a file the laptop mounts into the job changes the hash just as a snapshot file does. push_code.sh writes
the hash (with the laptop's hf_jobs dir) to snapshot.sha256; the CPU preflight and the GPU trainer recompute it inside the
job and must get the value the preflight passed.

Files the hub or the download adds on their own are not part of the code: the download's .cache/ folder, the dataset repo's
top-level README.md and .gitattributes, and snapshot.sha256 and snapshot.commit themselves. Stdlib only.

Usage:
  snapshot_hash.py <snapshot dir> [--jobs <jobs dir>] [--expect <sha>]   prints the hash; with --expect, exits 1 unless equal
  snapshot_hash.py --jobs-only <jobs dir>                                prints the hash of the /jobs files alone
"""

import argparse
import hashlib
import pathlib
import sys

IGNORED_TOP = {".cache", "README.md", ".gitattributes", "snapshot.sha256", "snapshot.commit"}
# The /jobs files the trainer and the CPU preflight run (they are sourced, executed or parsed inside the job). The
# test test_snapshot_hash.py pins this list against every /jobs/<file> those scripts reference.
JOB_MOUNT_FILES = (
    "config_check.py",
    "halo_overlay.py",
    "halo_guard_tests.txt",
    "job_bootstrap.sh",
    "pre_gpu.sh",
    "snapshot_hash.py",
    "env_grpo_ng_trainer.sh",
    "preflight_cpu_inner.sh",
    "compile_cache.sh",
    "vllm_serve_job.sh",
)


def _digest(entries: list[tuple[str, pathlib.Path]]) -> str:
    digest = hashlib.sha256()
    for rel, path in sorted(entries, key=lambda e: e[0]):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; the hash needs every file in JOB_MOUNT_FILES")
        digest.update(rel.encode() + b"\0" + hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def snapshot_sha(root: pathlib.Path, jobs_dir: pathlib.Path | None = None) -> str:
    entries = [
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).parts[0] not in IGNORED_TOP
    ]
    if jobs_dir is not None:
        entries += [(f"jobs/{name}", jobs_dir / name) for name in JOB_MOUNT_FILES]
    return _digest(entries)


def jobs_sha(jobs_dir: pathlib.Path) -> str:
    return _digest([(f"jobs/{name}", jobs_dir / name) for name in JOB_MOUNT_FILES])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=pathlib.Path, nargs="?")
    ap.add_argument("--jobs", type=pathlib.Path)
    ap.add_argument("--jobs-only", type=pathlib.Path)
    ap.add_argument("--expect")
    args = ap.parse_args(argv[1:])
    if args.jobs_only is not None:
        print(jobs_sha(args.jobs_only))
        return 0
    if args.root is None:
        ap.error("give a snapshot dir, or --jobs-only <jobs dir>")
    got = snapshot_sha(args.root, args.jobs)
    if args.expect is not None and got != args.expect:
        print(f"SNAPSHOT MISMATCH: the job has {got}; the preflight passed {args.expect}. Refusing before any GPU work.",
              file=sys.stderr)
        return 1
    print(got)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
