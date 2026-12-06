#!/usr/bin/env python3
"""The GPU launch gate: a launch needs a CPU preflight pass for the code snapshot it would run, for the same config.

The pass record (runs/preflight_pass.json, written by preflight_cpu.sh) carries {"passed": true, "snapshot_sha", "commit",
"config"}. Usage: preflight_gate.py <pass record> <current snapshot sha> <config> [<current jobs sha> [<current commit>]]
       (exit 0 on a pass, 1 with the reason otherwise). With the jobs sha, a /jobs file edited on the laptop since the
       preflight is refused here, before a GPU is booked; the GPU job checks the same thing again. With the commit, a
       snapshot built from another git commit than the one the pass names is refused too.
Stdlib only, so the launcher runs it on the laptop without any install.
"""

import json
import pathlib
import re
import sys

SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def refusal(pass_file: pathlib.Path, snapshot_sha: str, config: str, jobs_sha: str | None = None,
            commit: str | None = None) -> str | None:
    """None when the record passes for this snapshot and config; otherwise the reason to refuse."""
    if not SHA_RE.fullmatch(snapshot_sha):
        return "the current snapshot's hash could not be read from the code repo"
    if commit is not None and not COMMIT_RE.fullmatch(commit):
        return "the current snapshot's git commit could not be read from the code repo"
    try:
        record = json.loads(pass_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"no preflight record at {pass_file}"
    except (OSError, ValueError) as exc:
        return f"the preflight record at {pass_file} is unreadable: {exc}"
    if not isinstance(record, dict) or record.get("passed") is not True:
        return "the last CPU preflight did not pass"
    if record.get("snapshot_sha") != snapshot_sha:
        return (
            f"the preflight passed snapshot {record.get('snapshot_sha')}, but the code repo now holds {snapshot_sha}: "
            "the pass is stale, re-run preflight_cpu.sh"
        )
    if commit is not None and record.get("commit") != commit:
        return (
            f"the preflight passed commit {record.get('commit')}, the code repo now holds commit {commit}: "
            "re-run preflight_cpu.sh"
        )
    if record.get("config") != config:
        return f"the preflight passed config {record.get('config')}, this launch uses {config}"
    if jobs_sha is not None and record.get("jobs_sha") != jobs_sha:
        return (
            f"the /jobs files changed since the preflight (passed jobs {record.get('jobs_sha')}, the laptop has {jobs_sha}): "
            "re-run preflight_cpu.sh"
        )
    return None


def main(argv: list[str]) -> int:
    pass_file, snapshot_sha, config = pathlib.Path(argv[1]), argv[2], argv[3]
    jobs_sha = argv[4] if len(argv) > 4 else None
    commit = argv[5] if len(argv) > 5 else None
    reason = refusal(pass_file, snapshot_sha, config, jobs_sha, commit)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    print(f"CPU preflight pass for snapshot {snapshot_sha[:12]} and {config}"
          + (f" (commit {commit[:12]})" if commit else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
