#!/usr/bin/env python3
"""The GPU launch gate: a launch needs a CPU preflight pass for the code snapshot it would run, for the same config.

The pass record (runs/preflight_pass.json, written by preflight_cpu.sh) carries {"passed": true, "snapshot_sha", "config"}.
Usage: preflight_gate.py <pass record> <current snapshot sha> <config>   (exit 0 on a pass, 1 with the reason otherwise)
Stdlib only, so the launcher runs it on the laptop without any install.
"""

import json
import pathlib
import re
import sys

SHA_RE = re.compile(r"[0-9a-f]{64}")


def refusal(pass_file: pathlib.Path, snapshot_sha: str, config: str) -> str | None:
    """None when the record passes for this snapshot and config; otherwise the reason to refuse."""
    if not SHA_RE.fullmatch(snapshot_sha):
        return "the current snapshot's hash could not be read from the code repo"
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
    if record.get("config") != config:
        return f"the preflight passed config {record.get('config')}, this launch uses {config}"
    return None


def main(argv: list[str]) -> int:
    pass_file, snapshot_sha, config = pathlib.Path(argv[1]), argv[2], argv[3]
    reason = refusal(pass_file, snapshot_sha, config)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    print(f"CPU preflight pass for snapshot {snapshot_sha[:12]} and {config}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
