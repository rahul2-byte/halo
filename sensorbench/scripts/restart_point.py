#!/usr/bin/env python3
"""Last healthy checkpoint of an env-GRPO run, read from its Hub commits (not from log lines), and the RESTART_FROM
string a restart uses.

A checkpoint at step N is healthy when the stability watch did not stop the run at or before N. With no stop record the
newest checkpoint is healthy. Checkpoints come from Hub commits titled "Training in progress, step N" (Halo's push).

CLI (read-only: list_repo_commits, one call):
  restart_point.py --repo <hub model repo> --tag <TAG> --env <.env> --out <runs/TAG.stability.json> [--stop <watch json>]
The token is read from HF_TOKEN in --env and never printed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

COMMIT_TITLE_RE = re.compile(r"^Training in progress, step (\d+)$")


def checkpoints_from_commits(commits: list[tuple[str, str]]) -> list[tuple[int, str]]:
    """(step, commit sha) for every checkpoint commit among (sha, title) pairs, newest step first."""
    found = []
    for sha, title in commits:
        m = COMMIT_TITLE_RE.match(title.strip())
        if m:
            found.append((int(m.group(1)), sha))
    return sorted(found, reverse=True)


def last_healthy(checkpoints: list[tuple[int, str]], violation_step: int | None) -> tuple[int, str] | None:
    """The newest checkpoint no violation precedes, or None. A violation at step V stops the run after step V, so the
    checkpoint at N is healthy only when V > N."""
    for step, sha in checkpoints:
        if violation_step is None or violation_step > step:
            return step, sha
    return None


def restart_record(repo: str, tag: str, checkpoints: list[tuple[int, str]], violation_step: int | None) -> dict:
    best = last_healthy(checkpoints, violation_step)
    return {
        "tag": tag,
        "repo": repo,
        "violation_step": violation_step,
        "checkpoints": [{"step": step, "commit": sha} for step, sha in checkpoints],
        "last_good_step": best[0] if best else None,
        "last_good_commit": best[1] if best else None,
        "restart_from": f"{repo}@{best[1]}" if best else None,
        "restart_step": best[0] if best else None,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _token_from_env_file(path: Path) -> str | None:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip("'\"")
    return None


def _hub_commits(repo: str, token: str | None) -> list[tuple[str, str]]:
    from huggingface_hub import HfApi  # noqa: PLC0415 (optional on the laptop; the pure functions above are stdlib)

    return [(c.commit_id, c.title) for c in HfApi(token=token).list_repo_commits(repo, repo_type="model")]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop", default=None, help="the watch's stop record (its 'step' is the violation)")
    a = ap.parse_args(argv)
    violation = None
    if a.stop:
        violation = json.loads(Path(a.stop).read_text(encoding="utf-8"))["step"]
    token = _token_from_env_file(Path(a.env))
    rec = restart_record(a.repo, a.tag, checkpoints_from_commits(_hub_commits(a.repo, token)), violation)
    Path(a.out).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if rec["restart_from"]:
        print(f"RESTART_FROM={rec['restart_from']} RESTART_STEP={rec['restart_step']}")
    else:
        print("no healthy checkpoint: do not restart from this run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
