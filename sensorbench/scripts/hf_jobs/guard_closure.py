#!/usr/bin/env python3
"""Checks that every in-image guard test runs only code the trainer image actually has.

The image runs Halo v1.3.0 plus the overlaid files (push_code.sh's HALO_OVERLAY). A guard test is sound only if its static
import closure (the halo/ modules it imports, through package __init__ files too) holds no halo/ file this repo changed
from v1.3.0 without overlaying it. Stdlib only. Usage: guard_closure.py <repo root>  (exit 1 and the offenders on a miss).
"""

import ast
import pathlib
import re
import subprocess
import sys

BASE = "v1.3.0"


def guard_tests(root: pathlib.Path) -> list[str]:
    lines = (root / "sensorbench/scripts/hf_jobs/halo_guard_tests.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def overlay_files(root: pathlib.Path) -> set[str]:
    push = (root / "sensorbench/scripts/hf_jobs/push_code.sh").read_text()
    body = re.search(r"HALO_OVERLAY=\((.*?)\n\)", push, re.DOTALL).group(1)
    return {tok for tok in body.split() if tok.startswith("halo/")}


def changed_not_overlaid(root: pathlib.Path) -> set[str]:
    changed = subprocess.run(
        ["git", "diff", "--name-only", BASE, "--", "halo"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split()
    overlaid = overlay_files(root)
    return {path for path in changed if path not in overlaid}


def imported_halo_files(root: pathlib.Path, rel: str) -> set[str]:
    """Repo-relative halo/ files a module imports, each with its parent packages' __init__ files."""
    found = set()
    for node in ast.walk(ast.parse((root / rel).read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        for name in names:
            parts = name.split(".")
            if parts[0] != "halo":
                continue
            for i in range(1, len(parts) + 1):
                base = pathlib.Path(*parts[:i])
                for cand in (base.with_suffix(".py"), base / "__init__.py"):
                    if (root / cand).is_file():
                        found.add(cand.as_posix())
    return found


def closure(root: pathlib.Path, start: str, cache: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    todo = [start]
    while todo:
        f = todo.pop()
        if f in seen or not (root / f).is_file():
            continue
        seen.add(f)
        if f not in cache:
            cache[f] = imported_halo_files(root, f)
        todo.extend(cache[f] - seen)
    return seen


def offenders(root: pathlib.Path) -> dict[str, list[str]]:
    bad = changed_not_overlaid(root)
    cache: dict[str, set[str]] = {}
    result = {}
    for test in guard_tests(root):
        hits = sorted(closure(root, test, cache) & bad)
        if hits:
            result[test] = hits
    return result


def main(argv: list[str]) -> int:
    root = pathlib.Path(argv[1] if len(argv) > 1 else ".").resolve()
    found = offenders(root)
    for test, hits in found.items():
        print(f"BAD {test}: imports changed, non-overlaid files: {', '.join(hits)}")
    print(f"checked {len(guard_tests(root))} guard files; {len(found)} with a changed non-overlaid import")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
