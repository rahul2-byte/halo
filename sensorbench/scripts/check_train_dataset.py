"""Held-out guard for training data (SFT or RL rows): refuses any jsonl that names a held-out template.

    python -m sensorbench.scripts.check_train_dataset <rows.jsonl> [more.jsonl ...]

The list is sensorbench.eval.run_eval.heldout_set(), the same one the trace builders filter with. Every row needs a
`template` field. Exit 0 when clean; otherwise SystemExit names the templates and the row count.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sensorbench.eval.run_eval import heldout_set, is_heldout


def check_rows(rows: list[dict], heldout: set[str] | None = None) -> int:
    """Returns the number of rows checked. Raises SystemExit naming each held-out template found."""
    heldout = heldout_set() if heldout is None else heldout
    bad: dict[str, int] = {}
    for row in rows:
        template = row.get("template")
        if is_heldout(template, heldout):
            bad[str(template)] = bad.get(str(template), 0) + 1
    if bad:
        raise SystemExit(f"HELDOUT TEMPLATE IN TRAINING DATA: {len(bad)} template(s), {sum(bad.values())} row(s): {sorted(bad)}")
    return len(rows)


def check_file(path: Path) -> int:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return check_rows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.paths:
        print(f"{path}: {check_file(path)} rows, no held-out template")
    return 0


if __name__ == "__main__":
    sys.exit(main())
