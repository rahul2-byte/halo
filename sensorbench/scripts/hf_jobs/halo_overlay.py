#!/usr/bin/env python3
"""Copy our Halo files over the trainer image's Halo, only where the image holds the Halo they were written against.

Manifest lines are ``<path>\\t<v1.3.0 git blob sha or ->``. An image file must hash to its sha (git blob sha1); a ``-``
entry is a new file and must be absent from the image. Every entry is checked before any byte is copied, so one mismatch
leaves the image untouched. Stdlib only: it runs in the image's python before anything is installed.
"""

import argparse
import hashlib
import pathlib
import re
import shutil
import sys

SHA_RE = re.compile(r"[0-9a-f]{40}")


def blob_sha(data: bytes) -> str:
    """The git blob sha1 of ``data`` (what ``git hash-object`` prints for the same bytes)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_manifest(path: pathlib.Path) -> list[tuple[str, str | None]]:
    """(relative path, v1.3.0 blob sha or None for a new file) per line. Raises ValueError on a malformed line."""
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rel, sep, base = line.partition("\t")
        if not sep or not rel or not base:
            raise ValueError(f"{path}:{number}: want '<path>', tab, '<sha or ->'")
        if base != "-" and not SHA_RE.fullmatch(base):
            raise ValueError(f"{path}:{number}: {base!r} is not a 40-hex git blob sha or '-'")
        entries.append((rel, None if base == "-" else base))
    return entries


def plan_overlay(entries, image_root: pathlib.Path, source_root: pathlib.Path) -> list[str]:
    """Check every entry against the image; return the relative paths to copy. Raises RuntimeError naming every refused
    entry, and copies nothing."""
    refused = []
    for rel, base in entries:
        if not (source_root / rel).is_file():
            raise RuntimeError(f"HALO_OVERLAY abort: shipped file missing from the snapshot: {rel}")
        target = image_root / rel
        if base is None:
            if target.exists():
                refused.append(f"{rel} exists in the image, but it is new in ours")
        elif not target.is_file():
            refused.append(f"{rel} is missing from the image (expected v1.3.0 blob {base})")
        elif blob_sha(target.read_bytes()) != base:
            refused.append(f"{rel} differs from v1.3.0 (expected blob {base})")
    if refused:
        raise RuntimeError(
            "HALO_OVERLAY abort: the image's Halo is not the v1.3.0 our files were written against: "
            + "; ".join(refused)
            + ". Nothing was copied. Fix the image or the manifest; never overlay onto a different Halo."
        )
    return [rel for rel, _ in entries]


def overlay(entries, image_root: pathlib.Path, source_root: pathlib.Path) -> list[str]:
    """Check, then copy each file from ``source_root`` to ``image_root``; prints one ``HALO_OVERLAY ok`` line per file."""
    copied = plan_overlay(entries, image_root, source_root)
    for rel in copied:
        target = image_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / rel, target)
        print(f"HALO_OVERLAY ok {rel}", flush=True)
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--image-root", type=pathlib.Path, required=True, help="the image's Halo package root")
    parser.add_argument("--source-root", type=pathlib.Path, required=True, help="the snapshot's halo/ folder")
    args = parser.parse_args(argv)
    try:
        overlay(read_manifest(args.manifest), args.image_root, args.source_root)
    except (RuntimeError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
