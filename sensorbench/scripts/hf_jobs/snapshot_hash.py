#!/usr/bin/env python3
"""The code snapshot's hash: one sha256 over every file's relative path and content, in path order.

push_code.sh writes it to snapshot.sha256 inside the snapshot; the CPU preflight job recomputes it over the download and
must match, and env_grpo_ng.sh compares the preflight's pass against the hash of the snapshot now on CODE_REPO. Files the
hub or the download adds on their own are not part of the code: the download's .cache/ folder, the dataset repo's
top-level README.md and .gitattributes, and snapshot.sha256 itself. Stdlib only.
Usage: snapshot_hash.py <snapshot dir>   (prints the hex digest)
"""

import hashlib
import pathlib
import sys

IGNORED_TOP = {".cache", "README.md", ".gitattributes", "snapshot.sha256"}


def snapshot_sha(root: pathlib.Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0] not in IGNORED_TOP
    )
    for path in files:
        rel = path.relative_to(root).as_posix().encode()
        digest.update(rel + b"\0" + hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


if __name__ == "__main__":
    print(snapshot_sha(pathlib.Path(sys.argv[1])))
