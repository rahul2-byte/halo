"""Resolve the pinned HF Jobs image for a role and GPU flavor (stdlib only).

Every HF Jobs run takes its image from images.lock. resolve() refuses unknown roles or flavors, refs without a
@sha256 digest, and any (role, flavor) the lock does not list.

CLI:
  python3 images.py resolve <role> <flavor>   prints the digest ref; exit 1 on refusal
  python3 images.py check <ref>               exit 0 only if the ref is digest-pinned and listed in the lock
"""

import argparse
import re
import sys
from pathlib import Path

LOCK = Path(__file__).with_name("images.lock")
ROLES = ("trainer", "vllm")
FLAVORS = ("rtx-pro-6000", "h200", "h200x2", "h200x4")
DIGEST_REF = re.compile(r"^[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}$")


class ImageRefused(ValueError):
    pass


def check_digest_ref(ref):
    """Return ref if it is repo@sha256:<64 hex>; raise ImageRefused otherwise (tags are refused)."""
    if not isinstance(ref, str) or not DIGEST_REF.match(ref):
        raise ImageRefused(f"not a digest-pinned image ref (need repo@sha256:<64 hex>): {ref!r}")
    return ref


def load_lock(path=LOCK):
    """Return {(role, flavor): ref}. Malformed, duplicate or tag-only lines raise ImageRefused."""
    entries = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ImageRefused(f"{Path(path).name}:{number}: want '<role> <flavor> <ref>', got {len(fields)} fields")
        role, flavor, ref = fields
        try:
            check_digest_ref(ref)
        except ImageRefused as err:
            raise ImageRefused(f"{Path(path).name}:{number}: {err}") from None
        if (role, flavor) in entries:
            raise ImageRefused(f"{Path(path).name}:{number}: duplicate line for {role} {flavor}")
        entries[(role, flavor)] = ref
    return entries


def resolve(role, flavor, lock_path=LOCK):
    """Return the digest-pinned image ref for role on flavor, or raise ImageRefused."""
    if role not in ROLES:
        raise ImageRefused(f"unknown role {role!r} (known: {', '.join(ROLES)})")
    if flavor not in FLAVORS:
        raise ImageRefused(f"unknown flavor {flavor!r} (known: {', '.join(FLAVORS)})")
    ref = load_lock(lock_path).get((role, flavor))
    if ref is None:
        raise ImageRefused(f"no image for {role}/{flavor} in {Path(lock_path).name}")
    return check_digest_ref(ref)


def assert_locked(ref, lock_path=LOCK):
    """Return ref if it is digest-pinned and listed in the lock; raise ImageRefused otherwise."""
    check_digest_ref(ref)
    if ref not in load_lock(lock_path).values():
        raise ImageRefused(f"image not in {Path(lock_path).name}: {ref}")
    return ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    res = sub.add_parser("resolve")
    res.add_argument("role")
    res.add_argument("flavor")
    chk = sub.add_parser("check")
    chk.add_argument("ref")
    args = parser.parse_args(argv)
    try:
        if args.command == "resolve":
            print(resolve(args.role, args.flavor))
        else:
            print(assert_locked(args.ref))
    except ImageRefused as err:
        print(f"images.py refused: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
