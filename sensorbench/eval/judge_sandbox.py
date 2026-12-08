"""Resolve the confined sandbox backend (bwrap or uidjail) for the judged eval; never an unconfined one.

CLI: python -m sensorbench.eval.judge_sandbox --mode {auto,bwrap,uidjail}
Prints SANDBOX=<name> and REASON=<line> (exit 0), or JUDGE_SANDBOX_FAIL: <reason> on stderr (exit 2).
"""
from __future__ import annotations

import argparse
import os
import sys

from sensorbench.sandbox import BwrapBackend, SandboxInfraError, UidJailBackend, probe

MODES = ("auto", "bwrap", "uidjail")


class JudgeSandboxError(RuntimeError):
    pass


def _try(cls, name: str, probe_fn) -> str | None:
    """None when the backend constructs and passes a real probe run, else the reason it is unusable."""
    try:
        backend = cls()
    except SandboxInfraError as exc:
        return str(exc)
    return None if probe_fn(backend) else f"{name} probe run failed"


def resolve(mode, euid=None, bwrap_cls=BwrapBackend, uid_cls=UidJailBackend, probe_fn=probe) -> tuple[str, str]:
    """Return (backend name, reason); raise JudgeSandboxError when no confined backend works."""
    euid = os.geteuid() if euid is None else euid
    if mode not in MODES:
        raise JudgeSandboxError(f"unknown sandbox mode {mode!r} (want one of {', '.join(MODES)})")
    bwrap_err = None
    if mode in ("auto", "bwrap"):
        bwrap_err = _try(bwrap_cls, "bwrap", probe_fn)
        if bwrap_err is None:
            return "bwrap", "probe ok"
        if mode == "bwrap":
            raise JudgeSandboxError(f"bwrap unusable: {bwrap_err}")
    if euid != 0:
        if mode == "uidjail":
            raise JudgeSandboxError("uidjail needs root (judges run as root); use EVAL_SANDBOX=bwrap")
        raise JudgeSandboxError(f"no confined sandbox: bwrap unusable ({bwrap_err}) and not root")
    uid_err = _try(uid_cls, "uidjail", probe_fn)
    if uid_err is not None:
        raise JudgeSandboxError(f"uidjail unusable: {uid_err}")
    return "uidjail", "probe ok" if mode == "uidjail" else f"bwrap unusable: {bwrap_err}; running as root"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True)
    args = ap.parse_args(argv)
    try:
        name, reason = resolve(args.mode)
    except JudgeSandboxError as exc:
        print(f"JUDGE_SANDBOX_FAIL: {exc}", file=sys.stderr)
        return 2
    print(f"SANDBOX={name}")
    print(f"REASON={reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
