import pytest

from sensorbench.eval.judge_sandbox import JudgeSandboxError, resolve
from sensorbench.sandbox import SandboxInfraError


class Good:
    name = "good"


class Broken:
    def __init__(self):
        raise SandboxInfraError("bwrap not found on PATH")


def ok(_backend):
    return True


def bad(_backend):
    return False


def test_auto_picks_bwrap_when_it_probes():
    assert resolve("auto", euid=1000, bwrap_cls=Good, uid_cls=Broken, probe_fn=ok) == ("bwrap", "probe ok")


def test_auto_falls_back_to_uidjail_as_root():
    name, reason = resolve("auto", euid=0, bwrap_cls=Broken, uid_cls=Good, probe_fn=ok)
    assert name == "uidjail"
    assert reason == "bwrap unusable: bwrap not found on PATH; running as root"


def test_auto_fails_as_non_root_never_unconfined():
    with pytest.raises(JudgeSandboxError, match="no confined sandbox.*not root"):
        resolve("auto", euid=1000, bwrap_cls=Broken, uid_cls=Good, probe_fn=ok)


def test_auto_fails_when_bwrap_probe_fails_and_not_root():
    with pytest.raises(JudgeSandboxError, match="no confined sandbox"):
        resolve("auto", euid=1000, bwrap_cls=Good, uid_cls=Good, probe_fn=bad)


def test_forced_bwrap_never_falls_back():
    with pytest.raises(JudgeSandboxError, match="bwrap unusable"):
        resolve("bwrap", euid=0, bwrap_cls=Broken, uid_cls=Good, probe_fn=ok)


def test_forced_uidjail_non_root_raises():
    with pytest.raises(JudgeSandboxError, match="uidjail needs root"):
        resolve("uidjail", euid=1000, bwrap_cls=Good, uid_cls=Good, probe_fn=ok)


def test_uidjail_root_failed_probe_raises():
    with pytest.raises(JudgeSandboxError, match="uidjail unusable"):
        resolve("uidjail", euid=0, bwrap_cls=Good, uid_cls=Good, probe_fn=bad)


def test_unknown_mode_raises():
    with pytest.raises(JudgeSandboxError, match="unknown sandbox mode"):
        resolve("bogus", euid=0, bwrap_cls=Good, uid_cls=Good, probe_fn=ok)
