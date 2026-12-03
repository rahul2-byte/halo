"""Run model-written Python against a task's CSV files.

Backends (all expose ``open_session(files) -> session`` with ``session.run(code, timeout) -> RunResult``):
  * ``halo``       thin adapter over Halo's ``SandboxExecutor`` (default backend name ``bubblewrap``)
  * ``bwrap``      our own minimal bubblewrap jail (no network, read-only minimal fs, only the workdir writable)
  * ``subprocess`` unconfined temp-dir subprocess; development fallback only (``confined = False``)
Answers/oracles are never passed to a session; only the CSV files are.
"""

from __future__ import annotations

import ctypes
import logging
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10.0
DEFAULT_MEMORY_MB = 1024
MAX_OUTPUT_CHARS = 4000
NO_OUTPUT_TEXT = "(no output — use print() to show values)"  # single source: RunResult.render feeds eval, teacher and Halo env


class SandboxInfraError(RuntimeError):
    """The sandbox itself failed (not the model's code)."""


@dataclass
class RunResult:
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = 0
    timed_out: bool = False
    timeout: float = DEFAULT_TIMEOUT

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def render(self, limit: int = MAX_OUTPUT_CHARS) -> str:
        """Text shown to the model: stdout, then stderr, truncated to ``limit`` chars (head + tail kept)."""
        parts = [p.rstrip("\n") for p in (self.stdout, self.stderr) if p and p.strip()]
        if self.timed_out:
            parts.append(f"Execution exceeded the {self.timeout:g} s time limit and was killed.")
        text = "\n".join(parts) or NO_OUTPUT_TEXT
        return truncate(text, limit)


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    marker = "\n...[truncated]...\n"
    keep = limit - len(marker)
    head = keep * 1 // 2
    return text[:head] + marker + text[len(text) - (keep - head):]


def tool_message(result: RunResult) -> str:
    """The tool-message content, identical for the pure loop and the Halo env (Halo adds ``Error: `` on raise)."""
    text = result.render()
    return text if result.ok else f"Error: {text}"


def _safe_name(name: str) -> bool:
    return bool(name) and not name.startswith(("/", "\\")) and ".." not in name.split("/") and "\0" not in name


def _write_files(workdir: str, files: Mapping[str, bytes]) -> None:
    for name, data in files.items():
        if not _safe_name(name):
            raise SandboxInfraError(f"unsafe file name {name!r}")
        path = os.path.join(workdir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)


# One thread per pool and no allocator background threads: every model snippet is single-threaded pandas work, and
# under uidjail all sandboxes share one uid, so each extra thread counts against that uid's RLIMIT_NPROC. jemalloc
# (pyarrow's bundled copy reads JE_ARROW_MALLOC_CONF; a system one reads MALLOC_CONF) otherwise starts a background
# thread per arena and failed with EAGAIN ("arena 0 background thread creation failed (11)") on the 2026-12-03 runs.
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MALLOC_CONF": "background_thread:false",
    "JE_ARROW_MALLOC_CONF": "background_thread:false",
    "ARROW_DEFAULT_MEMORY_POOL": "system",
}

_CHILD_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LC_ALL": "C.UTF-8",
    "TZ": "UTC",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    **_THREAD_ENV,
}


def _limits(memory_mb: int, timeout: float):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        cpu = int(timeout) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20, 64 * 2**20))
    return apply


def _run_argv(argv: list[str], cwd: str | None, env: dict, timeout: float, memory_mb: int, preexec=None) -> RunResult:
    try:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, preexec_fn=preexec or _limits(memory_mb, timeout),
        )
    except OSError as exc:
        raise SandboxInfraError(f"cannot start sandbox process: {exc}") from exc
    import signal
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        timed_out = True
    dec = lambda b: b[: 10 * MAX_OUTPUT_CHARS].decode("utf-8", "replace")  # noqa: E731
    return RunResult(dec(out), dec(err), proc.returncode, timed_out, timeout)


class _DirSession:
    def __init__(self, files: Mapping[str, bytes]):
        self.workdir = tempfile.mkdtemp(prefix="sb_work_")
        os.chmod(self.workdir, 0o700)
        try:
            _write_files(self.workdir, files)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


class _SubprocessSession(_DirSession):
    def __init__(self, files, memory_mb):
        super().__init__(files)
        self.memory_mb = memory_mb

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        env = dict(_CHILD_ENV, HOME=self.workdir)
        return _run_argv([sys.executable, "-I", "-c", code], self.workdir, env, timeout, self.memory_mb)


class SubprocessBackend:
    name, confined = "subprocess", False

    def __init__(self, memory_mb: int = DEFAULT_MEMORY_MB, **_):
        self.memory_mb = memory_mb

    def open_session(self, files: Mapping[str, bytes]):
        return _SubprocessSession(files, self.memory_mb)

    def close(self) -> None:
        pass


def _python_ro_paths() -> list[str]:
    paths = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    hop = sys.executable  # every symlink hop of the interpreter must resolve inside the jail
    for _ in range(10):
        paths.add(os.path.dirname(os.path.dirname(hop)))
        if not os.path.islink(hop):
            break
        hop = os.path.join(os.path.dirname(hop), os.readlink(hop))
        hop = os.path.normpath(hop)
    # only interpreter/library dirs: never the cwd, the repo or other project paths that pytest puts on sys.path
    paths.update(
        p for p in sys.path
        if p and os.path.isdir(p) and os.path.basename(p.rstrip("/")) in ("site-packages", "dist-packages")
    )
    # follow symlinks inside site-packages (uv links wheels from its cache)
    extra = set()
    for p in list(paths):
        try:
            for entry in os.scandir(p):
                if entry.is_symlink():
                    extra.add(os.path.dirname(os.path.realpath(entry.path)) if entry.is_file() else os.path.realpath(entry.path))
        except OSError:
            pass
    paths |= extra
    real = {os.path.realpath(p) for p in paths} | paths
    # drop paths covered by /usr (bound anyway) and the filesystem root / home itself
    keep = sorted(p for p in real if p not in ("/", os.path.expanduser("~")) and os.path.exists(p))
    out: list[str] = []
    for p in keep:  # drop children of already-bound parents
        if not any(p == q or p.startswith(q.rstrip("/") + "/") for q in out):
            out.append(p)
    return out


class _BwrapSession(_DirSession):
    def __init__(self, files, memory_mb, bwrap):
        super().__init__(files)
        self.memory_mb, self.bwrap = memory_mb, bwrap

    def _argv(self, code: str) -> list[str]:
        a = [self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
             "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev"]
        for d in ("/bin", "/sbin", "/lib", "/lib64"):
            if os.path.islink(d):
                a += ["--symlink", os.readlink(d), d]
            elif os.path.isdir(d):
                a += ["--ro-bind", d, d]
        for d in ["/usr"] + [p for p in _python_ro_paths() if not p.startswith("/usr/")]:
            a += ["--ro-bind", d, d]
        a += ["--bind", self.workdir, "/work", "--chdir", "/work"]
        for k, v in dict(_CHILD_ENV, HOME="/work").items():
            a += ["--setenv", k, v]
        return a + [sys.executable, "-I", "-c", code]

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        return _run_argv(self._argv(code), None, {}, timeout, self.memory_mb)


class BwrapBackend:
    name, confined = "bwrap", True

    def __init__(self, memory_mb: int = DEFAULT_MEMORY_MB, **_):
        self.bwrap = shutil.which("bwrap")
        if not self.bwrap:
            raise SandboxInfraError("bwrap not found on PATH")
        self.memory_mb = memory_mb
        probe = self.open_session({}).run("print('ok')", 15.0)
        if not probe.ok:
            raise SandboxInfraError(f"bwrap probe failed: {probe.render()}")

    def open_session(self, files: Mapping[str, bytes]):
        return _BwrapSession(files, self.memory_mb, self.bwrap)

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------------------------------------------
# uidjail: root-only backend for containers without user namespaces (HF Jobs). Model code runs as an unprivileged
# uid in a fresh 0700 workdir, with scrubbed env, rlimits, own session and (best effort) its own network namespace.
# NOT a full sandbox: it relies on file permissions, so anything root-owned must be 0600/0700 (see harden_paths).
# --------------------------------------------------------------------------------------------------------------
_CLONE_NEWNET = 0x40000000
_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "PYTHONDONTWRITEBYTECODE", "HOME", "TZ", *_THREAD_ENV)
# RLIMIT_NPROC counts every process AND thread of the jail uid, summed over all concurrent sandboxes (64 env actors
# per rank on the 2026-12-03 runs), so it is a node-wide fork-bomb cap, not a per-snippet one. 256 was hit by normal
# runs; override with SENSORBENCH_JAIL_NPROC.
DEFAULT_JAIL_NPROC = 8192


def jail_nproc() -> int:
    try:
        return max(64, int(os.environ.get("SENSORBENCH_JAIL_NPROC", DEFAULT_JAIL_NPROC)))
    except ValueError:
        return DEFAULT_JAIL_NPROC
_net_warned = False


def scrubbed_env(workdir: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Minimal child environment: fixed allowlist only; never inherits secrets (HF_TOKEN, WANDB_*, *_KEY, ...)."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": workdir, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "TZ": "UTC", "PYTHONDONTWRITEBYTECODE": "1", **_THREAD_ENV,
    }
    # allowlisted overrides from the parent are limited to non-secret locale/path style keys
    for k in ("LANG", "LC_ALL", "TZ"):
        if base and k in base:
            env[k] = base[k]
    assert set(env) <= set(_ENV_ALLOWLIST)
    return env


def harden_paths(*paths: str | os.PathLike) -> None:
    """chmod dirs 0700 and files 0600 (recursively) so an unprivileged jail uid cannot read them. Call as root."""
    for path in paths:
        path = str(path)
        if not os.path.exists(path):
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            for root, dirs, files in os.walk(path):
                os.chmod(root, 0o700)
                for f in files:
                    fp = os.path.join(root, f)
                    if not os.path.islink(fp):
                        os.chmod(fp, 0o600)
        elif not os.path.islink(path):
            os.chmod(path, 0o600)
        # every parent directory the jail uid could use to traverse stays as is; the data itself is unreadable.


def _jail_preexec(uid: int, gid: int, memory_mb: int, timeout: float, net: bool, nproc: int = DEFAULT_JAIL_NPROC):
    def apply():
        os.umask(0o077)
        if net:
            try:
                ctypes.CDLL(None, use_errno=True).unshare(_CLONE_NEWNET)
            except Exception:
                pass
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
        if os.getuid() == 0 or os.geteuid() == 0:
            os._exit(111)  # privilege drop failed: never run model code as root
        mb = memory_mb * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (mb, mb))
        cpu = int(timeout) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20, 64 * 2**20))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


class _UidJailSession(_DirSession):
    def __init__(self, backend: "UidJailBackend", files):
        os.makedirs(backend.base, mode=0o711, exist_ok=True)
        os.chmod(backend.base, 0o711)  # traversable, not listable
        self.workdir = tempfile.mkdtemp(prefix="s_", dir=backend.base)
        self.backend = backend
        try:
            os.chmod(self.workdir, 0o700)
            _write_files(self.workdir, files)
            for root, dirs, fs in os.walk(self.workdir):
                for n in [root] + [os.path.join(root, x) for x in dirs + fs]:
                    os.chown(n, backend.uid, backend.gid, follow_symlinks=False)
        except Exception:
            self.close()
            raise

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        b = self.backend
        pre = _jail_preexec(b.uid, b.gid, b.memory_mb, timeout, b.net_isolated, b.nproc)
        return _run_argv([sys.executable, "-I", "-c", code], self.workdir, scrubbed_env(self.workdir), timeout,
                         b.memory_mb, preexec=pre)


class UidJailBackend:
    name = "uidjail"
    confined = True  # by uid + permissions only; see module notes

    def __init__(self, memory_mb: int = DEFAULT_MEMORY_MB, uid: int = 65534, gid: int | None = None,
                 base: str = "/tmp/sb_jail", **_):
        global _net_warned
        if os.geteuid() != 0:
            raise SandboxInfraError("uidjail needs root")
        self.memory_mb, self.uid, self.base = memory_mb, uid, base
        self.gid = uid if gid is None else gid
        self.net_isolated = False
        self.nproc = jail_nproc()
        log.info("uidjail: uid %d, RLIMIT_NPROC %d (shared by all sandboxes of this uid)", uid, self.nproc)
        try:  # can a child unshare a network namespace here?
            subprocess.run([sys.executable, "-c", "pass"], check=True, capture_output=True, timeout=15,
                           preexec_fn=lambda: ctypes.CDLL(None, use_errno=True).unshare(_CLONE_NEWNET) == 0
                           or os._exit(112))
            self.net_isolated = True
        except Exception:
            if not _net_warned:
                log.warning("uidjail: cannot unshare the network namespace; network is NOT isolated")
                _net_warned = True

    def open_session(self, files: Mapping[str, bytes]):
        return _UidJailSession(self, files)

    def close(self) -> None:
        pass


class _HaloSession:
    def __init__(self, session, files: Mapping[str, bytes]):
        self._s = session
        try:
            for name, data in files.items():
                if not _safe_name(name):
                    raise SandboxInfraError(f"unsafe file name {name!r}")
                session.write_file(name, data.decode("utf-8", "replace"))
        except Exception:
            session.close()
            raise

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        r = self._s.run(code, timeout=timeout, language="python")
        if r.error:
            raise SandboxInfraError(r.error)
        stderr = r.stderr or ""
        if r.agent_fault:
            stderr += f"\n{r.agent_fault}"
        return RunResult(r.stdout or "", stderr, r.returncode, bool(r.timed_out), timeout)

    def close(self) -> None:
        self._s.close()


class HaloBackend:
    """Adapter over ``halo.environments.sandbox`` (needs Halo's deps; imported lazily)."""

    def __init__(self, halo_backend: str = "bubblewrap", memory_mb: int = DEFAULT_MEMORY_MB, **options):
        from halo.environments.sandbox.factory import build_sandbox

        self.name = f"halo:{halo_backend}"
        self._ex = build_sandbox(halo_backend, memory_limit_mb=memory_mb, **options)
        self.confined = bool(getattr(self._ex, "isolated", False))

    def open_session(self, files: Mapping[str, bytes]):
        return _HaloSession(self._ex.open_session(), files)

    def close(self) -> None:
        self._ex.close()


def probe(backend) -> bool:
    """A real run must succeed; construction alone proves nothing (Halo's bubblewrap constructs, then fails)."""
    try:
        sess = backend.open_session({"p.txt": b"1"})
        try:
            r = sess.run("print(open('p.txt').read().strip())", timeout=20.0)
        finally:
            sess.close()
        return r.ok and r.stdout.strip() == "1"
    except Exception as exc:
        log.warning("sandbox probe failed for %s: %s", getattr(backend, "name", backend), exc)
        return False


def _unconfined(memory_mb):
    log.warning("SENSORBENCH SANDBOX IS UNCONFINED: model code runs as the current user with no isolation. "
                "Use only for development.")
    return SubprocessBackend(memory_mb)


def make_sandbox(backend: str = "auto", memory_mb: int = DEFAULT_MEMORY_MB, **options):
    """``auto``: Halo bubblewrap -> our bwrap -> uidjail (root) -> unconfined subprocess; each must pass a probe run."""
    if backend in ("bubblewrap", "modal", "remote", "baseten", "local"):
        return HaloBackend(backend, memory_mb=memory_mb, **options)
    if backend == "bwrap":
        return BwrapBackend(memory_mb)
    if backend == "uidjail":
        if os.geteuid() != 0:
            return _unconfined(memory_mb)
        return UidJailBackend(memory_mb, **options)
    if backend == "subprocess":
        return SubprocessBackend(memory_mb)
    if backend != "auto":
        raise ValueError(f"unknown sandbox backend {backend!r}")
    factories = [lambda: HaloBackend("bubblewrap", memory_mb=memory_mb), lambda: BwrapBackend(memory_mb)]
    if os.geteuid() == 0:
        factories.append(lambda: UidJailBackend(memory_mb, **options))
    for factory in factories:
        try:
            b = factory()
        except Exception:
            continue
        if probe(b):
            return b
    return _unconfined(memory_mb)
