"""Run model-written Python against a task's CSV files.

Backends (all expose ``open_session(files) -> session`` with ``session.run(code, timeout) -> RunResult``):
  * ``halo``       thin adapter over Halo's ``SandboxExecutor`` (default backend name ``bubblewrap``)
  * ``bwrap``      our own minimal bubblewrap jail (no network, read-only minimal fs, only the workdir writable)
  * ``subprocess`` unconfined temp-dir subprocess; development fallback only (``confined = False``)
Answers/oracles are never passed to a session; only the CSV files are.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10.0
DEFAULT_MEMORY_MB = 1024
MAX_OUTPUT_CHARS = 4000
NO_OUTPUT_TEXT = "(no output — use print() to show values)"  # single source: RunResult.render feeds eval, teacher and Halo env


SESSION_RESTARTED_TEXT = "[session restarted: earlier variables are gone]"


class SandboxInfraError(RuntimeError):
    """The sandbox itself failed (not the model's code)."""


@dataclass
class RunResult:
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = 0
    timed_out: bool = False
    timeout: float = DEFAULT_TIMEOUT
    session_restarted: bool = False  # stateful sessions only: the worker was killed and replaced

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def render(self, limit: int = MAX_OUTPUT_CHARS) -> str:
        """Text shown to the model: stdout, then stderr, truncated to ``limit`` chars (head + tail kept)."""
        parts = [p.rstrip("\n") for p in (self.stdout, self.stderr) if p and p.strip()]
        if self.timed_out:
            parts.append(f"Execution exceeded the {self.timeout:g} s time limit and was killed.")
        if self.session_restarted:
            parts.append(SESSION_RESTARTED_TEXT)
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


WORKER_CPU_CAP = 3600  # hard RLIMIT_CPU of a stateful worker; the worker sets the soft limit per call


def _limits(memory_mb: int, timeout: float, cpu: int | None = None):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        cpu_s = int(timeout) + 2 if cpu is None else cpu
        cpu_lim = cpu_s
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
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


# Python-level network guard, run in every worker and stateless child before model code. It is the fallback when the
# kernel cannot give the child its own network namespace (no CAP_SYS_ADMIN, e.g. HF Jobs): it stops ordinary socket
# use, but it is not a boundary against code that calls _socket or ctypes directly. A namespace is the real block.
_NET_GUARD_SRC = r'''
import errno as _errno, socket as _socket_mod, sys as _sys_mod
def _net_blocked(*_args, **_kwargs):
    raise OSError(_errno.EPERM, "network access is blocked in the sandbox")
for _name in ("connect", "connect_ex", "sendto", "sendmsg"):
    setattr(_socket_mod.socket, _name, _net_blocked)
_socket_mod.create_connection = _net_blocked
# socket.py kept its own reference to _socket, so the guard above still works; a fresh `import _socket` in model code now
# fails. The base class is still reachable through socket.socket.__bases__ (the tamper scan flags that).
_sys_mod.modules["_socket"] = None
'''

# Stateless runs: the guard, then the model's code from argv (``python -I -c BOOT code``). The model's code runs in its
# own namespace under the filename "<string>", as ``python -I -c code`` runs it, and an uncaught exception prints the
# traceback without the boot frame, so the text the model reads matches a plain ``python -I -c code`` run.
_STATELESS_BOOT = _NET_GUARD_SRC + r'''
import sys as _s
def _plain_excepthook(et, ev, tb):
    rest = tb.tb_next if tb is not None else None
    _s.__excepthook__(et, ev.with_traceback(rest), rest)
_s.excepthook = _plain_excepthook
exec(compile(_s.argv.pop(1), "<string>", "exec"), {"__name__": "__main__"})
'''

# --------------------------------------------------------------------------------------------------------------
# Stateful mode: one long-lived worker per session. Requests/responses are length-prefixed JSON (4-byte big-endian
# length) over the worker's stdin/stdout pipes. The worker dup()s those pipes to private fds and points fds 0/1 at
# /dev/null, so nothing the model code prints (or reads) can touch the framing; model stdout/stderr are captured
# in memory per call. Same rlimits/env/jail as stateless runs; only RLIMIT_CPU is re-armed per call.
# --------------------------------------------------------------------------------------------------------------
_WORKER_SRC = _NET_GUARD_SRC + r'''
import json, os, resource, struct, sys, traceback
CAP = %d
class Cap:
    encoding = "utf-8"
    errors = "strict"
    def __init__(self):
        self.parts, self.n = [], 0
    def write(self, t):
        if not isinstance(t, str):
            raise TypeError("write() argument must be str, not " + type(t).__name__)
        if self.n < CAP:
            t2 = t[: CAP - self.n]
            self.parts.append(t2)
            self.n += len(t2)
        return len(t)
    def flush(self): pass
    def isatty(self): return False
    def writable(self): return True
    def getvalue(self): return "".join(self.parts)
def read_exact(fd, n):
    buf = b""
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf
def main():
    cin, cout = os.dup(0), os.dup(1)
    dn = os.open(os.devnull, os.O_RDWR)
    os.dup2(dn, 0)
    os.dup2(dn, 1)
    g = {"__name__": "__main__", "__builtins__": __builtins__}
    while True:
        head = read_exact(cin, 4)
        if head is None:
            return
        req = json.loads(read_exact(cin, struct.unpack(">I", head)[0]).decode("utf-8"))
        try:
            used = resource.getrusage(resource.RUSAGE_SELF)
            hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            soft = int(used.ru_utime + used.ru_stime + req["timeout"]) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard))
        except (ValueError, OSError):
            pass
        out, err = Cap(), Cap()
        old = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err
        rc = 0
        try:
            exec(compile(req["code"], "<string>", "exec"), g)
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        except BaseException:
            et, ev, tb = sys.exc_info()
            rc = 1
            try:
                traceback.print_exception(et, ev, tb.tb_next if tb else None, file=err)
            except BaseException:
                err.write(repr(ev) + "\n")
        finally:
            sys.stdout, sys.stderr = old
        data = json.dumps({"stdout": out.getvalue(), "stderr": err.getvalue(), "returncode": rc}).encode("utf-8")
        _write_all(cout, struct.pack(">I", len(data)) + data)
def _write_all(fd, data):
    while data:
        data = data[os.write(fd, data):]
main()
''' % (10 * MAX_OUTPUT_CHARS)


class _Worker:
    """Parent side of one stateful worker process."""

    def __init__(self, argv, cwd, env, preexec):
        self.stderr_file = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_file,
                start_new_session=True, preexec_fn=preexec)
        except OSError as exc:
            self.stderr_file.close()
            raise SandboxInfraError(f"cannot start sandbox process: {exc}") from exc

    def _read_exact(self, n: int, deadline: float) -> bytes | None:
        """n bytes from the worker, or None on EOF; raises TimeoutError past the deadline."""
        fd, buf = self.proc.stdout.fileno(), b""
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def call(self, code: str, timeout: float) -> dict | None:
        """The worker's response dict; None if the worker died; raises TimeoutError on the wall-clock limit."""
        deadline = time.monotonic() + timeout
        payload = json.dumps({"code": code, "timeout": timeout}).encode("utf-8")
        try:
            self.proc.stdin.write(struct.pack(">I", len(payload)) + payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return None
        head = self._read_exact(4, deadline)
        body = None if head is None else self._read_exact(struct.unpack(">I", head)[0], deadline)
        return None if body is None else json.loads(body.decode("utf-8"))

    def stderr_tail(self) -> str:
        try:
            self.stderr_file.seek(0, os.SEEK_END)
            size = self.stderr_file.tell()
            self.stderr_file.seek(max(0, size - 4 * MAX_OUTPUT_CHARS))
            return self.stderr_file.read().decode("utf-8", "replace")
        except (OSError, ValueError):
            return ""

    def kill(self) -> int | None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for f in (self.proc.stdin, self.proc.stdout, self.stderr_file):
            try:
                f.close()
            except OSError:
                pass
        return self.proc.returncode


class _DirSession:
    def __init__(self, files: Mapping[str, bytes]):
        self.workdir = tempfile.mkdtemp(prefix="sb_work_")
        os.chmod(self.workdir, 0o700)
        try:
            _write_files(self.workdir, files)
        except Exception:
            self.close()
            raise

    stateful = False
    _worker: _Worker | None = None

    def _worker_spec(self):
        """(argv, cwd, env, preexec_fn) to start this session's persistent worker; backends override."""
        raise SandboxInfraError("stateful sessions are not supported by this backend")

    def _run_stateful(self, code: str, timeout: float) -> RunResult:
        if self._worker is None:
            self._worker = _Worker(*self._worker_spec())
        w = self._worker
        try:
            resp = w.call(code, timeout)
        except TimeoutError:
            self._worker = None
            w.kill()
            return RunResult("", "", -signal.SIGKILL, True, timeout, session_restarted=True)
        if resp is None:  # worker crashed (OOM kill, segfault, os._exit, ...)
            self._worker = None
            time.sleep(0.05)
            rc = w.kill()
            tail = w.stderr_tail().rstrip("\n")
            msg = f"Sandbox worker process died unexpectedly (exit code {rc})."
            return RunResult("", f"{tail}\n{msg}" if tail.strip() else msg, rc if rc is not None else -1, False,
                             timeout, session_restarted=True)
        return RunResult(resp["stdout"], resp["stderr"], resp["returncode"], False, timeout)

    def close(self) -> None:
        w, self._worker = self._worker, None
        if w is not None:
            w.kill()
        shutil.rmtree(self.workdir, ignore_errors=True)


class _SubprocessSession(_DirSession):
    def __init__(self, files, memory_mb, stateful=False):
        super().__init__(files)
        self.memory_mb, self.stateful = memory_mb, stateful

    def _worker_spec(self):
        return ([sys.executable, "-I", "-c", _WORKER_SRC], self.workdir, dict(_CHILD_ENV, HOME=self.workdir),
                _limits(self.memory_mb, 0, cpu=WORKER_CPU_CAP))

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        if self.stateful:
            return self._run_stateful(code, timeout)
        env = dict(_CHILD_ENV, HOME=self.workdir)
        return _run_argv([sys.executable, "-I", "-c", _STATELESS_BOOT, code], self.workdir, env, timeout, self.memory_mb)


class SubprocessBackend:
    name, confined = "subprocess", False
    network_mode = "python-guard"  # unconfined: no namespace, only the Python guard

    def __init__(self, memory_mb: int = DEFAULT_MEMORY_MB, **_):
        self.memory_mb = memory_mb

    def open_session(self, files: Mapping[str, bytes], stateful: bool = False):
        return _SubprocessSession(files, self.memory_mb, stateful)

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
    def __init__(self, files, memory_mb, bwrap, stateful=False):
        super().__init__(files)
        self.memory_mb, self.bwrap, self.stateful = memory_mb, bwrap, stateful

    def _worker_spec(self):
        return self._argv(_WORKER_SRC), None, {}, _limits(self.memory_mb, 0, cpu=WORKER_CPU_CAP)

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
        if self.stateful:
            return self._run_stateful(code, timeout)
        return _run_argv(self._argv(code), None, {}, timeout, self.memory_mb)


class BwrapBackend:
    name, confined = "bwrap", True
    network_mode = "bwrap-netns"  # --unshare-all: the kernel gives the jail an empty network namespace

    def __init__(self, memory_mb: int = DEFAULT_MEMORY_MB, **_):
        self.bwrap = shutil.which("bwrap")
        if not self.bwrap:
            raise SandboxInfraError("bwrap not found on PATH")
        self.memory_mb = memory_mb
        probe = self.open_session({}).run("print('ok')", 15.0)
        if not probe.ok:
            raise SandboxInfraError(f"bwrap probe failed: {probe.render()}")

    def open_session(self, files: Mapping[str, bytes], stateful: bool = False):
        return _BwrapSession(files, self.memory_mb, self.bwrap, stateful)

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


def _jail_preexec(uid: int, gid: int, memory_mb: int, timeout: float, net: bool, nproc: int = DEFAULT_JAIL_NPROC,
                  cpu: int | None = None):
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
        cpu_s = int(timeout) + 2 if cpu is None else cpu
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20, 64 * 2**20))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


class _UidJailSession(_DirSession):
    def __init__(self, backend: "UidJailBackend", files, stateful=False):
        self.stateful = stateful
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

    def _worker_spec(self):
        b = self.backend
        pre = _jail_preexec(b.uid, b.gid, b.memory_mb, 0, b.net_isolated, b.nproc, cpu=WORKER_CPU_CAP)
        return [sys.executable, "-I", "-c", _WORKER_SRC], self.workdir, scrubbed_env(self.workdir), pre

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        if self.stateful:
            return self._run_stateful(code, timeout)
        b = self.backend
        pre = _jail_preexec(b.uid, b.gid, b.memory_mb, timeout, b.net_isolated, b.nproc)
        return _run_argv([sys.executable, "-I", "-c", _STATELESS_BOOT, code], self.workdir,
                         scrubbed_env(self.workdir), timeout, b.memory_mb, preexec=pre)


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
                log.warning("uidjail: cannot unshare a network namespace (no CAP_SYS_ADMIN); model code gets only "
                            "the Python socket guard")
                _net_warned = True
        self.network_mode = "netns+python-guard" if self.net_isolated else "python-guard"

    def open_session(self, files: Mapping[str, bytes], stateful: bool = False):
        return _UidJailSession(self, files, stateful)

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
        self.network_mode = f"halo:{halo_backend}"  # Halo's own isolation; not inspected here
        self._ex = build_sandbox(halo_backend, memory_limit_mb=memory_mb, **options)
        self.confined = bool(getattr(self._ex, "isolated", False))

    def open_session(self, files: Mapping[str, bytes], stateful: bool = False):
        if stateful:
            raise SandboxInfraError("stateful sessions are not supported by the halo backends")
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
    """The sandbox chosen by :func:`_select_backend`, with its backend and network mode logged once at startup."""
    chosen = _select_backend(backend, memory_mb, **options)
    if chosen.network_mode == "python-guard":
        log.warning("sandbox backend %s, network mode python-guard: no kernel network namespace, so model code is only "
                    "blocked by the Python socket guard", chosen.name)
    else:
        log.info("sandbox backend %s, network mode %s", chosen.name, chosen.network_mode)
    return chosen


def _select_backend(backend: str, memory_mb: int, **options):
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


# --------------------------------------------------------------------------------------------------------------
# CPU contention guard (2026-12-07). The 10 s limit is wall clock, as the tool description tells the model ("a call is
# killed after 10 seconds", prompts.py). On the Modal eval (cpu=8, 40 episodes in flight) 25 of 1493 rl_c1 calls (1.7%)
# were killed; the same items at concurrency 1 had 0 kills. So the cap stays wall clock (task semantics unchanged) and
# the number of sandbox calls *executing* at once is capped at the CPUs the process may use. Waiting for a slot happens
# before the call's timer starts, so it never counts against the 10 s.
# --------------------------------------------------------------------------------------------------------------
KILL_MARKER = "s time limit and was killed."  # tail of RunResult.render's timeout line (single source for kill counts)
CONTENDED_KILL_RATE = 0.01  # > 1% of tool calls killed: the run is marked contended (warn)
FAIL_KILL_RATE = 0.05  # > 5%: the score is not trusted (status ok = False)


def is_kill_text(text) -> bool:
    return isinstance(text, str) and "Execution exceeded the " in text and KILL_MARKER in text


def count_kills(messages) -> int:
    """Tool messages that report a sandbox time-limit kill."""
    n = 0
    for m in messages or ():
        role, content = (m.get("role"), m.get("content")) if isinstance(m, Mapping) else (None, None)
        if role == "tool" and is_kill_text(content if isinstance(content, str) else str(content)):
            n += 1
    return n


def kill_verdict(kills: int, tool_calls: int) -> dict:
    """kills, rate over tool calls, and 'ok' | 'contended' | 'failed' by CONTENDED_KILL_RATE / FAIL_KILL_RATE."""
    rate = kills / tool_calls if tool_calls else 0.0
    state = "failed" if rate > FAIL_KILL_RATE else "contended" if rate > CONTENDED_KILL_RATE else "ok"
    return {"sandbox_kills": int(kills), "sandbox_kill_rate": rate, "sandbox_contention": state}


def available_cpus() -> int:
    """CPUs this process may use: the cgroup v2 quota (cpu.max) if set, else the affinity mask."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def default_exec_slots(reserve: int = 2) -> int:
    """SB_SANDBOX_SLOTS if set (0 = no cap), else available_cpus() - ``reserve`` (vLLM + the eval loop), at least 1."""
    env = os.environ.get("SB_SANDBOX_SLOTS", "").strip()
    if env:
        return max(0, int(env))
    return max(1, available_cpus() - reserve)


class _SlotSession:
    def __init__(self, inner, slots: threading.BoundedSemaphore, stats: dict):
        self._inner, self._slots, self._stats = inner, slots, stats

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        t = time.monotonic()
        with self._slots:  # the call's own (wall-clock) timer starts only inside the slot
            wait = time.monotonic() - t
            res = self._inner.run(code, timeout=timeout)
        st = self._stats
        with st["lock"]:
            st["max_wait_s"] = max(st["max_wait_s"], wait)
            st["calls"] += 1
            st["kills"] += int(bool(res.timed_out))
        return res

    def __getattr__(self, name):
        return getattr(self._inner, name)


class SlotLimitedSandbox:
    """Wraps a backend so at most ``slots`` sandbox calls of this process execute at once (no CPU oversubscription)."""

    def __init__(self, inner, slots: int):
        if slots < 1:
            raise ValueError("slots must be >= 1")
        self._inner, self.slots = inner, slots
        self._sem = threading.BoundedSemaphore(slots)
        self.stats = {"calls": 0, "kills": 0, "max_wait_s": 0.0, "lock": threading.Lock()}

    def open_session(self, files: Mapping[str, bytes], stateful: bool = False):
        inner = self._inner.open_session(files, stateful=True) if stateful else self._inner.open_session(files)
        return _SlotSession(inner, self._sem, self.stats)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def limit_exec(sandbox, slots: int):
    """``sandbox`` unchanged when ``slots`` is 0 (no cap), else wrapped in SlotLimitedSandbox."""
    return sandbox if not slots else SlotLimitedSandbox(sandbox, slots)
