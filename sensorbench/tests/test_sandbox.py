import os
import socket
import tempfile

import pytest

from sensorbench.sandbox import BwrapBackend, SandboxInfraError, SubprocessBackend, make_sandbox, tool_message, truncate

CSV = {"a.csv": b"x,y\n1,2\n3,4\n"}


def _bwrap():
    try:
        return BwrapBackend()
    except SandboxInfraError as exc:
        pytest.skip(f"bwrap unavailable: {exc}")


@pytest.fixture(params=["subprocess", "bwrap"])
def backend(request):
    return SubprocessBackend() if request.param == "subprocess" else _bwrap()


def test_pandas_and_files(backend):
    s = backend.open_session(CSV)
    try:
        r = s.run("import pandas as pd, numpy as np\nprint(int(pd.read_csv('a.csv').y.sum()))")
        assert r.ok and r.stdout.strip() == "6"
        s.run("open('out.txt','w').write('hi')")
        assert s.run("print(open('out.txt').read())").stdout.strip() == "hi"  # persists across calls
    finally:
        s.close()


def test_timeout_and_error_message(backend):
    s = backend.open_session(CSV)
    r = s.run("while True: pass", timeout=1.5)
    assert r.timed_out and not r.ok and tool_message(r).startswith("Error: ")
    r = s.run("raise ValueError('boom')")
    assert not r.ok and "ValueError: boom" in tool_message(r)
    s.close()


def test_output_truncated(backend):
    s = backend.open_session(CSV)
    r = s.run("print('z'*20000)")
    assert len(r.render()) <= 4000
    s.close()


def test_memory_cap(backend):
    s = backend.open_session(CSV)
    r = s.run("x = bytearray(3 * 10**9)")
    assert not r.ok and "MemoryError" in r.render()
    s.close()


def test_truncate_exact():
    assert truncate("a" * 5000, 4000).__len__() == 4000
    assert truncate("short") == "short"


def test_confinement_bwrap():
    b = _bwrap()
    secret_dir = tempfile.mkdtemp()
    with open(os.path.join(secret_dir, "secret.txt"), "w") as fh:
        fh.write("ORACLE")
    s = b.open_session(CSV)
    try:
        for code in [
            "print(open('/etc/passwd').read())",
            "print(open('../etc/passwd').read())",
            f"print(open({os.path.join(secret_dir, 'secret.txt')!r}).read())",
            "open('/usr/evil','w').write('x')",
        ]:
            r = s.run(code)
            assert not r.ok, code
            assert "ORACLE" not in r.render()
        # Under /home only the read-only interpreter/site-packages paths (plus their parent dir stubs) may exist;
        # which paths those are depends on the host's python layout (e.g. a repo-local .venv).
        import sensorbench.sandbox as sb
        allowed = [p.rstrip("/") for p in sb._python_ro_paths()]
        walk = ("import os\nA=%r\nfor d, ds, fs in os.walk('/home'):\n    print(d)\n"
                "    if d in A: ds[:]=[]; continue\n    for f in fs: print(os.path.join(d, f))" % allowed)
        for line in s.run(walk).stdout.splitlines():
            line = line.strip()
            assert any(line == a or line.startswith(a + "/") or a.startswith(line + "/") for a in allowed), line
        r = s.run("import os; print(sorted(os.listdir('/')))")
        assert "etc" not in r.stdout and "root" not in r.stdout
        r = s.run("import socket; socket.create_connection(('1.1.1.1', 53), 2)")
        assert not r.ok
    finally:
        s.close()


def test_workdir_isolated_between_sessions():
    b = _bwrap()
    s1, s2 = b.open_session(CSV), b.open_session({})
    s1.run("open('mine.txt','w').write('1')")
    assert not s2.run("print(open('mine.txt').read())").ok
    s1.close(); s2.close()


def test_make_sandbox_auto_returns_something():
    sb = make_sandbox("auto")
    assert sb.name


def test_unsafe_file_name_rejected():
    with pytest.raises(SandboxInfraError):
        SubprocessBackend().open_session({"../x": b"1"})


def test_halo_adapter_imports():
    pytest.importorskip("halo.environments.sandbox.factory")
    from sensorbench.sandbox import HaloBackend  # noqa: F401


# ---- uidjail -------------------------------------------------------------------------------------------------
from sensorbench.sandbox import UidJailBackend, harden_paths, scrubbed_env  # noqa: E402

root_only = pytest.mark.skipif(os.geteuid() != 0, reason="needs root")


def test_scrubbed_env_has_no_secrets():
    env = scrubbed_env("/w", {"HF_TOKEN": "x", "WANDB_API_KEY": "y", "LANG": "en_US.UTF-8"})
    assert env["HOME"] == "/w" and env["LANG"] == "en_US.UTF-8"
    assert not any(k.endswith(("_KEY", "_TOKEN")) or k.startswith(("HF_", "WANDB", "WHITECIRCLE")) for k in env)
    assert env["OMP_NUM_THREADS"] == "1"


def test_harden_paths(tmp_path):
    d = tmp_path / "root" / "files"
    d.mkdir(parents=True)
    f = d / "a.csv"
    f.write_text("x")
    f.chmod(0o644)
    j = tmp_path / "train.jsonl"
    j.write_text("{}")
    harden_paths(tmp_path / "root", j, tmp_path / "missing")
    assert oct(f.stat().st_mode & 0o777) == "0o600"
    assert oct(d.stat().st_mode & 0o777) == "0o700"
    assert oct(j.stat().st_mode & 0o777) == "0o600"


@pytest.mark.skipif(os.geteuid() == 0, reason="non-root fallback")
def test_uidjail_nonroot_falls_back():
    assert make_sandbox("uidjail").name == "subprocess"
    with pytest.raises(SandboxInfraError):
        UidJailBackend()


@root_only
def test_uidjail_root_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    secret = tmp_path / "secret.txt"
    secret.write_text("ORACLE")
    secret.chmod(0o600)
    tmp_path.chmod(0o755)
    b = UidJailBackend(base=str(tmp_path / "jail"))
    s = b.open_session(CSV)
    try:
        r = s.run("import pandas as pd, os\nprint(int(pd.read_csv('a.csv').y.sum()), os.getuid())")
        assert r.ok and r.stdout.split() == ["6", "65534"]
        assert not s.run(f"print(open({str(secret)!r}).read())").ok
        assert not s.run("print(open('/proc/1/environ').read())").ok
        r = s.run("import os; print(os.environ.get('HF_TOKEN'), sorted(k for k in os.environ if 'TOKEN' in k or 'KEY' in k))")
        assert r.ok and "hf_secret" not in r.stdout and r.stdout.startswith("None")
        assert not s.run("import os; os.setuid(0)").ok
        assert s.run("while True: pass", timeout=1.5).timed_out
        if b.net_isolated:
            assert not s.run("import socket; socket.create_connection(('1.1.1.1', 53), 2)").ok
    finally:
        s.close()
    assert make_sandbox("auto").name  # probe chain works


# ---- concurrency: many sandboxes at once must not run out of threads (EAGAIN) --------------------------------
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from sensorbench.sandbox import _THREAD_ENV  # noqa: E402

GROUPBY = ("import pandas as pd, numpy as np, os\n"
           "df = pd.DataFrame({'k': np.arange(20000) % 7, 'v': np.arange(20000.0)})\n"
           "g = df.groupby('k').v.agg(['mean', 'sum', 'max'])\n"
           "print(len(g), os.environ.get('MALLOC_CONF'), os.environ.get('OMP_NUM_THREADS'))")


def _run_many(backend, n=32):
    def one(_):
        s = backend.open_session(CSV)
        try:
            return s.run(GROUPBY, timeout=60)
        finally:
            s.close()

    with ThreadPoolExecutor(n) as pool:
        results = list(pool.map(one, range(n)))
    for r in results:
        text = r.stdout + r.stderr
        assert "background thread creation failed" not in text and "Resource temporarily unavailable" not in text
        assert r.ok, text
        assert r.stdout.split() == ["7", "background_thread:false", "1"]


def test_32_concurrent_pandas_sandboxes_no_eagain():
    b = make_sandbox("auto")
    try:
        _run_many(b)
    finally:
        b.close()


def test_thread_env_reaches_jail_env():
    env = scrubbed_env("/w")
    assert {k: env[k] for k in _THREAD_ENV} == _THREAD_ENV


@root_only
def test_uidjail_32_concurrent_no_eagain(tmp_path):
    tmp_path.chmod(0o755)
    _run_many(UidJailBackend(base=str(tmp_path / "jail")))
