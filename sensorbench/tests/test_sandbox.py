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
            "import os; print(os.listdir(os.path.expanduser('/home/' + os.listdir('/home')[0]) + '/Project'))",
            "open('/usr/evil','w').write('x')",
        ]:
            r = s.run(code)
            assert not r.ok, code
            assert "ORACLE" not in r.render()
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
