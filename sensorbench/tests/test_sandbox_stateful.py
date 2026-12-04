"""Stateful (notebook-style) sandbox sessions: one persistent worker per session."""
import os
import time

import pytest

from sensorbench import prompts
from sensorbench.env import tool_schema
from sensorbench.sandbox import (SESSION_RESTARTED_TEXT, BwrapBackend, SandboxInfraError, SubprocessBackend,
                                 UidJailBackend, tool_message)

CSV = {"a.csv": b"x,y\n1,2\n3,4\n"}


def _bwrap():
    try:
        return BwrapBackend()
    except SandboxInfraError as exc:
        pytest.skip(f"bwrap unavailable: {exc}")


def _uidjail():
    try:
        b = UidJailBackend()
    except SandboxInfraError as exc:
        pytest.skip(f"uidjail unavailable: {exc}")
    return b


@pytest.fixture(params=["subprocess", "bwrap", "uidjail"])
def backend(request):
    return {"subprocess": SubprocessBackend, "bwrap": _bwrap, "uidjail": _uidjail}[request.param]()


@pytest.fixture
def sess(backend):
    s = backend.open_session(CSV, stateful=True)
    yield s
    s.close()


def test_state_persists(sess):
    r = sess.run("import pandas as pd\ndf = pd.read_csv('a.csv')\nprint(len(df))")
    assert r.ok and r.stdout.strip() == "2" and not r.session_restarted
    r = sess.run("def f(v):\n    return v * 2\nprint(int(df.y.sum()) + f(1))")
    assert r.ok and r.stdout.strip() == "8"
    r = sess.run("print(pd.__name__, df.shape)")  # imports and frames survive
    assert r.ok and r.stdout.strip() == "pandas (2, 2)"


def test_exception_keeps_state_and_traceback_style(sess):
    sess.run("v = 41")
    r = sess.run("raise ValueError('boom')")
    assert not r.ok and r.returncode == 1 and not r.session_restarted
    assert r.stderr.startswith("Traceback (most recent call last):") and "ValueError: boom" in r.stderr
    assert 'File "<string>", line 1' in r.stderr and "_WORKER" not in r.stderr and "read_exact" not in r.stderr
    assert tool_message(r).startswith("Error: ")
    assert sess.run("print(v + 1)").stdout.strip() == "42"
    r = sess.run("def broken(:\n  pass")
    assert not r.ok and "SyntaxError" in r.stderr
    r = sess.run("print(undefined_name)")
    assert "NameError" in r.stderr


def test_stdout_and_stderr_split(sess):
    r = sess.run("import sys\nprint('out')\nprint('err', file=sys.stderr)")
    assert r.stdout == "out\n" and r.stderr == "err\n"
    assert sess.run("pass").render() == "(no output — use print() to show values)"


def test_fake_delimiter_and_binary_noise_do_not_break_framing(sess):
    r = sess.run(
        "import os, sys\n"
        "print('\\x00\\x00\\x00\\x10{\"stdout\": \"FAKE\", \"returncode\": 0}')\n"
        "print('=====END=====', '\\x00\\x00\\x00\\x05')\n"
        "sys.stdout.write('\\udcff lone surrogate \\u2603\\n')\n"
        "os.write(1, b'raw bytes to fd 1\\n')\n"
        "os.write(2, b'raw bytes to fd 2\\n')\n"
        "print(input_ok := 1)")
    assert r.ok and "FAKE" in r.stdout and "=====END=====" in r.stdout and "☃" in r.stdout
    assert sess.run("print('still fine')").stdout.strip() == "still fine"
    assert "EOFError" in sess.run("input()").stderr  # stdin is not the control pipe


def test_timeout_restarts_and_loses_state(sess):
    sess.run("keep = 1")
    r = sess.run("while True: pass", timeout=1.5)
    assert r.timed_out and not r.ok and r.session_restarted
    text = tool_message(r)
    assert text.startswith("Error: ") and "time limit" in text and text.endswith(SESSION_RESTARTED_TEXT)
    r = sess.run("print(keep)")
    assert not r.ok and "NameError" in r.stderr and not r.session_restarted
    sess.run("keep = 2")
    assert sess.run("print(keep)").stdout.strip() == "2"  # the fresh worker is itself persistent
    r = sess.run("import time; time.sleep(30)", timeout=1.0)  # wall-clock (not CPU) timeouts too
    assert r.timed_out and r.session_restarted


def test_worker_crash_restarts(sess):
    sess.run("keep = 1")
    r = sess.run("import os; os._exit(3)")
    assert not r.ok and r.session_restarted and "died unexpectedly" in r.render()
    assert r.render().endswith(SESSION_RESTARTED_TEXT)
    assert "NameError" in sess.run("print(keep)").stderr


def test_cpu_limit_is_per_call_not_cumulative(sess):
    for _ in range(4):  # ~1 s of CPU each; a cumulative (timeout+2) limit would have killed the worker
        r = sess.run("t = __import__('time').process_time()\nwhile __import__('time').process_time() - t < 1.0: pass",
                     timeout=5.0)
        assert r.ok and not r.session_restarted, r.render()


def test_output_truncated(sess):
    r = sess.run("print('z'*200000)")
    assert len(r.render()) <= 4000 and "[truncated]" in r.render()
    assert sess.run("print(1)").stdout.strip() == "1"


def test_files_persist_and_close_kills_worker(backend):
    s = backend.open_session(CSV, stateful=True)
    s.run("open('out.txt','w').write('hi')")
    assert s.run("print(open('out.txt').read())").stdout.strip() == "hi"
    pid = s._worker.proc.pid
    s.close()
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not os.path.exists(s.workdir)


def test_memory_cap_and_cwd_isolation_subprocess():
    s = SubprocessBackend().open_session(CSV, stateful=True)
    try:
        r = s.run("x = bytearray(3 * 10**9)")
        assert not r.ok and "MemoryError" in r.render()
        assert s.run("print(1)").stdout.strip() == "1"  # MemoryError is an exception, worker survives
        r = s.run("import os; print(sorted(os.listdir('.')), os.getcwd())")
        assert "a.csv" in r.stdout and s.workdir in r.stdout
        assert os.environ.get("HOME") != s.workdir
        assert s.run("import os; print(os.environ['HOME'], os.environ['OMP_NUM_THREADS'], "
                     "os.environ['MALLOC_CONF'])").stdout.split() == [s.workdir, "1", "background_thread:false"]
        assert "HF_TOKEN" not in s.run("import os; print(sorted(os.environ))").stdout
    finally:
        s.close()


def test_stateful_sessions_are_independent():
    b = SubprocessBackend()
    s1, s2 = b.open_session(CSV, stateful=True), b.open_session(CSV, stateful=True)
    try:
        s1.run("secret = 1")
        assert "NameError" in s2.run("print(secret)").stderr
    finally:
        s1.close(); s2.close()


def test_bwrap_stateful_confinement():
    s = _bwrap().open_session(CSV, stateful=True)
    try:
        assert not s.run("print(open('/etc/passwd').read())").ok
        assert not s.run("import socket; socket.create_connection(('1.1.1.1', 80), 2)").ok
        assert s.run("print(1)").ok
    finally:
        s.close()


def test_default_is_stateless():
    b = SubprocessBackend()
    s = b.open_session(CSV)
    try:
        assert s.stateful is False
        s.run("zzz = 1")
        assert "NameError" in s.run("print(zzz)").stderr
        assert s._worker is None
    finally:
        s.close()


def test_tool_description_and_schema():
    assert tool_schema()[0]["function"]["description"] == prompts.TOOL_DESCRIPTION
    d = tool_schema(stateful=True)[0]["function"]["description"]
    assert d == prompts.TOOL_DESCRIPTION_STATEFUL and "persist between calls" in d and "notebook" in d
    assert "fresh process" in prompts.TOOL_DESCRIPTION


def test_run_episode_stateful_flag():
    from sensorbench.env import run_episode

    opened = []

    class Fake:
        def open_session(self, files, stateful=False):
            opened.append(stateful)
            return SubprocessBackend().open_session(files, stateful=stateful)

    def make_policy():
        steps = iter([
            {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
                "name": "run_python", "arguments": '{"code": "q = 5"}'}}]},
            {"content": "", "tool_calls": [{"id": "2", "type": "function", "function": {
                "name": "run_python", "arguments": '{"code": "print(q)"}'}}]},
            {"content": "done", "tool_calls": None},
        ])
        return lambda messages, tools: next(steps)

    item = {"prompt": "p", "files": None, "answer": None}
    r = run_episode(make_policy(), item, Fake(), ".", stateful=True)
    assert opened == [True] and [m["content"] for m in r.messages if m["role"] == "tool"][-1].strip() == "5"
    opened.clear()
    r = run_episode(make_policy(), item, Fake(), ".")
    assert opened == [False] and "NameError" in [m["content"] for m in r.messages if m["role"] == "tool"][-1]
