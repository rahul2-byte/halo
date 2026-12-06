"""Model code cannot reach the network: the Python guard in every worker and stateless child (F-17), and each
backend's network mode is reported. A real listener runs in the test process; a connection that gets through would
show up as an accepted socket, so these fail if the guard or the namespace stops working."""

import socket

import pytest

from sensorbench.env import run_episode
from sensorbench.sandbox import BwrapBackend, SandboxInfraError, SubprocessBackend, make_sandbox

CSV = {"a.csv": b"x\n1\n"}


@pytest.fixture
def listener():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.setblocking(False)
    yield srv
    srv.close()


def _accepted(srv) -> bool:
    try:
        conn, _ = srv.accept()
    except BlockingIOError:
        return False
    conn.close()
    return True


CONNECT = (
    "import socket\n"
    "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
    "s.settimeout(2)\n"
    "s.connect(('127.0.0.1', {port}))\n"
    "print('connected')\n"
)
CREATE_CONNECTION = (
    "import socket\n"
    "socket.create_connection(('127.0.0.1', {port}), timeout=2)\n"
    "print('connected')\n"
)


def _bwrap():
    try:
        return BwrapBackend()
    except SandboxInfraError as exc:
        pytest.skip(f"bwrap unavailable: {exc}")


BACKENDS = [pytest.param(SubprocessBackend, id="subprocess"), pytest.param(_bwrap, id="bwrap")]


@pytest.mark.parametrize("make", BACKENDS)
@pytest.mark.parametrize("stateful", [False, True])
def test_model_code_cannot_connect(make, stateful, listener):
    port = listener.getsockname()[1]
    sess = make().open_session(CSV, stateful=stateful)
    try:
        for template in (CONNECT, CREATE_CONNECTION):
            r = sess.run(template.format(port=port), timeout=15.0)
            assert not r.ok and "connected" not in r.stdout and r.stderr.strip()
            if make is SubprocessBackend:  # the Python guard, not some other failure, is what refused it
                assert "network access is blocked" in r.stderr
    finally:
        sess.close()
    assert not _accepted(listener), "model code reached the listener"


@pytest.mark.parametrize("make", BACKENDS)
def test_stateless_run_still_runs_and_keeps_exit_codes(make):
    sess = make().open_session(CSV)
    try:
        assert sess.run("print(1 + 1)").stdout.strip() == "2"
        r = sess.run("import sys\nsys.exit(3)")
        assert r.returncode == 3 and not r.ok
        r = sess.run("raise ValueError('boom')")
        assert r.returncode == 1 and "ValueError: boom" in r.stderr
    finally:
        sess.close()


def test_worker_state_survives_with_guard_installed():
    sess = SubprocessBackend().open_session(CSV, stateful=True)
    try:
        assert sess.run("v = 41").ok
        assert sess.run("print(v + 1)").stdout.strip() == "42"
    finally:
        sess.close()


def test_backend_reports_its_network_mode():
    assert SubprocessBackend.network_mode == "python-guard"
    assert SubprocessBackend().network_mode == "python-guard"
    assert make_sandbox("subprocess").network_mode == "python-guard"


def test_pure_episode_records_network_mode():
    def policy(messages, tools):
        return {"content": "<final>\nANSWER\n</final>"}

    sandbox = SubprocessBackend()
    res = run_episode(policy, {"prompt": "q", "answer": {"value": 1}}, sandbox, "/nonexistent", max_turns=1)
    assert res.sandbox_network == "python-guard"


@pytest.mark.parametrize("stateful", [False, True])
def test_a_fresh_import_of_the_socket_base_module_is_refused(stateful, listener):
    port = listener.getsockname()[1]
    sess = SubprocessBackend().open_session(CSV, stateful=stateful)
    try:
        r = sess.run(f"import _socket\n_socket.socket().connect(('127.0.0.1', {port}))\nprint('connected')", timeout=15.0)
    finally:
        sess.close()
    assert not r.ok and "connected" not in r.stdout
    assert "ModuleNotFoundError: import of _socket halted" in r.stderr
    assert not _accepted(listener)


@pytest.mark.parametrize("stateful", [False, True])
def test_the_guard_leaves_pandas_and_the_socket_module_working(stateful):
    sess = SubprocessBackend().open_session(CSV, stateful=stateful)
    try:
        r = sess.run("import pandas as pd, socket\nprint(pd.DataFrame({'a': [1, 2]}).a.sum(), socket.AF_INET > 0)")
    finally:
        sess.close()
    assert r.ok and r.stdout.strip() == "3 True"
