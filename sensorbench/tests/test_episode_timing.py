"""sb_t0 is stamped once per episode. The environment class only exists inside the image (it needs Halo), so this test
pulls the real _episode_binding source out of env.py with ast and runs it against a stub base class: the code under test
is the shipped code, not a copy."""

import ast
import pathlib
import textwrap
import time
from types import SimpleNamespace

ENV_PY = pathlib.Path(__file__).resolve().parents[1] / "env.py"


def _binding_class():
    src = ENV_PY.read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_episode_binding")
    # The AST segment starts at "def", so the @contextmanager decorator in env.py is added back here.
    body = "    @contextmanager\n" + textwrap.indent(textwrap.dedent(ast.get_source_segment(src, fn)), "    ")
    code = (
        "from contextlib import contextmanager\n"
        "import time\n"
        "from contextvars import ContextVar\n"
        "_ACTIVE_SESSION = ContextVar('active', default=None)\n"
        "class Base:\n"
        "    @contextmanager\n"
        "    def _episode_binding(self, trajectory):\n"
        "        yield\n"
        "class SensorBenchEnv(Base):\n"
        + body + "\n"
    )
    ns: dict = {}
    exec(compile(code, str(ENV_PY), "exec"), ns)  # noqa: S102 - the shipped method, under a stub base
    env = ns["SensorBenchEnv"]()
    env.sandbox = SimpleNamespace(network_mode="uidjail")
    env._session_for = lambda trajectory: None
    return env


def test_the_first_entry_stamps_the_episode_clock():
    env = _binding_class()
    traj = SimpleNamespace(info={"episode_id": 1})
    before = time.time()
    with env._episode_binding(traj):
        pass
    assert before <= traj.info["sb_t0"] <= time.time()


def test_a_later_binding_entry_keeps_the_first_stamp():
    # Each tool batch and the grading enter the binding again; the wall clock must not restart at each entry.
    env = _binding_class()
    traj = SimpleNamespace(info={"episode_id": 1})
    with env._episode_binding(traj):
        pass
    first = traj.info["sb_t0"]
    time.sleep(0.01)
    with env._episode_binding(traj):
        pass
    with env._episode_binding(traj):
        pass
    assert traj.info["sb_t0"] == first, "sb_t0 restarted on a later entry"
    assert traj.info["sb_network"] == "uidjail"
