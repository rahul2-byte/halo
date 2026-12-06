"""The traceback the model reads for an uncaught error: a stateless run prints exactly what ``python -I -c <code>`` prints
for the same code, and a stateful run prints the same text. The model sees these in every error recovery turn, so a
change here changes the RL and eval observations."""

import subprocess
import sys

import pytest

from sensorbench.sandbox import SubprocessBackend

CSV = {"a.csv": b"x\n1\n"}

CASES = {
    "zero_division_line_2": "x = 1\n1/0\n",
    "name_error": "print(undefined_name)\n",
    "keyerror_inside_a_function": (
        "import pandas as pd\ndef g(df):\n    return df['nope']\ng(pd.DataFrame({'a': [1]}))\n"
    ),
    "syntax_error": "def (:\n",
    "multi_line_nested_calls": (
        "def inner(v):\n    return v['k']\ndef outer():\n    return inner({})\nouter()\n"
    ),
}


def _plain_stderr(code: str) -> str:
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60).stderr


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("stateful", [False, True], ids=["stateless", "stateful"])
def test_the_model_reads_the_plain_python_traceback(name, stateful):
    code = CASES[name]
    sess = SubprocessBackend().open_session(CSV, stateful=stateful)
    try:
        r = sess.run(code, timeout=60.0)
    finally:
        sess.close()
    assert r.returncode == 1
    assert r.stderr == _plain_stderr(code)


def test_the_boot_text_never_shows_in_a_stateless_traceback():
    r = SubprocessBackend().open_session(CSV).run("def f():\n    return 1 / 0\nf()\n", timeout=60.0)
    assert r.returncode == 1
    assert "_net_blocked" not in r.stderr and "exec(compile" not in r.stderr
