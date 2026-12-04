"""sci_libs tool description (stateful V2), 16/20 tool-call limits, build_sft_mix rewrite, libs inside the jail."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench import prompts
from sensorbench.env import calls_left, reminder_line, tool_schema, with_reminder
from sensorbench.eval import run_eval
from sensorbench.scripts import build_sft_mix as b
from sensorbench.tests.test_build_sft_mix import old_row

HAVE_LIBS = all(importlib.util.find_spec(m) for m in ("scipy", "statsmodels", "sklearn"))


def test_v2_description_text_and_schema():
    d = prompts.TOOL_DESCRIPTION_STATEFUL_V2
    for lib in ("pandas", "numpy", "scipy", "statsmodels", "scikit-learn", "persist"):
        assert lib in d
    assert prompts.TOOL_DESCRIPTION_STATEFUL not in d and "scipy" not in prompts.TOOL_DESCRIPTION_STATEFUL
    assert tool_schema(True, True)[0]["function"]["description"] == d
    assert tool_schema(True)[0]["function"]["description"] == prompts.TOOL_DESCRIPTION_STATEFUL
    assert tool_schema(False)[0]["function"]["description"] == prompts.TOOL_DESCRIPTION
    with pytest.raises(ValueError):
        tool_schema(False, True)
    assert "efficient_libs" in prompts.PROMPT_VARIANTS and "scipy" in prompts.PROMPT_VARIANTS["efficient_libs"]


@pytest.mark.parametrize("turns", [12, 16, 20])
def test_env_and_run_eval_reminders_identical(turns):
    # a trace with `turns` tool calls: reminder text per tool result must be identical from env.py and run_eval.py
    r = old_row("a", turns)
    ref = run_eval.add_turn_reminders(r["prompt"], turns, True)
    replies, got = 0, []
    for m in r["prompt"]:
        if m["role"] == "assistant":
            replies += 1
        elif m["role"] == "tool":
            got.append(with_reminder(m["content"], calls_left(replies, turns, True)))
    assert got == [m["content"] for m in ref if m["role"] == "tool"]
    assert got[0].endswith(reminder_line(turns - 1))
    assert got[-1].endswith("[tool calls left: 0] No tool calls left, answer now.")
    assert got[-2].endswith("[tool calls left: 1] This is the last tool call. Answer after it.")
    assert tool_schema(True, True) == b.convert(r, turns, "efficient_libs", True)["tools"]


@pytest.mark.parametrize("turns", [16, 20])
def test_build_sft_mix_rewrite(turns):
    r = old_row("a", 3)
    c = b.convert(r, turns, "efficient_libs", True)
    assert c["prompt"][0]["content"] == prompts.PROMPT_VARIANTS["efficient_libs"]
    assert c["tools"][0]["function"]["description"] == prompts.TOOL_DESCRIPTION_STATEFUL_V2
    ref = run_eval.add_turn_reminders(r["prompt"], turns, True)
    assert [m["content"] for m in c["prompt"][1:]] == [m["content"] for m in ref[1:]]
    assert b.check_t12all(c, turns, "efficient_libs", True) == []
    assert b.check_t12all(c) != []  # not valid as plain t12all
    assert b.convert(old_row("b", turns + 1), turns, "efficient_libs", True) is None


def test_run_eval_flag_parses():
    src = (Path(run_eval.__file__)).read_text()
    assert "--sci_libs" in src and "sci_libs=getattr(args" in src


@pytest.mark.skipif(not HAVE_LIBS, reason="scipy/statsmodels/scikit-learn not installed locally")
def test_libs_import_inside_sandbox():
    from sensorbench.sandbox import make_sandbox
    sb = make_sandbox("auto")
    s = sb.open_session({"a.csv": b"x,y\n1,2\n2,4\n3,7\n"}, stateful=True)
    out = s.run("import scipy.stats as st, statsmodels.api as sm, sklearn.linear_model as lm, pandas as pd\n"
                "d = pd.read_csv('a.csv'); print(round(lm.LinearRegression().fit(d[['x']], d.y).coef_[0], 3),"
                " round(st.pearsonr(d.x, d.y)[0], 3), round(sm.OLS(d.y, sm.add_constant(d.x)).fit().params['x'], 3))", 60.0)
    assert out.ok, out.render()
    assert out.stdout.split()[0] == "2.5"
