"""Subprocess helper for test_env_t12.py: drives SensorBenchEnv through reset/step with a fake sandbox.

Halo's heavy deps (torch, ray, ...) are absent on CPU boxes; missing third-party modules are stubbed so the env's own
turn logic runs. In the Halo image nothing is missing and no stub is used. Prints one JSON line.
"""
import importlib.abc
import importlib.machinery
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if not name.startswith(("sensorbench", "halo", "_")):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = MagicMock()
        m.__path__, m.__spec__, m.__name__ = [], spec, spec.name
        return m

    def exec_module(self, m):
        pass


sys.meta_path.append(_Stub())
from sensorbench import env as sbenv, prompts  # noqa: E402

if not sbenv.HALO_AVAILABLE:
    print(json.dumps({"unavailable": True}))
    raise SystemExit(0)


class Result:
    ok = True

    def render(self):
        return "42"


class Session:
    def run(self, code, timeout=10):
        return Result()

    def close(self):
        pass


class Sandbox:
    name = "fake"

    def open_session(self, files, stateful=False):
        return Session()

    def close(self):
        pass


def call(i):
    return [{"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}]


def make(**kw):
    return sbenv.SensorBenchEnv(data_root=str(ROOT), sandbox=Sandbox(), **kw)


out = {}
# defaults: unchanged
e = make()
out["default"] = {"max_turns": e.max_turns, "system_is_default": e.system_prompt == prompts.SYSTEM_PROMPT,
                  "tool_turns": e.tool_turns}
# t12-style with 3 tool turns
e = make(max_turns=3, turn_reminder=True, final_answer_on_limit=True, prompt_variant="efficient")
out["t"] = {"max_turns": e.max_turns, "system_is_efficient": e.system_prompt == prompts.SYSTEM_PROMPT_EFFICIENT}
ids, _ = e.reset(["q"], [{"files": {}, "answer": {"value": 3, "type": "int", "unit": None, "tol": 0}}])
eid = ids[0]
tool_texts, last_roles = [], []
for i in range(3):
    st = e.step([eid], [""], [{"tool_calls": call(i), "finish_reason": "stop"}])[0]
    tool_texts.append([m.content for m in st.trajectory.messages if m.role == "tool"][-1])
    last_roles.append((st.done, st.trajectory.messages[-1].role, st.trajectory.messages[-1].content))
# forced turn: tool call is dropped, no execution; text-only answer is graded
st = e.step([eid], ['FINAL_ANSWER: {"value": 3, "unit": null}'], [{"finish_reason": "stop"}])[0]
out["t"].update(tool_texts=tool_texts, last=last_roles, done=st.done, completed=bool(st.info.get("completed")),
                final=st.trajectory.info.get("final_response"))
out["t"]["components"] = st.trajectory.info.get("reward_components")
out["t"]["invalid"] = bool(st.trajectory.info.get("episode_invalid"))
# forced turn with tool call: dropped
e2 = make(max_turns=1, final_answer_on_limit=True)
ids, _ = e2.reset(["q"], [{"files": {}, "answer": {"value": 3, "type": "int", "unit": None, "tol": 0}}])
e2.step(ids, [""], [{"tool_calls": call(0), "finish_reason": "stop"}])
st = e2.step(ids, ["x"], [{"tool_calls": call(1), "finish_reason": "stop"}])[0]
out["forced_with_call"] = {"n_tool_msgs": sum(m.role == "tool" for m in st.trajectory.messages),
                           "last_has_calls": bool(st.trajectory.messages[-1].tool_calls)}
# no-answer shaping (c3): forced final reply with no FINAL_ANSWER line vs a wrong answer, same tool use
GOLD = {"files": {}, "answer": {"value": 3, "type": "int", "unit": None, "tol": 0}}
na = {}
for name, final in (("no_answer", "I could not finish."), ("wrong", 'FINAL_ANSWER: {"value": 4, "unit": null}'),
                    ("right", 'FINAL_ANSWER: {"value": 3, "unit": null}')):
    e3 = make(max_turns=1, final_answer_on_limit=True, efficiency_tool_call_penalty=0.01,
              efficiency_overlong_penalty=0.2, no_answer_penalty=0.2)
    ids, _ = e3.reset(["q"], [dict(GOLD)])
    e3.step(ids, [""], [{"tool_calls": call(0), "finish_reason": "stop"}])
    st = e3.step(ids, [final], [{"finish_reason": "stop"}])[0]
    na[name] = {"components": st.trajectory.info.get("reward_components"), "reward": st.reward,
                "answered": e3.rollout_metrics(st.trajectory).get("outcome/answered")}
out["no_answer"] = na
print(json.dumps(out))
