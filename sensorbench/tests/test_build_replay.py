import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench.scripts import build_replay as b


def test_apigen_old_style_converted():
    rec = {"query": "q?", "tools": json.dumps([{"name": "f", "description": "d", "parameters": {
        "x": {"description": "dx", "type": "int"}, "y": {"description": "dy", "type": "str", "default": "a"}}}]),
        "answers": json.dumps([{"name": "f", "arguments": {"x": 1}}])}
    r = b.convert_apigen(rec)
    tools = json.loads(r["tools"])
    assert tools[0]["function"]["parameters"] == {"type": "object", "required": ["x"], "properties": {
        "x": {"type": "integer", "description": "dx"}, "y": {"type": "string", "description": "dy"}}}
    call = r["prompt"][1]["tool_calls"][0]["function"]
    assert call["name"] == "f" and json.loads(call["arguments"]) == {"x": 1}


def test_apigen_unknown_function_dropped():
    rec = {"query": "q", "tools": json.dumps([{"name": "f", "parameters": {}}]),
           "answers": json.dumps([{"name": "g", "arguments": {}}])}
    assert b.convert_apigen(rec) is None


def test_gsm8k_and_chat():
    r = b.convert_gsm8k({"question": "1+1?", "answer": "1+1 = <<1+1=2>>2\n#### 2"})
    assert r["prompt"][1]["content"] == "1+1 = 2\nThe final answer is 2." and r["tools"] is None
    assert b.convert_chat([{"role": "user", "content": "a"}]) is None
    assert b.convert_chat([{"role": "system", "content": "s"}, {"role": "user", "content": "a"},
                           {"role": "assistant", "content": "b"}])["prompt"][0]["role"] == "system"


def test_decon():
    d = b.Decon(["Write a 300+ word summary of the wikipedia page about cats and dogs please"])
    assert d.hit("write a 300+ word summary of the wikipedia page about cats and dogs please!")
    assert not d.hit("something completely different about trains and planes in the morning")


def test_build_deterministic_and_quotas():
    def loader(src):
        for i in range(200):
            yield {"prompt": [{"role": "user", "content": f"{src} {i}"}, {"role": "assistant", "content": "x"}],
                   "tools": None}
    a = b.build(40, {"chat": 0.4, "math": 0.3, "tools": 0.3}, 0, lambda r: 10, None, loader)[0]
    c = b.build(40, {"chat": 0.4, "math": 0.3, "tools": 0.3}, 0, lambda r: 10, None, loader)[0]
    assert a == c and len(a) == 40
    assert sum(r["category"] == "chat" for r in a) == 16
    assert all(r["license"] for r in a)
