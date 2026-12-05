"""carry_reasoning keeps every assistant reasoning block since the last user message (the eval's keep_reasoning)."""

from halo.environments.episodes.messages import Message, engine_view

CALL = [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}]


def _thinking_of(view):
    return [m.thinking for m in view]


def test_carry_keeps_reasoning_of_all_turns_since_last_user_message():
    msgs = [
        Message.user("q1"),
        Message.assistant("", thinking="R1", tool_calls=CALL),
        Message.tool("out1", tool_call_id="c1", name="run_python"),
        Message.assistant("", thinking="R2", tool_calls=CALL),
        Message.tool("out2", tool_call_id="c1", name="run_python"),
        Message.assistant("done", thinking="R3"),
    ]
    assert _thinking_of(engine_view(msgs, carry_reasoning=True)) == [None, "R1", None, "R2", None, "R3"]


def test_carry_drops_reasoning_from_before_the_last_user_message():
    msgs = [
        Message.user("q1"),
        Message.assistant("a1", thinking="OLD"),
        Message.user("q2"),
        Message.assistant("", thinking="NEW", tool_calls=CALL),
        Message.tool("out", tool_call_id="c1", name="run_python"),
    ]
    assert _thinking_of(engine_view(msgs, carry_reasoning=True)) == [None, None, None, "NEW", None]


def test_no_carry_drops_every_reasoning_block():
    msgs = [Message.user("q"), Message.assistant("", thinking="R1", tool_calls=CALL), Message.tool("out", tool_call_id="c1", name="run_python")]
    assert _thinking_of(engine_view(msgs, carry_reasoning=False)) == [None, None, None]
