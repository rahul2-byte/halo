from sensorbench.genbench import checks as c


def test_gsm8k():
    assert c.gsm8k_gold("blah #### 1,234") == "1234"
    assert c.last_number("so 3+4=7.\nFinal answer: $1,234.00") == "1234"
    assert c.last_number("it is 5 then 12.5") == "12.5"
    assert c.last_number("no digits") is None


def test_mmlu():
    assert c.mmlu_letter("B") == "B"
    assert c.mmlu_letter("Answer: C") == "C"
    assert c.mmlu_letter("(D) because") == "D"
    assert c.mmlu_letter("zzz") is None


def test_tool():
    gt = [{"f": {"a": [1], "u": ["units", ""]}}]
    assert c.tool_call_ok("f", {"a": 1.0}, gt)
    assert c.tool_call_ok("f", {"a": 1, "u": "Units"}, gt)
    assert not c.tool_call_ok("f", {"a": 2}, gt)
    assert not c.tool_call_ok("g", {"a": 1}, gt)
    assert not c.tool_call_ok("f", {"a": 1, "x": 3}, gt)
    assert not c.tool_call_ok("f", {}, gt)
    sch = c.to_openai_schema({"type": "dict", "properties": {"x": {"type": "float"}}})
    assert sch["properties"]["x"]["type"] == "number"
