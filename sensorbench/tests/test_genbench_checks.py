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


def test_mmlu_pro():
    assert c.mmlu_pro_letter("reasoning...\nAnswer: J") == "J"
    assert c.mmlu_pro_letter("The answer is (C).") == "C"
    assert c.mmlu_pro_letter("Answer: B\nwait, Answer: **H**") == "H"
    assert c.mmlu_pro_letter(" E ") == "E"
    assert c.mmlu_pro_letter("A good guess is no answer") is None


def test_paired_bootstrap_and_flag():
    from sensorbench.genbench import compare_v2 as cv
    lo, hi = cv.paired_bootstrap([1.0] * 50, [1.0] * 50)
    assert lo == hi == 0
    base = [{"task": "t", "id": str(i), "score": 1.0} for i in range(100)]
    cand = [{"task": "t", "id": str(i), "score": 1.0 if i >= 10 else 0.0} for i in range(100)]
    r = cv.compare(base, cand)["t"]
    assert r["diff"] == -10.0 and r["flag_drop"] and r["ci_excludes_zero_below"]
    assert r["ci95"][0] < -10 < r["ci95"][1] < 0


def test_seeded_subset_is_stable():
    import importlib.util, sys
    if importlib.util.find_spec("huggingface_hub") is None:
        return
    from sensorbench.genbench import run_v2
    xs = list(range(541))
    s1, s2 = run_v2.seeded_subset(xs, 200), run_v2.seeded_subset(xs, 200)
    assert s1 == s2 and len(s1) == 200 and s1 == sorted(s1)
