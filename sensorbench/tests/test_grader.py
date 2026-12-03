import math

import pytest

from sensorbench.grader import episode_stats, format_ok, grade, normalize_unit, parse_final_answer


def fa(v, u=None):
    import json
    return "FINAL_ANSWER: " + json.dumps({"value": v, "unit": u})


def test_parse_ok_and_surrounding_text():
    assert parse_final_answer("Done.\n" + fa(3) + "\n") == {"value": 3, "unit": None}
    assert parse_final_answer(fa(1.5, "kWh")) == {"value": 1.5, "unit": "kWh"}


@pytest.mark.parametrize("text", [None, "", "no answer", fa(1) + "\n" + fa(1), 'FINAL_ANSWER: {"unit": "C"}',
                                  "FINAL_ANSWER: {bad json}", "FINAL_ANSWER: [1]", "x FINAL_ANSWER: {\"value\": 1}",
                                  'FINAL_ANSWER: {"value": 1} trailing'])
def test_parse_rejects(text):
    assert parse_final_answer(text) is None
    assert not format_ok(text)


def A(v, t, unit=None, tol=0):
    return {"value": v, "type": t, "unit": unit, "tol": tol}


def test_int():
    assert grade({"value": 3, "unit": None}, A(3, "int")) == 1.0
    assert grade({"value": 3.0}, A(3, "int")) == 1.0
    assert grade({"value": 3.5}, A(3, "int")) == 0.0
    assert grade({"value": True}, A(1, "int")) == 0.0
    assert grade({"value": "3"}, A(3, "int")) == 0.0
    assert grade({"value": float("nan")}, A(3, "int")) == 0.0


def test_float_tolerance_and_nonfinite():
    a = A(21.2, "float", tol=0.001)
    assert grade({"value": 21.2005}, a) == 1.0
    assert grade({"value": 21.21}, a) == 0.0
    assert grade({"value": float("nan")}, a) == 0.0
    assert grade({"value": math.inf}, a) == 0.0
    assert grade({"value": True}, A(1.0, "float", tol=0.001)) == 0.0
    assert grade({"value": "21.2"}, a) == 0.0


def test_str_and_list():
    assert grade({"value": "  Pump-7 "}, A("pump-7", "str")) == 1.0
    assert grade({"value": "pump-8"}, A("pump-7", "str")) == 0.0
    assert grade({"value": ["b", "A"]}, A(["a", "b"], "list[str]")) == 1.0
    assert grade({"value": ["a"]}, A(["a", "b"], "list[str]")) == 0.0
    assert grade({"value": "a"}, A(["a"], "list[str]")) == 0.0


def test_timestamp():
    a = A("2025-03-30T01:15:00Z", "timestamp")
    assert grade({"value": "2025-03-30T01:15:00Z"}, a) == 1.0
    assert grade({"value": "2025-03-30T03:15:00+02:00"}, a) == 1.0
    assert grade({"value": "2025-03-30T01:15:01Z"}, a) == 0.0
    assert grade({"value": "2025-03-30T01:15:00"}, a) == 0.0  # naive is ambiguous
    assert grade({"value": 5}, a) == 0.0


def test_units():
    a = A(5.0, "float", "kWh", 0.001)
    assert grade({"value": 5.0, "unit": "kwh"}, a) == 1.0
    assert grade({"value": 5.0, "unit": "MWh"}, a) == 0.0
    assert grade({"value": 5.0, "unit": None}, a) == 1.0
    assert normalize_unit("°C") == normalize_unit("degC") == normalize_unit("C") == "c"
    assert grade({"value": 5.0, "unit": "degC"}, A(5.0, "float", "°C", 0.001)) == 1.0


def test_none_and_bad_answer():
    assert grade(None, A(1, "int")) == 0.0
    assert grade({"value": 1}, None) == 0.0
    assert grade({"value": 1}, A(1, "weird")) == 0.0


def test_stats():
    msgs = [{"role": "assistant", "content": "", "tool_calls": [{}, {}]}, {"role": "tool", "content": "Error: x"},
            {"role": "tool", "content": "ok"}]
    assert episode_stats(msgs) == {"n_tool_calls": 2, "n_errors": 1}


def test_unit_aliases_m3h_mms():
    ans = {"value": 12.5, "type": "float", "unit": "m3/h"}
    for u in ("m3/h", "m\u00b3/h", "m^3/h", "M3/H", "m3/hr"):
        assert grade({"value": 12.5, "unit": u}, ans) == 1.0
    assert grade({"value": 12.5, "unit": "kPa"}, ans) == 0.0
    ans2 = {"value": 3.0, "type": "float", "unit": "mm/s"}
    for u in ("mm/s", "mm/sec", "MM/S"):
        assert grade({"value": 3.0, "unit": u}, ans2) == 1.0
    assert grade({"value": 3.0, "unit": "m/s"}, ans2) == 0.0
