"""Client deadline for a Modal eval container: it must end before Modal's timeout, which counts from container start."""
import pytest

from sensorbench.eval import deadline as dl

START = 1_000.0
TIMEOUT = 2_700.0  # 45 min


def test_deadline_is_timeout_minus_margin_measured_from_container_start():
    # eval begins 200 s after container start (boot + prefetch): what is left is timeout - margin - 200
    assert dl.client_deadline_s(TIMEOUT, START, now=START + 200) == pytest.approx(2_700 - 240 - 200)


def test_default_margin_is_240_seconds():
    assert dl.DEFAULT_MARGIN_S == 240.0
    assert dl.client_deadline_s(TIMEOUT, START, START) == pytest.approx(TIMEOUT - 240)


def test_boot_time_is_subtracted_not_ignored():
    # the bug: a deadline counted from eval start ignored the ~140 s of boot before it
    from_eval_start = TIMEOUT - 240
    assert dl.client_deadline_s(TIMEOUT, START, now=START + 140) < from_eval_start


def test_the_deadline_ends_margin_seconds_before_modal_kills():
    now = START + 500
    left = dl.client_deadline_s(TIMEOUT, START, now)
    assert now + left + 240 == pytest.approx(START + TIMEOUT)


def test_never_negative_once_past_the_deadline():
    assert dl.client_deadline_s(TIMEOUT, START, now=START + TIMEOUT) == 0.0


def test_cap_can_only_lower_the_deadline():
    derived = dl.client_deadline_s(TIMEOUT, START, START)
    assert dl.client_deadline_s(TIMEOUT, START, START, cap_s=1_500) == 1_500
    assert dl.client_deadline_s(TIMEOUT, START, START, cap_s=99_999) == pytest.approx(derived)


def test_custom_margin():
    assert dl.client_deadline_s(TIMEOUT, START, START, margin_s=60) == pytest.approx(TIMEOUT - 60)


def test_cli_prints_whole_seconds(capsys):
    rc = dl.main(["--container-start", str(START), "--timeout-s", str(TIMEOUT), "--now", str(START + 200)])
    assert rc == 0
    assert capsys.readouterr().out.strip() == str(int(2_700 - 240 - 200))


def test_cli_cap_and_margin(capsys):
    dl.main(["--container-start", str(START), "--timeout-s", str(TIMEOUT), "--now", str(START),
             "--margin-s", "300", "--cap-s", "1200"])
    assert capsys.readouterr().out.strip() == "1200"
