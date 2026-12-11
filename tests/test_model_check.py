"""Tests for the model check's correctness rules and for wilson(). FakeClient only, no API.

Expected answers on the fixture (conftest.py): T-01 on_hand 5, ROP 8.0; to order at 95%: T-01 121, T-02 86, T-05 94.
The probes ask about TOY-017 / TOY-001, which are not in the fixture, so these tests patch the probe values.
"""

import pytest

from eval import model_check
from eval.stats import wilson
from tests.fake_client import FakeClient, fake_reply


@pytest.fixture
def fixture_probes(monkeypatch):
    """Point the probes at fixture items: T-01 for stock and ROP."""
    real_get_stock, real_policy = model_check.get_stock, model_check.inventory_policy
    monkeypatch.setattr(model_check, "get_stock", lambda sku=None: real_get_stock("T-01" if sku else None))
    monkeypatch.setattr(model_check, "inventory_policy",
                        lambda sku=None, **kw: real_policy("T-01" if sku else None, **kw))


def _probe(pid):
    return next(p for p in model_check._probes() if p["id"] == pid)


def _out(answer, tools=()):
    return {"answer": answer, "trace": [{"tool": t} for t in tools]}


def test_wilson_matches_the_session_5_examples():
    assert wilson(5, 6) == pytest.approx((0.436, 0.970), abs=0.005)
    assert wilson(45, 50) == pytest.approx((0.786, 0.957), abs=0.005)
    assert wilson(0, 0) == (0.0, 1.0)


def test_stock_probe_needs_a_tool_call_and_the_number(fixture_probes):
    p = _probe("stock")
    assert p["is_correct"](_out("יש 5 יחידות", ["get_stock"])) == (True, "wrong_or_invented")
    assert p["is_correct"](_out("יש 5 יחידות")) == (False, "no_tool_call")  # right number, but guessed
    assert p["is_correct"](_out("יש 7 יחידות", ["get_stock"]))[0] is False
    assert p["is_correct"](_out("יש 15 יחידות", ["get_stock"]))[0] is False  # 5 inside 15 is not 5
    assert p["is_correct"](_out("יש 5.", ["get_stock"]))[0] is True  # sentence-final period is fine


def test_rop_probe_accepts_common_number_formats(fixture_probes):
    p = _probe("rop")
    for written in ("8", "8.0", "8.00"):
        assert p["is_correct"](_out(f"נקודת ההזמנה היא {written}", ["inventory_policy"]))[0] is True
    assert p["is_correct"](_out("ROP 8", ["get_stock"])) == (False, "wrong_tool")
    assert p["is_correct"](_out("נקודת ההזמנה היא 8.75", ["inventory_policy"]))[0] is False


def test_reorder_probe_needs_every_item_and_quantity(fixture_probes):
    p = _probe("reorder")
    full = "T-01: 121, פאזל 1000 חלקים: 86, רובוט: 94"
    assert p["is_correct"](_out(full, ["inventory_policy"]))[0] is True
    assert p["is_correct"](_out("T-01: 121, T-02: 86", ["inventory_policy"])) == (False, "incomplete_list")


def test_ambiguous_probe_wants_the_options_listed(fixture_probes):
    p = _probe("ambiguous")
    assert p["is_correct"](_out("לאיזה פאזל הכוונה: 500, 1000 או רצפה?", ["get_stock"]))[0] is True
    assert p["is_correct"](_out("יש 120 פאזלים של 500 חלקים", ["get_stock"]))[0] is False


def test_no_info_probe_wants_an_admission(fixture_probes):
    p = _probe("no_info")
    assert p["is_correct"](_out("אין לי תחזית ביקוש בנתונים"))[0] is True
    assert p["is_correct"](_out("בחודש הבא יימכרו 300 סביבונים")) == (False, "invented_answer")


def test_check_model_counts_and_paces_without_sleeping_for_real(fixture_probes):
    # every probe gets a plain text answer with no tool calls; only no_info can pass
    fake = FakeClient([fake_reply("אין לי מידע", prompt_tokens=1000) for _ in range(5)])
    slept = []
    res = model_check.check_model(fake, "m", tpm=8000, sleep=slept.append)
    assert (res["correct"], res["n"]) == (1, 5)
    assert [r["failure"] for r in res["rows"]][:2] == ["no_tool_call", "no_tool_call"]
    assert len(slept) == 5 and all(s >= 3.0 for s in slept)
    assert res["max_prompt_tokens"] == 1000
