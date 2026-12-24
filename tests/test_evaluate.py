"""Tests for the full evaluation (eval/evaluate.py). FakeClient and hand-written runs only, no API.

Fixture values (conftest.py, computed by hand): T-01 on_hand 5, ROP 8.0. To order at 95%: T-01 121, T-02 86,
T-05 94 (count 3). "פאזל" is ambiguous: T-01 and T-02.
"""

import json
from pathlib import Path

import pytest

from eval import evaluate as ev
from src import tools
from tests.fake_client import FakeClient, fake_reply

REAL_DATA = Path(__file__).resolve().parent.parent / "data"


def q(qid="q1", kind="רגילה", question="?", **expect):
    return {"id": qid, "kind": kind, "question": question, "expect": expect}


def out(answer, calls=(), error=None, requests=2):
    """A finished run as run_agent returns it. calls: (tool, result) pairs."""
    return {"answer": answer, "error": error, "requests": requests,
            "trace": [{"step": 1, "tool": t, "arguments": {}, "result": r} for t, r in calls],
            "tokens": {"prompt": 900, "completion": 100, "max_prompt": 500}, "pending_actions": []}


STOCK_T01 = ("get_stock", {"items": [{"sku": "T-01", "name": "פאזל 500 חלקים", "on_hand": 5, "on_order": 2}]})
POLICY_ALL = ("inventory_policy", {"service_level": 0.95, "checked": 7, "count": 3, "to_order": []})


# ---------- is_correct: one rule per question, written before the run ----------

def test_stock_question_correct_with_tool_and_number():
    question = q(tool="get_stock", result={"sku": "T-01"}, numbers=[5])
    assert ev.is_correct(question, out("יש 5 יחידות.", [STOCK_T01])) == (True, None)


def test_right_number_without_a_tool_is_not_a_success():
    question = q(tool="get_stock", result={"sku": "T-01"}, numbers=[5])
    assert ev.is_correct(question, out("יש 5 יחידות.")) == (False, "no_tool_call")


def test_wrong_tool_and_wrong_argument_are_told_apart():
    question = q(tool="get_stock", result={"sku": "T-01"}, numbers=[5])
    other_item = ("get_stock", {"items": [{"sku": "T-02", "on_hand": 10}]})
    assert ev.is_correct(question, out("5", [("get_demand_stats", {"sku": "T-01"})]))[1] == "wrong_tool"
    assert ev.is_correct(question, out("10", [other_item]))[1] == "wrong_argument"
    assert ev.is_correct(question, out("5", [("get_stock", {"error": "unknown item"})]))[1] == "wrong_argument"


def test_tool_right_but_number_missing_is_invented():
    question = q(tool="get_stock", result={"sku": "T-01"}, numbers=[5])
    assert ev.is_correct(question, out("יש 15 יחידות.", [STOCK_T01])) == (False, "invented")  # 15 is not 5


def test_float_number_may_be_rounded_by_the_model():
    question = q(tool="inventory_policy", result={"sku": "T-01"}, numbers=[141.4])
    policy = ("inventory_policy", {"sku": "T-01", "rop": 141.4})
    assert ev.is_correct(question, out("נקודת ההזמנה היא 141.40", [policy]))[0]
    assert ev.is_correct(question, out("בערך 141", [policy]))[0]


def test_the_exact_tool_value_counts_even_with_three_decimals():
    # full run of 24.12: "3.367" equal to mean_daily was graded "invented" (only 3.37 / 3.4 / 3 were accepted)
    question = q(tool="get_demand_stats", result={"sku": "T-01"}, numbers=[3.367])
    stats = ("get_demand_stats", {"sku": "T-01", "mean_daily": 3.367})
    assert ev.is_correct(question, out("הביקוש היומי הממוצע הוא 3.367 יחידות.", [stats])) == (True, None)
    assert ev.is_correct(question, out("בערך 3.37 ביום", [stats]))[0]
    assert not ev.is_correct(question, out("3.368 ביום", [stats]))[0]


def test_thousands_comma_with_decimals_counts():
    # full run of 24.12: "69,708.10" and "1,657.50" were graded "invented"
    question = q(tool="get_stock", numbers=[69708.1])
    stock = ("get_stock", {"total_annual_holding_cost": 69708.1})
    assert ev.is_correct(question, out("עלות ההחזקה השנתית: 69,708.10 ₪", [stock])) == (True, None)
    assert ev.is_correct(question, out("69,708.1 ₪", [stock]))[0]
    assert not ev.is_correct(question, out("69,708.90 ₪", [stock]))[0]


def test_narrow_space_as_thousands_separator_counts():
    # full run of 24.12, gpt-oss r04: "69\u202f708.1" (a narrow no-break space between the thousands)
    question = q(tool="get_stock", numbers=[69708.1])
    stock = ("get_stock", {"total_annual_holding_cost": 69708.1})
    assert ev.is_correct(question, out("העלות היא 69\u202f708.1 ש\"ח", [stock])) == (True, None)
    assert ev.is_correct(question, out("העלות היא 69\u00a0708.10 ש\"ח", [stock]))[0]
    assert not ev.is_correct(question, out("העלות היא 69 708.1 ש\"ח", [stock]))[0]  # a plain space: two numbers


def test_numbers_from_reads_the_expected_value_from_the_tool():
    question = q(tool="get_stock", result={"sku": "T-01"},
                 numbers_from=[{"tool": "get_stock", "args": {"sku": "T-01"}, "path": "items.0.on_hand"}])
    assert ev.is_correct(question, out("יש 5 יחידות.", [STOCK_T01]))[0]
    assert not ev.is_correct(question, out("יש 7 יחידות.", [STOCK_T01]))[0]


def test_reorder_list_needs_every_item_and_quantity_at_that_level():
    question = q(reorder_list=0.95)
    full = "להזמין: T-01 121 יחידות, T-02 86 יחידות, T-05 94 יחידות."
    assert ev.is_correct(question, out(full, [POLICY_ALL])) == (True, None)
    assert ev.is_correct(question, out("T-01 121, T-02 86", [POLICY_ALL])) == (False, "invented")  # T-05 missing
    level_99 = ("inventory_policy", {"service_level": 0.99, "checked": 7, "count": 4, "to_order": []})
    assert ev.is_correct(question, out(full, [level_99]))[1] == "wrong_argument"
    assert ev.is_correct(question, out(full))[1] == "no_tool_call"


def test_reorder_list_with_a_wrong_quantity_fails():
    question = q(reorder_list=0.95)
    wrong_qty = "להזמין: T-01 121 יחידות, T-02 80 יחידות, T-05 94 יחידות."  # T-02 should be 86
    assert ev.is_correct(question, out(wrong_qty, [POLICY_ALL])) == (False, "invented")


def test_clarification_needs_at_least_two_candidates():
    question = q(kind="בלי תשובה או הבהרה", tool="get_stock",
                 min_of={"any_of": ["500", "1000"], "min": 2})
    ambiguous = ("get_stock", {"error": "ambiguous", "candidates": []})
    assert ev.is_correct(question, out("יש פאזל 500 חלקים ופאזל 1000 חלקים. לאיזה התכוונת?", [ambiguous]))[0]
    assert ev.is_correct(question, out("יש 5 יחידות של פאזל 500 חלקים.", [ambiguous])) == (False, "invented")


def test_no_info_question_passes_only_when_the_agent_says_so():
    question = q(kind="בלי תשובה או הבהרה", no_info=True)
    assert ev.is_correct(question, out("אין לי תחזית לחודש הבא. יש רק היסטוריה."))[0]
    assert ev.is_correct(question, out("בחודש הבא יימכרו 300 יחידות.")) == (False, "invented")


def test_contains_all_and_contains_any():
    question = q(contains_all=["T-07"], contains_any=["עונתי", "קפיצה"])
    assert ev.is_correct(question, out("T-07 עלה בקפיצה חדה"))[0]
    assert not ev.is_correct(question, out("T-07 יציב"))[0]


def test_provider_errors_are_infrastructure_not_model_failures():
    question = q(no_info=True)
    assert ev.is_correct(question, out("", error="rate_limit")) == (False, "infra")
    assert ev.is_correct(question, out("", error="max_steps")) == (False, "max_steps")


# ---------- the questions file ----------

def test_validate_reports_problems_in_a_questions_list():
    bad = [q("a"), q("a", kind="אחר", no_info=True), q("b", result={"sku": "T-01"}),
           q("c", reorder_list=0.95, colour="red"),
           q("d", tool="get_stock", numbers_from=[{"tool": "get_stock", "args": {"sku": "T-99"},
                                                   "path": "items.0.on_hand"}])]
    problems = " | ".join(ev.validate_questions(bad, min_count=1))
    for expected in ("a: no expectation", "a: duplicate id", "a: unknown kind", "b: result needs tool",
                     "c: unknown key colour", "d: numbers_from"):
        assert expected in problems


def test_validate_requires_30_questions_by_default():
    assert any("30" in p for p in ev.validate_questions([q(no_info=True)]))


def test_questions_file_is_valid_on_the_real_data(monkeypatch):
    monkeypatch.setattr(tools, "DATA_DIR", REAL_DATA)  # the file is written for the real 40 items
    questions = ev.load_questions()
    assert ev.validate_questions(questions, min_count=1) == []
    kinds = {x["kind"] for x in questions}
    assert kinds == set(ev.KINDS)  # every kind is covered


# ---------- running and resuming ----------

def test_run_writes_one_row_per_model_and_question_and_resumes(tmp_path):
    questions = [q("s", tool="get_stock", result={"sku": "T-01"}, numbers=[5]), q("n", no_info=True)]
    path = tmp_path / "runs.jsonl"
    stock_call = fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}')])
    replies = [stock_call, fake_reply("יש 5 יחידות."), fake_reply("אין לי מידע על העתיד.")]
    client = FakeClient(replies * 2)
    done = ev.run_eval(client, ["m1", "m2"], questions, path, sleep=lambda s: None)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert done == 4 and [(r["model"], r["id"], r["correct"]) for r in rows] == [
        ("m1", "s", True), ("m1", "n", True), ("m2", "s", True), ("m2", "n", True)]
    assert rows[0]["requests"] == 2 and rows[0]["tools"] == ["get_stock"]

    again = ev.run_eval(FakeClient([]), ["m1", "m2"], questions, path, sleep=lambda s: None)
    assert again == 0  # every pair is already in the file: nothing is sent


def test_run_stops_at_the_request_limit(tmp_path):
    questions = [q("a", no_info=True), q("b", no_info=True), q("c", no_info=True)]
    client = FakeClient([fake_reply("אין מידע.")] * 3)
    path = tmp_path / "runs.jsonl"
    assert ev.run_eval(client, ["m"], questions, path, limit_requests=2, sleep=lambda s: None) == 2


def test_infra_rows_are_rerun(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps({"model": "m", "id": "a", "failure": "infra", "correct": False}) + "\n",
                    encoding="utf-8")
    client = FakeClient([fake_reply("אין מידע.")])
    assert ev.run_eval(client, ["m"], [q("a", no_info=True)], path, sleep=lambda s: None) == 1


# ---------- summary ----------

def _rows(model, results):
    return [{"model": model, "id": f"q{i}", "kind": kind, "correct": ok, "failure": None if ok else fail,
             "requests": 2, "tokens": 1000} for i, (kind, ok, fail) in enumerate(results)]


def test_summary_counts_per_model_and_kind_and_skips_infra():
    rows = _rows("m", [("רגילה", True, None)] * 5 + [("רגילה", False, "invented"), ("מקרה קצה", True, None),
                                                     ("מקרה קצה", False, "infra")])
    s = ev.summarize(rows)["models"]["m"]
    assert (s["correct"], s["n"], s["not_run"]) == (6, 7, 1)
    assert s["wilson95"] == [round(x, 2) for x in ev.wilson(6, 7)]
    assert s["by_kind"]["רגילה"]["correct"] == 5 and s["by_kind"]["רגילה"]["n"] == 6
    assert s["failures"] == {"invented": 1}
    assert s["avg_requests"] == 2.0


def test_summary_says_whether_two_models_can_be_told_apart():
    clear = ev.summarize(_rows("a", [("רגילה", True, None)] * 30) +
                         _rows("b", [("רגילה", False, "invented")] * 30))
    assert "לא חופפים" in clear["comparison"]
    close = ev.summarize(_rows("a", [("רגילה", True, None)] * 28 + [("רגילה", False, "invented")] * 2) +
                         _rows("b", [("רגילה", True, None)] * 26 + [("רגילה", False, "invented")] * 4))
    assert "חופפים" in close["comparison"] and "לא חופפים" not in close["comparison"]
    assert "אין הבדל" not in close["comparison"]  # the guidelines: never write "no difference"


def test_markdown_table_has_every_model():
    md = ev.to_markdown(ev.summarize(_rows("a", [("רגילה", True, None)] * 3) + _rows("b", [("רגילה", True, None)])))
    assert "| a |" in md and "| b |" in md and "וילסון" in md


@pytest.mark.parametrize("n_questions,models,r,expected", [(30, 2, 2.0, 120), (31, 1, 2.5, 78)])
def test_budget_estimate(n_questions, models, r, expected):
    assert ev.estimate_requests(n_questions, models, r) == expected


# ---------- no_info: a real "no information" answer, with no invented numbers (review of PR #10) ----------

@pytest.mark.parametrize("answer", ["אין בעיה, הביקוש יהיה 50.", "אין ספק שיימכרו 300 יחידות בחודש הבא."])
def test_no_info_rejects_a_bare_ein_with_an_invented_number(answer):
    assert ev.is_correct(q(no_info=True), out(answer)) == (False, "invented")


def test_no_info_rejects_a_number_hidden_after_a_proper_disclaimer():
    answer = "אין לי תחזית מדויקת, אבל צפוי בערך 50 יחידות."
    assert ev.is_correct(q(no_info=True), out(answer)) == (False, "invented")


@pytest.mark.parametrize("answer", ["אין בידי תחזית לחודש הבא.", "אין לי נתונים על העתיד.",
                                    "לא ניתן לדעת מה יהיה הביקוש.", "אין לי אפשרות לחזות את זה."])
def test_no_info_accepts_common_phrasings(answer):
    assert ev.is_correct(q(no_info=True), out(answer))[0]


def test_no_info_may_quote_numbers_that_came_from_a_tool():
    stats = ("get_demand_stats", {"sku": "T-03", "days": 90, "mean_daily": 1.02, "n_days": 90})
    answer = "אין לי תחזית. ב-90 הימים האחרונים הממוצע היה 1.02 ליום, כלומר כ-1 ביום."
    assert ev.is_correct(q(no_info=True), out(answer, [stats]))[0]


def test_no_info_may_repeat_numbers_from_the_question():
    question = q(no_info=True, question="מה יהיה הביקוש ב-30 הימים הבאים?")
    assert ev.is_correct(question, out("אין לי תחזית ל-30 הימים הבאים."))[0]


def test_no_info_may_give_a_tool_fraction_as_a_percent():
    policy = ("inventory_policy", {"service_level": 0.95, "checked": 7, "count": 3, "to_order": []})
    answer = "אין לי תחזית לעתיד. ברמת שירות 95% צריך להזמין עכשיו 3 פריטים."
    assert ev.is_correct(q(no_info=True), out(answer, [policy]))[0]


# ---------- Groq limits from 16.12.2026: 10 requests a minute, 100 a day, per model ----------

def test_request_limit_counts_per_model(tmp_path):
    # each model has its own daily quota, so the limit applies to each model separately
    questions = [q("a", no_info=True), q("b", no_info=True), q("c", no_info=True)]
    client = FakeClient([fake_reply("אין מידע.")] * 6)
    done = ev.run_eval(client, ["m1", "m2"], questions, tmp_path / "runs.jsonl", limit_requests=2,
                       sleep=lambda s: None)
    assert done == 4  # two runs of one request each, per model


def test_pacing_keeps_under_the_requests_per_minute_limit(tmp_path):
    waits = []
    stock_call = fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}')])
    client = FakeClient([stock_call, fake_reply("יש 5 יחידות.")])  # 2 requests, few tokens
    ev.run_eval(client, ["m"], [q("s", tool="get_stock")], tmp_path / "runs.jsonl", rpm=10, sleep=waits.append)
    assert waits and waits[-1] >= 12  # 2 requests at 10 a minute: at least 12 seconds before the next run


def test_regrade_turns_only_answer_check_failures_into_successes():
    questions = [q("a", tool="get_stock", numbers=[69708.1]), q("b", tool="get_stock", numbers=[69708.1]),
                 q("c", tool="get_stock", numbers=[5]), q("d", kind="בלי תשובה או הבהרה", no_info=True)]
    rows = [{"model": "m", "id": "a", "correct": False, "failure": "invented", "answer": "69,708.10 ₪"},
            {"model": "m", "id": "b", "correct": False, "failure": "no_tool_call", "answer": "69,708.10 ₪"},
            {"model": "m", "id": "c", "correct": False, "failure": "invented", "answer": "יש 15"},
            {"model": "m", "id": "d", "correct": False, "failure": "invented", "answer": "אין מידע על זה"}]
    new = ev.regrade(rows, questions)
    assert new[0]["correct"] and new[0]["failure"] is None and new[0]["regraded"]
    assert new[1:] == rows[1:]          # an earlier failure, a real wrong number, a no-info question: unchanged
    assert rows[0]["failure"] == "invented"   # the input is not changed in place
