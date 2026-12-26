"""Tests for the display helpers (src/ui.py). Real tools on the fixture; no Streamlit, no API."""

from src.tools import get_stock, inventory_policy
from src.ui import THEME_CSS, history_for_agent, kpis, tables_from_trace, warnings_text


def step(tool, result):
    return {"step": 1, "tool": tool, "arguments": {}, "result": result}


def test_reorder_list_becomes_a_hebrew_table():
    [(title, df)] = tables_from_trace([step("inventory_policy", inventory_policy())])
    assert "3 פריטים" in title and "95%" in title
    assert list(df.columns) == ['מק"ט', "שם", "במלאי", "בהזמנה", "נקודת הזמנה (ROP)", "כמות מומלצת", "אזהרות"]
    assert list(df['מק"ט']) == ["T-01", "T-02", "T-05"] and list(df["כמות מומלצת"]) == [121, 86, 94]
    assert df.loc[df['מק"ט'] == "T-05", "אזהרות"].item() == "היסטוריה קצרה"


def test_single_item_policy_is_a_one_row_table():
    [(title, df)] = tables_from_trace([step("inventory_policy", inventory_policy("T-01"))])
    assert "פאזל 500" in title and len(df) == 1 and df["אזהרות"].item() == "—"


def test_stock_table_only_for_more_than_one_item():
    assert tables_from_trace([step("get_stock", get_stock("T-01"))]) == []
    [(title, df)] = tables_from_trace([step("get_stock", get_stock())])
    assert title == "מלאי" and len(df) == 7


def test_errors_and_retries_do_not_make_tables():
    trace = [step("get_stock", {"error": "ambiguous"}), step("inventory_policy", {"error": "bad arguments"})]
    assert tables_from_trace(trace) == []
    retried = [step("inventory_policy", inventory_policy("T-01")), step("inventory_policy", inventory_policy("T-02"))]
    [(title, _)] = tables_from_trace(retried)
    assert "1000" in title  # only the last result


def test_unknown_warning_code_is_shown_as_is():
    assert warnings_text(["something_new"]) == "something_new" and warnings_text([]) == "—"


def test_history_keeps_only_role_and_content():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "trace": [1], "pending": []}]
    assert history_for_agent(msgs) == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


def test_kpis_from_the_tools():
    cards = kpis(inventory_policy(), get_stock())
    assert [c["num"] for c in cards] == ["3", "1", "301", "1,600 ₪"]  # T-05 has the only warning
    assert "95%" in cards[0]["sub"]


def test_markdown_in_answers_is_right_to_left_with_bullets_on_the_right():
    # live app, 26.12.2026: bulleted lists in answers showed left to right, bullets on the left
    css = THEME_CSS
    assert '[data-testid="stMarkdownContainer"]' in css
    rule = css[css.index('[data-testid="stMarkdownContainer"]'):].split("}")[0]
    assert "direction: rtl" in rule and "text-align: right" in rule
    assert "padding-inline-start" in css
