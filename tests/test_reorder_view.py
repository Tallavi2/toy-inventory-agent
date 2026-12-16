"""Stage 2 of the app: the "to order today" view (docs/spec.md, section 7). FakeClient and fixture data only.

Fixture (conftest.py, by hand): to order at 95%: T-01 121, T-02 86, T-05 94. T-05 has 10 days of history
(introduced 2026-11-06, 3 a day). T-03 sells 2 every other day: the last 4 days are 0, 2, 0, 2.
"""

import pytest

from src import config, tools
from src.tools import demand_history, inventory_policy
from src.ui import reorder_table
from tests.test_app import run_app

# ---------- demand_history (for the chart; not an agent tool) ----------

def test_demand_history_fills_days_without_sales_with_zero():
    out = demand_history("T-03", days=7)
    assert out["sku"] == "T-03" and out["name"] == "בובה"
    assert out["dates"][-4:] == ["2026-11-12", "2026-11-13", "2026-11-14", "2026-11-15"]
    assert out["qty"][-4:] == [0, 2, 0, 2]
    assert len(out["dates"]) == len(out["qty"]) == 7


def test_demand_history_starts_when_the_item_was_introduced():
    out = demand_history("T-05", days=30)
    assert out["dates"][0] == "2026-11-06" and out["qty"] == [3] * 10


@pytest.mark.parametrize("sku,days", [("T-99", 30), ("T-01", 3), ("T-01", 500), ("", 30)])
def test_demand_history_bad_input_returns_an_error(sku, days):
    assert "error" in demand_history(sku, days=days)


def test_demand_history_is_not_offered_to_the_agent():
    assert "demand_history" not in tools.FUNCTIONS


# ---------- the table ----------

def test_reorder_table_has_one_selected_row_per_item_to_order():
    df = reorder_table(inventory_policy())
    assert list(df["מק\"ט"]) == ["T-01", "T-02", "T-05"]
    assert list(df["כמות להזמנה"]) == [121, 86, 94]
    assert df["לבחירה"].all()
    assert {"מלאי", "בהזמנה", "נקודת הזמנה (ROP)", "נימוק", "נימוק מלא"} <= set(df.columns)


def test_reorder_reason_explains_the_numbers_and_the_warnings():
    df = reorder_table(inventory_policy()).set_index("מק\"ט")
    assert "7" in df.loc["T-01", "נימוק מלא"] and "8" in df.loc["T-01", "נימוק מלא"]  # position 7, ROP 8
    assert "היסטוריה קצרה" in df.loc["T-05", "נימוק"] and "היסטוריה קצרה" in df.loc["T-05", "נימוק מלא"]
    assert "7" not in df.loc["T-01", "נימוק"]  # on screen the numbers are in their own columns


def test_reorder_table_follows_the_service_level():
    assert list(reorder_table(inventory_policy(service_level=0.99))["מק\"ט"]) == ["T-01", "T-02", "T-03", "T-05"]


def test_empty_policy_gives_an_empty_table():
    assert reorder_table({"to_order": []}).empty


# ---------- the view in the app ----------

VIEW = "📦 להזמנה היום"


@pytest.fixture
def no_model(monkeypatch):
    """The reorder view works without a model connection: everything comes from the tools."""
    monkeypatch.setattr(config, "make_client", lambda: None)
    monkeypatch.setattr(config, "model_choices", list)


def open_view(at):
    at.segmented_control[0].set_value(VIEW).run()
    assert not at.exception
    return at


def test_view_shows_the_table_and_no_chat_box(no_model):
    at = open_view(run_app())
    assert len(at.data_editor) == 1 and len(at.data_editor[0].value) == 3
    assert len(at.chat_input) == 0


def test_view_recalculates_with_the_service_level(no_model):
    at = open_view(run_app())
    at.sidebar.radio[0].set_value(0.99).run()
    assert len(at.data_editor[0].value) == 4


def test_drafts_button_waits_for_the_tool(no_model, monkeypatch):
    monkeypatch.delitem(tools.FUNCTIONS, "draft_purchase_request", raising=False)
    at = open_view(run_app())
    button = next(b for b in at.button if "טיוטות" in b.label)
    assert button.disabled


def test_drafts_button_creates_one_draft_per_selected_row(no_model, monkeypatch):
    calls = []

    def fake_draft(sku, qty, reason):
        calls.append((sku, qty, bool(reason)))
        return {"request_id": f"PR-{len(calls):04d}", "sku": sku, "qty": qty, "status": "draft"}

    monkeypatch.setitem(tools.FUNCTIONS, "draft_purchase_request", fake_draft)
    at = open_view(run_app())
    next(b for b in at.button if "טיוטות" in b.label).click().run()
    assert not at.exception
    assert calls == [("T-01", 121, True), ("T-02", 86, True), ("T-05", 94, True)]
    assert any("PR-0003" in s.value for s in at.success)
