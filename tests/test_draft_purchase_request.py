"""Tests for the write tool draft_purchase_request (spec 4.4).

Uses the tiny_data fixture from conftest.py, so every test starts with an empty data folder
and no purchase_requests.csv. Tests are grouped by the five categories of session 8:
normal, boundary, missing/empty, invalid, business rule.
"""

import pandas as pd
import pytest

from src.tools import FUNCTIONS, WRITE_TOOLS, draft_purchase_request, list_purchase_requests

COLUMNS = ["request_id", "created_at", "sku", "qty", "reason", "status"]


def _rows(data_dir) -> pd.DataFrame:
    """The rows written so far (empty if the file was never created)."""
    path = data_dir / "purchase_requests.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"request_id": str, "sku": str, "reason": str})


# ---------- normal ----------

def test_draft_normal_returns_first_id_and_writes_one_row(tiny_data):
    out = draft_purchase_request("T-01", 121, "מתחת ל-ROP")
    assert out == {"request_id": "PR-0001", "sku": "T-01", "qty": 121, "status": "draft"}
    rows = _rows(tiny_data)
    assert list(rows.columns) == COLUMNS
    assert len(rows) == 1
    row = rows.iloc[0]
    assert (row["request_id"], row["sku"], row["qty"], row["reason"], row["status"]) == (
        "PR-0001", "T-01", 121, "מתחת ל-ROP", "draft")
    assert isinstance(row["created_at"], str) and row["created_at"]


def test_draft_sku_in_any_case(tiny_data):
    assert draft_purchase_request("t-02", 86, "נקודת הזמנה")["sku"] == "T-02"


# ---------- boundary ----------

def test_draft_qty_one_is_accepted(tiny_data):
    assert draft_purchase_request("T-01", 1, "בדיקה")["qty"] == 1


def test_second_draft_gets_next_id(tiny_data):
    draft_purchase_request("T-01", 121, "ראשונה")
    out = draft_purchase_request("T-02", 86, "שנייה")
    assert out["request_id"] == "PR-0002"
    assert list(_rows(tiny_data)["request_id"]) == ["PR-0001", "PR-0002"]


# ---------- missing / empty ----------

@pytest.mark.parametrize("reason", ["", "   ", None])
def test_draft_missing_reason_is_error(tiny_data, reason):
    assert "error" in draft_purchase_request("T-01", 5, reason)


@pytest.mark.parametrize("sku", ["", "   ", None])
def test_draft_missing_sku_is_error(tiny_data, sku):
    assert "error" in draft_purchase_request(sku, 5, "סיבה")


# ---------- invalid ----------

@pytest.mark.parametrize("qty", [0, -3, 2.5, "abc", True, None])
def test_draft_invalid_qty_is_error(tiny_data, qty):
    assert "error" in draft_purchase_request("T-01", qty, "סיבה")


def test_draft_unknown_item_is_error(tiny_data):
    assert "unknown item" in draft_purchase_request("XYZ", 5, "סיבה")["error"]


def test_draft_ambiguous_name_is_error_with_candidates(tiny_data):
    out = draft_purchase_request("פאזל", 5, "סיבה")
    assert out["error"] == "ambiguous"
    assert {c["sku"] for c in out["candidates"]} == {"T-01", "T-02"}


# ---------- business rules ----------

@pytest.mark.parametrize("args", [("XYZ", 5, "סיבה"), ("פאזל", 5, "סיבה"), ("T-01", 0, "סיבה"), ("T-01", 5, "")])
def test_error_writes_nothing(tiny_data, args):
    draft_purchase_request(*args)
    assert not (tiny_data / "purchase_requests.csv").exists()


def test_error_after_a_draft_keeps_the_file_unchanged(tiny_data):
    draft_purchase_request("T-01", 121, "ראשונה")
    before = (tiny_data / "purchase_requests.csv").read_text(encoding="utf-8")
    draft_purchase_request("T-01", -1, "שגויה")
    assert (tiny_data / "purchase_requests.csv").read_text(encoding="utf-8") == before


def test_item_found_by_part_of_name_is_saved_with_its_official_sku(tiny_data):
    out = draft_purchase_request("רובו", 94, "פריט חדש")
    assert out["sku"] == "T-05"
    assert _rows(tiny_data).iloc[0]["sku"] == "T-05"


def test_reason_with_comma_and_quotes_is_saved_as_is(tiny_data):
    reason = 'לפני חנוכה, "עונתי"'
    draft_purchase_request("T-07", 10, reason)
    assert _rows(tiny_data).iloc[0]["reason"] == reason


def test_draft_is_registered_as_a_write_tool(tiny_data):
    # the agent loop must not run it without the user's approval (spec 4.4 and 5.4)
    assert "draft_purchase_request" in FUNCTIONS
    assert "draft_purchase_request" in WRITE_TOOLS


def test_list_drafts_is_empty_before_any_draft(tiny_data):
    assert list_purchase_requests() == {"count": 0, "requests": []}


def test_list_drafts_returns_what_was_written_newest_first(tiny_data):
    draft_purchase_request("T-01", 10, "first")
    draft_purchase_request("T-02", 5, "second")
    out = list_purchase_requests()
    assert out["count"] == 2
    assert [r["request_id"] for r in out["requests"]] == ["PR-0002", "PR-0001"]
    assert out["requests"][1] | {"created_at": None} == {"request_id": "PR-0001", "created_at": None, "sku": "T-01",
                                                         "qty": 10, "reason": "first", "status": "draft"}
