"""Tests for the three read-only tools (spec 4.1-4.3).

Expected values are computed by hand from the formulas in docs/spec.md, section 3, on the
fixture in conftest.py. Each tool has at least one test from each of the five categories of
session 8: normal, boundary, missing/empty, invalid, business rule.
"""

import json

import pytest

from src.tools import FUNCTIONS, TOOL_SCHEMAS, get_demand_stats, get_stock, inventory_policy

# ---------- get_stock (spec 4.1) ----------

def test_stock_normal_one_item_by_sku_any_case():
    out = get_stock("t-01")
    assert out["items"] == [{"sku": "T-01", "name": "פאזל 500 חלקים", "on_hand": 5, "on_order": 2,
                             "annual_holding_cost": 50.0}]  # 5 * 40 * 0.25


def test_stock_all_items_and_total_holding_cost():
    out = get_stock()
    assert len(out["items"]) == 7
    # 50 + 100 + 70 + 30 + 100 + 0 + 1250
    assert out["total_annual_holding_cost"] == 1600.0


def test_stock_by_unique_part_of_name():
    assert get_stock("רובו")["items"][0]["sku"] == "T-05"


def test_stock_by_sku_number_written_differently():
    assert get_stock("SKU-7")["items"][0]["sku"] == "T-07"


def test_stock_bare_number_matches_sku_number_before_name():
    # "5" appears in the name "פאזל 500 חלקים" (T-01), but a bare number means sku T-05.
    # Found in review of PR #2 (get_stock("12") returned "פלסטלינה 12 צבעים" instead of TOY-012).
    assert get_stock("5")["items"][0]["sku"] == "T-05"


def test_stock_ambiguous_name_lists_candidates():
    out = get_stock("פאזל")
    assert out["error"] == "ambiguous"
    assert {c["sku"] for c in out["candidates"]} == {"T-01", "T-02"}


def test_stock_unknown_item_is_error_not_exception():
    assert "unknown item" in get_stock("משאית")["error"]


def test_stock_empty_string_is_error():
    assert "error" in get_stock("   ")


# ---------- get_demand_stats (spec 4.2) ----------

def test_demand_normal_alternating_mean_1_std_1():
    out = get_demand_stats("T-03")
    assert (out["n_days"], out["mean_daily"], out["std_daily"], out["total"]) == (90, 1.0, 1.0, 90)


def test_demand_new_item_counts_only_days_since_introduced():
    out = get_demand_stats("T-05")
    assert out["n_days"] == 10 and out["mean_daily"] == 3.0


def test_demand_no_sales_is_zero_not_error():
    out = get_demand_stats("T-06")
    assert out["mean_daily"] == 0.0 and out["total"] == 0


@pytest.mark.parametrize("days", [7, 180])
def test_demand_days_at_the_edges_are_allowed(days):
    assert get_demand_stats("T-01", days=days)["n_days"] == days


@pytest.mark.parametrize("days", [6, 181, "abc", True, 30.5, None])
def test_demand_days_out_of_range_or_wrong_type_is_error(days):
    assert "error" in get_demand_stats("T-01", days=days)


def test_demand_missing_sku_is_error():
    assert "error" in get_demand_stats(None)


# ---------- inventory_policy (spec 4.3) ----------

def test_policy_normal_constant_demand():
    out = inventory_policy("T-01")
    # mean 2, std 0 -> SS 0; ROP = 2*4 = 8; position 5+2 = 7 <= 8
    # EOQ = sqrt(2 * 730 * 100 / (0.25*40)) = sqrt(14600) = 120.83 -> 121
    assert out["ss"] == 0.0 and out["rop"] == 8.0 and out["position"] == 7
    assert out["eoq"] == 120.83 and out["needs_reorder"] is True and out["recommended_qty"] == 121
    assert out["warnings"] == []


def test_policy_boundary_position_equal_to_rop_reorders():
    out = inventory_policy("T-02")
    # ROP = 1*10 = 10, position 10 -> reorder; EOQ = sqrt(2*365*100/10) = 85.44 -> 86
    assert out["rop"] == 10.0 and out["position"] == 10
    assert out["needs_reorder"] is True and out["recommended_qty"] == 86


def test_policy_safety_stock_with_variability():
    out = inventory_policy("T-03")
    # SS = 1.65 * 1 * sqrt(9) = 4.95; ROP = 1*9 + 4.95 = 13.95; position 14 > 13.95
    assert out["ss"] == 4.95 and out["rop"] == 13.95
    assert out["needs_reorder"] is False and out["recommended_qty"] == 0


def test_policy_business_rule_higher_service_level_changes_decision():
    out = inventory_policy("T-03", service_level=0.99)
    # SS = 2.33 * 1 * 3 = 6.99; ROP = 15.99; position 14 <= 15.99 -> reorder 121
    assert out["z"] == 2.33 and out["rop"] == 15.99
    assert out["needs_reorder"] is True and out["recommended_qty"] == 121


def test_policy_business_rule_on_order_counts_toward_position():
    out = inventory_policy("T-04")
    # on_hand 3 is below ROP 8, but on_order 50 lifts the position to 53
    assert out["position"] == 53 and out["needs_reorder"] is False


def test_policy_new_item_warns_low_history():
    out = inventory_policy("T-05")
    # ROP = 3*5 = 15, position 4; EOQ = sqrt(2*1095*100/25) = 93.59 -> 94
    assert out["warnings"] == ["low_history"]
    assert out["needs_reorder"] is True and out["recommended_qty"] == 94


def test_policy_business_rule_no_demand_never_reorders():
    out = inventory_policy("T-06")
    # position 0 <= ROP 0, but an item nobody buys is never recommended
    assert out["warnings"] == ["no_demand"]
    assert out["needs_reorder"] is False and out["recommended_qty"] == 0


def test_policy_seasonal_shift_warning():
    out = inventory_policy("T-07")
    # window mean = (76*1 + 14*4)/90 = 1.47; last 14 days mean 4 >= 1.5 * 1.47
    assert out["mean_daily"] == 1.47 and "seasonal_shift" in out["warnings"]


def test_policy_all_items_returns_only_items_to_order_sorted():
    out = inventory_policy()
    assert out["checked"] == 7 and out["count"] == 3
    assert [(r["sku"], r["recommended_qty"]) for r in out["to_order"]] == [
        ("T-01", 121), ("T-02", 86), ("T-05", 94)]


def test_policy_all_items_at_99_adds_the_doll():
    out = inventory_policy(service_level=0.99)
    assert [r["sku"] for r in out["to_order"]] == ["T-01", "T-02", "T-03", "T-05"]


def test_policy_service_level_as_percent_is_accepted():
    assert inventory_policy("T-03", service_level=95)["z"] == 1.65


@pytest.mark.parametrize("level", [0.8, 0.5, "high", None])
def test_policy_invalid_service_level_is_error(level):
    assert "error" in inventory_policy("T-01", service_level=level)


def test_policy_unknown_item_is_error():
    assert "unknown item" in inventory_policy("XYZ")["error"]


# ---------- the interface the model sees ----------

def test_every_schema_has_a_function_and_results_are_json():
    assert {s["function"]["name"] for s in TOOL_SCHEMAS} == set(FUNCTIONS)
    for result in (get_stock(), get_demand_stats("T-03"), inventory_policy(), inventory_policy("T-06")):
        json.dumps(result, ensure_ascii=False)


def test_recommended_qty_is_always_whole_and_rounded_up():
    for r in inventory_policy(service_level=0.99)["to_order"]:
        assert isinstance(r["recommended_qty"], int)
        assert 0 <= r["recommended_qty"] - r["eoq"] < 1
