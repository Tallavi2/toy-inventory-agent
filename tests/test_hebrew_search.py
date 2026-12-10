"""Name search in Hebrew: final letters and plurals (found in the first model check, 10.12.2026).

"סביבון" ends with a final nun (ן) and "סביבונים" has a regular nun (נ), so a plain substring search found only
one of the two items for each spelling, and the agent never asked which one was meant.
"""

import pandas as pd
import pytest

from src.tools import get_stock, inventory_policy


@pytest.fixture(autouse=True)
def two_dreidels(tiny_data):
    """Add two items next to the fixture's T-07 "סביבון": a longer singular name and a plural one."""
    items = pd.read_csv(tiny_data / "items.csv")
    extra = pd.DataFrame([("T-08", "סביבון עץ צבעוני", "חנוכה", 12.0, 100.0, 0.25, 21, "2026-05-20"),
                          ("T-09", "ערכת סביבונים לקישוט", "חנוכה", 28.0, 100.0, 0.25, 21, "2026-05-20")],
                         columns=items.columns)
    pd.concat([items, extra]).to_csv(tiny_data / "items.csv", index=False)
    stock = pd.read_csv(tiny_data / "stock.csv")
    pd.concat([stock, pd.DataFrame([("T-08", 10, 0), ("T-09", 10, 0)], columns=stock.columns)]
              ).to_csv(tiny_data / "stock.csv", index=False)


def _candidates(out):
    return {c["sku"] for c in out.get("candidates", [])}


def test_singular_with_final_letter_finds_both_and_asks():
    out = get_stock("סביבון")
    assert out["error"] == "ambiguous" and _candidates(out) == {"T-07", "T-08", "T-09"}  # T-07 is "סביבון"


def test_plural_finds_both_and_asks():
    out = get_stock("סביבונים")
    assert out["error"] == "ambiguous" and _candidates(out) == {"T-07", "T-08", "T-09"}  # T-07 is "סביבון"


def test_more_specific_name_still_finds_one():
    assert get_stock("סביבון עץ")["items"][0]["sku"] == "T-08"
    assert get_stock("ערכת סביבונים")["items"][0]["sku"] == "T-09"


def test_returned_names_keep_their_original_spelling():
    assert get_stock("סביבון עץ")["items"][0]["name"] == "סביבון עץ צבעוני"


def test_other_tools_use_the_same_search():
    assert inventory_policy("סביבונים")["error"] == "ambiguous"


def test_unrelated_word_still_unknown():
    assert "unknown item" in get_stock("משאיות")["error"]
