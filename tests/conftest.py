"""A tiny hand-made dataset, so every expected value in the tests can be computed by hand.

TODAY = 2026-11-15. Default window = 90 days (2026-08-18 .. 2026-11-15).

sku   name              unit S   h     L   demand                          stock (on_hand, on_order)
T-01  פאזל 500 חלקים    40  100 0.25  4   2 every day                      5, 2
T-02  פאזל 1000 חלקים   40  100 0.25  10  1 every day                      10, 0   (position == ROP)
T-03  בובה              20  100 0.25  9   2 every other day, 0 between     14, 0   (mean 1, std 1)
T-04  מכונית            50  100 0.20  4   2 every day                      3, 50   (covered by on_order)
T-05  רובוט             100 100 0.25  5   3 every day since 2026-11-06     4, 0    (10 days of history)
T-06  יו-יו             9   100 0.25  14  none                             0, 0    (no demand)
T-07  סביבון            10  100 0.25  7   1 a day, 4 a day in last 14 days 500, 0  (seasonal shift)
"""

from datetime import date, timedelta

import pandas as pd
import pytest

from src import tools

TODAY = date(2026, 11, 15)
START = date(2026, 5, 20)


def _days(first: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((TODAY - first).days + 1)]


@pytest.fixture(autouse=True)
def tiny_data(tmp_path, monkeypatch):
    items = pd.DataFrame([
        ("T-01", "פאזל 500 חלקים", "פאזלים", 40.0, 100.0, 0.25, 4, "2026-05-20"),
        ("T-02", "פאזל 1000 חלקים", "פאזלים", 40.0, 100.0, 0.25, 10, "2026-05-20"),
        ("T-03", "בובה", "בובות", 20.0, 100.0, 0.25, 9, "2026-05-20"),
        ("T-04", "מכונית", "רכבים", 50.0, 100.0, 0.20, 4, "2026-05-20"),
        ("T-05", "רובוט", "אלקטרוני", 100.0, 100.0, 0.25, 5, "2026-11-06"),
        ("T-06", "יו-יו", "חוץ", 9.0, 100.0, 0.25, 14, "2026-05-20"),
        ("T-07", "סביבון", "חנוכה", 10.0, 100.0, 0.25, 7, "2026-05-20"),
    ], columns=["sku", "name", "category", "unit_cost", "order_cost", "holding_rate",
                "lead_time_days", "introduced"])
    stock = pd.DataFrame([("T-01", 5, 2), ("T-02", 10, 0), ("T-03", 14, 0), ("T-04", 3, 50),
                          ("T-05", 4, 0), ("T-06", 0, 0), ("T-07", 500, 0)],
                         columns=["sku", "on_hand", "on_order"])
    rows = []
    for d in _days(START):
        back = (TODAY - d).days  # 0 = today
        rows.append((d.isoformat(), "T-01", 2))
        rows.append((d.isoformat(), "T-02", 1))
        if back % 2 == 0:
            rows.append((d.isoformat(), "T-03", 2))
        rows.append((d.isoformat(), "T-04", 2))
        rows.append((d.isoformat(), "T-07", 4 if back < 14 else 1))
    for d in _days(date(2026, 11, 6)):
        rows.append((d.isoformat(), "T-05", 3))
    demand = pd.DataFrame(rows, columns=["date", "sku", "qty"])

    items.to_csv(tmp_path / "items.csv", index=False)
    stock.to_csv(tmp_path / "stock.csv", index=False)
    demand.to_csv(tmp_path / "demand.csv", index=False)
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    return tmp_path
