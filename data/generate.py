"""Generate the synthetic toy-warehouse data (docs/spec.md, section 2).

Run from the repo root:  python data/generate.py
The seed is fixed, so every run writes exactly the same files.

Writes:
  data/items.csv    one row per item
  data/stock.csv    on_hand and on_order per item
  data/demand.csv   daily sales (only days with qty > 0), 2026-05-20 .. 2026-11-15
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TODAY = date(2026, 11, 15)
HISTORY_DAYS = 180
START = TODAY - timedelta(days=HISTORY_DAYS - 1)  # 2026-05-20
SEASON_START = date(2026, 10, 25)  # pre-Hanukkah buying starts
WINDOW = 90  # same default window as get_demand_stats
Z_95 = 1.65
OUT = Path(__file__).resolve().parent

# kind:
#   reorder   regular item, stock set below its ROP (should appear in "what to order")
#   ok        regular item, stock comfortably above ROP
#   covered   warehouse stock low, but on_order lifts the position above ROP
#   seasonal  demand jumps from SEASON_START; *_low = below ROP, *_ok = above
#   new       introduced 10 days before TODAY
#   dead      no sales at all
# (sku suffix, name, category, unit_cost NIS, base daily demand, lead_time_days, kind)
CATALOG: list[tuple[str, str, str, float, float, int, str]] = [
    ("001", "קוביות בנייה 100 חלקים", "בנייה", 45.0, 6.0, 21, "reorder"),
    ("002", "קוביות בנייה 500 חלקים", "בנייה", 120.0, 2.5, 21, "ok"),
    ("003", "ערכת בנייה מגנטית", "בנייה", 160.0, 1.8, 28, "reorder"),
    ("004", "פאזל 500 חלקים", "פאזלים", 35.0, 4.0, 14, "ok"),
    ("005", "פאזל 1000 חלקים", "פאזלים", 49.0, 3.0, 14, "reorder"),
    ("006", "פאזל רצפה לגיל הרך", "פאזלים", 39.0, 2.2, 14, "ok"),
    ("007", "בובת תינוק עם בקבוק", "בובות", 69.0, 3.5, 30, "reorder"),
    ("008", "בית בובות מעץ", "בובות", 290.0, 0.6, 30, "ok"),
    ("009", "בובת אופנה", "בובות", 59.0, 4.5, 30, "covered"),
    ("010", "מכונית מירוץ על שלט", "רכבים", 129.0, 2.0, 28, "reorder"),
    ("011", "סט מכוניות מתכת", "רכבים", 55.0, 5.0, 21, "ok"),
    ("012", "מסלול רכבת עץ", "רכבים", 189.0, 0.9, 28, "ok"),
    ("013", "משחק קופסה משפחתי - מונופול", "משחקי קופסה", 99.0, 1.5, 21, "seasonal_low"),
    ("014", "משחק קופסה - סולמות וחבלים", "משחקי קופסה", 39.0, 2.0, 14, "ok"),
    ("015", "משחק קלפים משפחתי", "משחקי קופסה", 29.0, 3.0, 14, "seasonal_ok"),
    ("016", "שחמט מעץ", "משחקי קופסה", 79.0, 1.0, 21, "ok"),
    ("017", "ערכת צביעה וטושים", "יצירה", 32.0, 7.0, 7, "reorder"),
    ("018", "פלסטלינה 12 צבעים", "יצירה", 25.0, 8.0, 7, "ok"),
    ("019", "ערכת חרוזים לתכשיטים", "יצירה", 42.0, 3.2, 14, "ok"),
    ("020", "ערכת מדען צעיר", "יצירה", 89.0, 1.6, 21, "reorder"),
    ("021", "סביבון עץ צבעוני", "חנוכה", 12.0, 2.0, 21, "seasonal_low"),
    ("022", "ערכת סביבונים לקישוט", "חנוכה", 28.0, 1.2, 21, "seasonal_ok"),
    ("023", "כדור כדורגל מידה 4", "חוץ", 49.0, 3.0, 14, "ok"),
    ("024", "חבל קפיצה", "חוץ", 15.0, 2.5, 7, "ok"),
    ("025", "קורקינט לילדים", "חוץ", 199.0, 1.1, 30, "reorder"),
    ("026", "בועות סבון גדולות", "חוץ", 18.0, 4.0, 7, "ok"),
    ("027", "רעשן לתינוק", "תינוקות", 22.0, 3.0, 14, "ok"),
    ("028", "קוביות רכות לתינוק", "תינוקות", 59.0, 2.0, 21, "ok"),
    ("029", "שטיח פעילות", "תינוקות", 149.0, 0.8, 30, "ok"),
    ("030", "מובייל מוזיקלי למיטה", "תינוקות", 119.0, 0.7, 30, "reorder"),
    ("031", "רובוט מתכנת לילדים", "אלקטרוני", 249.0, 1.5, 30, "new"),
    ("032", "מיקרופון קריוקי", "אלקטרוני", 79.0, 1.4, 28, "ok"),
    ("033", "שעון חכם לילדים", "אלקטרוני", 219.0, 0.9, 30, "ok"),
    ("034", "יו-יו דגם ישן", "חוץ", 9.0, 0.0, 14, "dead"),
    ("035", "קלפי זיכרון", "משחקי קופסה", 25.0, 2.4, 14, "ok"),
    ("036", "בובת כפפה", "בובות", 35.0, 1.3, 21, "ok"),
    ("037", "ערכת רופא לילדים", "בובות", 65.0, 1.9, 21, "ok"),
    ("038", "מטבח צעצוע", "בובות", 349.0, 0.4, 30, "ok"),
    ("039", "דינוזאור על בטריות", "אלקטרוני", 69.0, 2.1, 28, "ok"),
    ("040", "ספר צביעה ענק", "יצירה", 19.0, 5.5, 7, "ok"),
]


def season_factor(d: date) -> float:
    """1.0 before SEASON_START, then a linear ramp to 4.0 at TODAY."""
    if d < SEASON_START:
        return 1.0
    span = (TODAY - SEASON_START).days
    return 1.0 + 3.0 * (d - SEASON_START).days / span


def window_stats(daily: np.ndarray, introduced: date) -> tuple[float, float]:
    """Mean and population std of daily demand over the default window (spec, section 3)."""
    first = max(TODAY - timedelta(days=WINDOW - 1), introduced)
    n = (TODAY - first).days + 1
    tail = daily[-n:]
    return float(tail.mean()), float(tail.std(ddof=0))


def main() -> None:
    rng = np.random.default_rng(SEED)
    days = [START + timedelta(days=i) for i in range(HISTORY_DAYS)]

    item_rows, stock_rows, demand_rows = [], [], []
    for suffix, name, category, unit_cost, base, lead, kind in CATALOG:
        sku = f"TOY-{suffix}"
        introduced = TODAY - timedelta(days=9) if kind == "new" else START
        order_cost = float(rng.choice([80, 120, 150, 200, 250]))
        holding_rate = float(rng.choice([0.20, 0.25, 0.30]))

        daily = np.zeros(HISTORY_DAYS, dtype=int)
        for i, d in enumerate(days):
            if d < introduced or kind == "dead":
                continue
            lam = base * (season_factor(d) if kind.startswith("seasonal") else 1.0)
            daily[i] = rng.poisson(lam)
            if daily[i] > 0:
                demand_rows.append((d.isoformat(), sku, int(daily[i])))

        mean, std = window_stats(daily, introduced)
        rop = mean * lead + Z_95 * std * math.sqrt(lead)
        eoq = math.sqrt(2 * 365 * mean * order_cost / (holding_rate * unit_cost)) if mean > 0 else 0.0

        if kind in ("reorder", "seasonal_low", "new"):
            position = rop * rng.uniform(0.45, 0.9)
            on_order = 0
        elif kind == "covered":
            position = rop * rng.uniform(1.3, 1.6)
            on_order = math.ceil(eoq)
        elif kind == "dead":
            position, on_order = 35, 0
        else:  # ok, seasonal_ok
            position = rop * rng.uniform(1.4, 2.5) + eoq * 0.3
            on_order = 0
        on_hand = max(0, round(position) - on_order)

        item_rows.append((sku, name, category, unit_cost, order_cost, holding_rate, lead,
                          introduced.isoformat()))
        stock_rows.append((sku, on_hand, on_order))

    pd.DataFrame(item_rows, columns=["sku", "name", "category", "unit_cost", "order_cost",
                                     "holding_rate", "lead_time_days", "introduced"]
                 ).to_csv(OUT / "items.csv", index=False)
    pd.DataFrame(stock_rows, columns=["sku", "on_hand", "on_order"]).to_csv(OUT / "stock.csv", index=False)
    pd.DataFrame(demand_rows, columns=["date", "sku", "qty"]).to_csv(OUT / "demand.csv", index=False)
    print(f"items={len(item_rows)} demand_rows={len(demand_rows)} -> {OUT}")


if __name__ == "__main__":
    main()
