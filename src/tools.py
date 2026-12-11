"""The agent's read-only tools (docs/spec.md, section 4.1-4.3).

Every tool returns a JSON-serialisable dict. Bad input returns {"error": "..."}; tools never raise.
All arithmetic (demand stats, SS, ROP, EOQ, holding cost) happens here, not in the model.
The write tool draft_purchase_request (spec 4.4) is added in its own PR.
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"  # tests point this at a fixture
TODAY = date(2026, 11, 15)  # fixed "today" of the dataset (spec, section 1)
Z_BY_SERVICE = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}  # spec, section 3
MIN_DAYS, MAX_DAYS = 7, 180
LOW_HISTORY_DAYS = 30
SEASONAL_RATIO = 1.5
SKU_NUMBER = re.compile(r"^(?:[A-Za-z]+[\s\-_]?)?#?(\d+)$")


# ---------- data access ----------

def _load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three CSVs fresh on every call (they are small, and this avoids stale state)."""
    items = pd.read_csv(DATA_DIR / "items.csv")
    stock = pd.read_csv(DATA_DIR / "stock.csv")
    demand = pd.read_csv(DATA_DIR / "demand.csv")
    demand["date"] = pd.to_datetime(demand["date"]).dt.date
    return items, stock, demand


FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")


def _normalize_he(text: str) -> str:
    """Lower-case, and Hebrew final letters as regular ones: "סביבון" and "סביבונים" share "סביבונ"."""
    return text.lower().translate(FINAL_LETTERS)


def _search_forms(query: str) -> set[str]:
    """The query as typed, and with a Hebrew plural ending (ים / ות) cut from each long word."""
    words = _normalize_he(query).split()
    stems = [w[:-2] if len(w) >= 5 and w.endswith(("ימ", "ות")) else w for w in words]
    return {" ".join(words), " ".join(stems)}


def _resolve(items: pd.DataFrame, query: Any) -> dict:
    """Find one item: exact sku (case-insensitive), then sku number, then part of its name.

    The sku number comes before the name because a bare "12" means TOY-012, even though
    "12" also appears in the name "פלסטלינה 12 צבעים".
    Returns {"row": <Series>} or an error dict.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "sku must be a non-empty string"}
    q = query.strip()
    exact = items[items["sku"].str.upper() == q.upper()]
    if len(exact) == 1:
        return {"row": exact.iloc[0]}
    m = SKU_NUMBER.match(q)  # "SKU-017", "toy 17", "#17", "17" -> the item whose sku number is 17
    if m:
        by_number = items[items["sku"].str.replace(r"\D", "", regex=True).astype(int) == int(m.group(1))]
        if len(by_number) == 1:
            return {"row": by_number.iloc[0]}
    names = items["name"].map(_normalize_he)
    by_name = items[names.map(lambda n: any(form in n for form in _search_forms(q)))]
    if len(by_name) == 1:
        return {"row": by_name.iloc[0]}
    if len(by_name) > 1:
        return {"error": "ambiguous",
                "candidates": [{"sku": r.sku, "name": r.name} for r in by_name.itertuples()]}
    return {"error": f"unknown item: {q}. Call get_stock() with no sku to list all items."}


def _parse_days(days: Any) -> int | dict:
    try:
        d = int(days)
    except (TypeError, ValueError):
        return {"error": f"days must be an integer between {MIN_DAYS} and {MAX_DAYS}"}
    if isinstance(days, bool) or d != float(days) or not MIN_DAYS <= d <= MAX_DAYS:
        return {"error": f"days must be an integer between {MIN_DAYS} and {MAX_DAYS}"}
    return d


def _parse_service_level(service_level: Any) -> float | dict:
    try:
        s = float(service_level)
    except (TypeError, ValueError):
        return {"error": "service_level must be one of 0.90, 0.95, 0.99"}
    if s > 1:  # the model may send 95 instead of 0.95
        s = s / 100
    s = round(s, 2)
    if s not in Z_BY_SERVICE:
        return {"error": "service_level must be one of 0.90, 0.95, 0.99"}
    return s


def _daily_series(demand: pd.DataFrame, sku: str, introduced: date, days: int) -> np.ndarray:
    """Daily demand over the window, zero-filled (spec, section 3)."""
    first = max(TODAY - timedelta(days=days - 1), introduced)
    n = (TODAY - first).days + 1
    series = np.zeros(n)
    rows = demand[(demand["sku"] == sku) & (demand["date"] >= first) & (demand["date"] <= TODAY)]
    for d, qty in zip(rows["date"], rows["qty"]):
        series[(d - first).days] += qty
    return series


def _stats(demand: pd.DataFrame, row: pd.Series, days: int) -> dict:
    s = _daily_series(demand, row["sku"], date.fromisoformat(row["introduced"]), days)
    return {"n_days": len(s),
            "mean_daily": float(s.mean()),
            "std_daily": float(s.std(ddof=0)),
            "total": int(s.sum()),
            "last14_mean": float(s[-14:].mean())}


# ---------- tools ----------

def get_stock(sku: str | None = None) -> dict:
    """On-hand and on-order stock, and annual holding cost of what is on hand (spec 4.1)."""
    items, stock, _ = _load()
    if sku is not None:
        found = _resolve(items, sku)
        if "error" in found:
            return found
        items = items[items["sku"] == found["row"]["sku"]]
    merged = items.merge(stock, on="sku")
    out = []
    for r in merged.itertuples():
        out.append({"sku": r.sku, "name": r.name, "on_hand": int(r.on_hand), "on_order": int(r.on_order),
                    "annual_holding_cost": round(r.on_hand * r.unit_cost * r.holding_rate, 2)})
    return {"items": out,
            "total_annual_holding_cost": round(sum(i["annual_holding_cost"] for i in out), 2)}


def get_demand_stats(sku: str, days: int = 90) -> dict:
    """Mean and std of daily demand for one item over a window (spec 4.2)."""
    d = _parse_days(days)
    if isinstance(d, dict):
        return d
    items, _, demand = _load()
    found = _resolve(items, sku)
    if "error" in found:
        return found
    row = found["row"]
    st = _stats(demand, row, d)
    return {"sku": row["sku"], "days_requested": d, "n_days": st["n_days"],
            "mean_daily": round(st["mean_daily"], 3), "std_daily": round(st["std_daily"], 3),
            "total": st["total"], "last14_mean": round(st["last14_mean"], 3)}


def _policy_for(row: pd.Series, stock_row: pd.Series, demand: pd.DataFrame,
                service_level: float, days: int) -> dict:
    st = _stats(demand, row, days)
    mean, std = st["mean_daily"], st["std_daily"]
    lead = int(row["lead_time_days"])
    z = Z_BY_SERVICE[service_level]
    ss = z * std * math.sqrt(lead)
    rop = mean * lead + ss
    holding = float(row["holding_rate"]) * float(row["unit_cost"])
    eoq = math.sqrt(2 * 365 * mean * float(row["order_cost"]) / holding) if mean > 0 else 0.0
    on_hand, on_order = int(stock_row["on_hand"]), int(stock_row["on_order"])
    position = on_hand + on_order

    warnings = []
    if st["n_days"] < LOW_HISTORY_DAYS:
        warnings.append("low_history")
    if mean == 0:
        warnings.append("no_demand")
    elif st["last14_mean"] >= SEASONAL_RATIO * mean:
        warnings.append("seasonal_shift")

    needs = mean > 0 and position <= rop
    return {"sku": row["sku"], "name": row["name"], "on_hand": on_hand, "on_order": on_order,
            "position": position, "mean_daily": round(mean, 2), "std_daily": round(std, 2),
            "lead_time_days": lead, "z": z, "ss": round(ss, 2), "rop": round(rop, 2),
            "eoq": round(eoq, 2), "needs_reorder": needs,
            "recommended_qty": math.ceil(eoq) if needs else 0, "warnings": warnings}


def inventory_policy(sku: str | None = None, service_level: float = 0.95, days: int = 90) -> dict:
    """SS, ROP, EOQ and the reorder decision, for one item or for all items (spec 4.3)."""
    s = _parse_service_level(service_level)
    if isinstance(s, dict):
        return s
    d = _parse_days(days)
    if isinstance(d, dict):
        return d
    items, stock, demand = _load()
    stock_by_sku = stock.set_index("sku")

    if sku is not None:
        found = _resolve(items, sku)
        if "error" in found:
            return found
        row = found["row"]
        return _policy_for(row, stock_by_sku.loc[row["sku"]], demand, s, d)

    results = [_policy_for(r, stock_by_sku.loc[r["sku"]], demand, s, d) for _, r in items.iterrows()]
    to_order = sorted((r for r in results if r["needs_reorder"]), key=lambda r: r["sku"])
    return {"service_level": s, "checked": len(results), "count": len(to_order), "to_order": to_order}


# ---------- what the model sees ----------

def demand_history(sku: str, days: int = 90) -> dict:
    """Daily demand of one item, zero-filled, for the chart in the app. Not offered to the agent.

    Same window rules as get_demand_stats: days 7..180, starting no earlier than the item's introduction.
    """
    d = _parse_days(days)
    if isinstance(d, dict):
        return d
    items, _, demand = _load()
    found = _resolve(items, sku)
    if "error" in found:
        return found
    row = found["row"]
    introduced = date.fromisoformat(row["introduced"])
    series = _daily_series(demand, row["sku"], introduced, d)
    first = max(TODAY - timedelta(days=d - 1), introduced)
    return {"sku": row["sku"], "name": row["name"],
            "dates": [(first + timedelta(days=i)).isoformat() for i in range(len(series))],
            "qty": [int(x) for x in series]}


FUNCTIONS = {
    "get_stock": get_stock,
    "get_demand_stats": get_demand_stats,
    "inventory_policy": inventory_policy,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_stock",
        "description": ("Current warehouse stock (on_hand, on_order) and the annual holding cost of on-hand units. "
                        "Without sku: all items. Use it to list item names and SKUs."),
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "Item SKU like 'TOY-017', or part of the item name"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_demand_stats",
        "description": "Mean and standard deviation of daily demand for one item over the last `days` days.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "Item SKU like 'TOY-017', or part of the item name"},
            "days": {"type": "integer", "description": "Window length in days, 7-180. Default 90"}},
            "required": ["sku"]}}},
    {"type": "function", "function": {
        "name": "inventory_policy",
        "description": ("Safety stock, reorder point (ROP), EOQ and whether to reorder now, with recommended "
                        "quantity and warnings. Without sku: returns only the items that need reordering. "
                        "Use this for any 'what should we order' question."),
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "Item SKU or part of its name. Omit to check all items"},
            "service_level": {"type": "number", "enum": [0.90, 0.95, 0.99],
                              "description": "Target service level. Default 0.95"},
            "days": {"type": "integer", "description": "Demand window in days, 7-180. Default 90"}},
            "required": []}}},
]
