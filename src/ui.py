"""Display helpers for the app: Hebrew labels and tables built from the agent's trace.

Pure functions (no Streamlit), so they are tested without running the app.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

TOOL_LABELS = {
    "get_stock": "בדיקת מלאי",
    "get_demand_stats": "סטטיסטיקת ביקוש",
    "inventory_policy": "חישוב מדיניות מלאי (SS, ROP, EOQ)",
    "draft_purchase_request": "טיוטת הזמנה",
}

WARNING_LABELS = {  # short, to fit a table cell; the agent explains them in the answer
    "low_history": "היסטוריה קצרה",
    "seasonal_shift": "קפיצה עונתית",
    "no_demand": "אין ביקוש",
}

POLICY_COLUMNS = {"sku": 'מק"ט', "name": "שם", "on_hand": "במלאי", "on_order": "בהזמנה",
                  "rop": "נקודת הזמנה (ROP)", "recommended_qty": "כמות מומלצת", "warnings": "אזהרות"}
STOCK_COLUMNS = {"sku": 'מק"ט', "name": "שם", "on_hand": "במלאי", "on_order": "בהזמנה",
                 "annual_holding_cost": "עלות החזקה שנתית (₪)"}

SAMPLE_QUESTIONS = {  # short button label -> the full question that is sent
    "📦 מה להזמין היום?": "מה צריך להזמין היום, ובאיזו כמות?",
    "📏 נקודת הזמנה TOY-001": "מה נקודת ההזמנה של TOY-001, ולמה?",
    "🪀 כמה סביבונים יש?": "כמה סביבונים יש במלאי?",
    "💰 עלות החזקת המלאי": "כמה עולה לנו להחזיק את המלאי הנוכחי בשנה?",
    "🔮 ביקוש בחודש הבא?": "מה יהיה הביקוש בחודש הבא?",
}

RTL_CSS = """
<style>
  .stApp, [data-testid="stSidebar"] { direction: rtl; text-align: right; }
  [data-testid="stChatMessage"] { direction: rtl; text-align: right; }
  code, pre, [data-testid="stJson"] { direction: ltr; text-align: left; }
  [data-testid="stDataFrame"] { direction: rtl; }
</style>
"""


def warnings_text(codes: list[str]) -> str:
    return "; ".join(WARNING_LABELS.get(c, c) for c in codes) or "—"


def _table(rows: list[dict], columns: dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "warnings" in df:
        df["warnings"] = df["warnings"].map(warnings_text)
    keep = [c for c in columns if c in df]
    return df[keep].rename(columns=columns)


def tables_from_trace(trace: list[dict]) -> list[tuple[str, pd.DataFrame]]:
    """Tables to show under an answer when a tool returned a list or a single item's numbers.

    Only successful results are shown. Each tool contributes at most its last result, so a retry does not
    show the same table twice.
    """
    latest: dict[str, Any] = {}
    for step in trace:
        result = step.get("result")
        if isinstance(result, dict) and "error" not in result:
            latest[step["tool"]] = result

    tables = []
    policy = latest.get("inventory_policy")
    if policy is not None:
        if "to_order" in policy:
            title = f"להזמנה היום ({policy['count']} פריטים, רמת שירות {round(policy['service_level'] * 100)}%)"
            tables.append((title, _table(policy["to_order"], POLICY_COLUMNS)))
        elif "sku" in policy:
            tables.append((f"מדיניות מלאי: {policy['name']}", _table([policy], POLICY_COLUMNS)))
    stock = latest.get("get_stock")
    if stock is not None and len(stock.get("items", [])) > 1:
        tables.append(("מלאי", _table(stock["items"], STOCK_COLUMNS)))
    return tables


def history_for_agent(messages: list[dict]) -> list[dict]:
    """The chat as plain user/assistant turns for the next request (no traces, to save tokens)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")]
