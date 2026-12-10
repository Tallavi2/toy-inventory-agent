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
    "📏 נקודת הזמנה לקוביות": "מה נקודת ההזמנה של TOY-001, ולמה?",
    "🪀 כמה סביבונים יש?": "כמה סביבונים יש במלאי?",
    "💰 עלות החזקת המלאי": "כמה עולה לנו להחזיק את המלאי הנוכחי בשנה?",
    "🔮 ביקוש בחודש הבא?": "מה יהיה הביקוש בחודש הבא?",
}

# Design: "toy blocks". Crayon colours on a faint lavender page; the KPI blocks are the one bold element,
# everything else stays quiet. Varela Round for headings, Assistant for text (both support Hebrew).
PALETTE = {"ink": "#2B2A4C", "page": "#FBFAFF", "coral": "#EF476F", "mustard": "#FFC43D",
           "teal": "#1B9AAA", "blue": "#4D7CFE", "mint": "#06D6A0", "lilac": "#EEF0FF"}

THEME_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Varela+Round&family=Assistant:wght@400;600;700&display=swap');
  :root { --ink:#2B2A4C; --page:#FBFAFF; --coral:#EF476F; --mustard:#FFC43D; --teal:#1B9AAA;
          --blue:#4D7CFE; --mint:#06D6A0; --lilac:#EEF0FF; }
  [data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"],
  [data-testid="stSidebarUserContent"] { direction: rtl; text-align: right; }
  /* RTL on the content areas only. On the page or sidebar containers it breaks how Streamlit
     slides the sidebar closed on mobile, so the sidebar stays on the left. */
  [data-testid="stSidebar"][aria-expanded="false"] { visibility: hidden; }
  .stApp { background: var(--page); color: var(--ink); font-family: 'Assistant', sans-serif; }
  .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea { font-family: 'Assistant', sans-serif; }
  /* not span/div: Streamlit draws its icons with a ligature font on spans */
  h1, h2, h3, .toy-hero h1, .toy-block .num { font-family: 'Varela Round', 'Assistant', sans-serif !important; }
  [data-testid="stSidebar"] { background: var(--lilac); border-left: 3px solid var(--ink); }
  [data-testid="stSidebar"] h2 { color: var(--ink); }
  code, pre, [data-testid="stJson"] { direction: ltr; text-align: left; font-family: ui-monospace, monospace; }
  [data-testid="stDataFrame"] { direction: rtl; }
  [data-testid="stHeader"] { background: transparent; }

  /* hero: a yellow banner with a small stack of toy blocks */
  .toy-hero { position: relative; background: var(--mustard); border: 3px solid var(--ink);
              border-radius: 28px; padding: 28px 32px 30px 190px; margin: 0 0 22px; overflow: hidden; }
  .toy-hero h1 { margin: 0 0 6px; font-size: 2.6rem; line-height: 1.15; color: var(--ink); padding: 0;
                 text-align: right; }
  .toy-hero p { margin: 0; font-size: 1.15rem; max-width: 40em; color: var(--ink); }
  .toy-stack { position: absolute; left: 30px; bottom: 0; display: grid; grid-template-columns: repeat(3, 38px);
               gap: 6px; transform: rotate(-4deg); transform-origin: bottom left; }
  .toy-stack i { width: 38px; height: 38px; border: 3px solid var(--ink); border-radius: 9px; display: block; }
  @media (max-width: 760px) { .toy-stack { display: none; } .toy-hero { padding-left: 32px; }
                               .toy-hero h1 { font-size: 2rem; } }

  /* KPI blocks: chunky, with a solid "bottom" like a wooden toy block */
  .toy-blocks { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 0 0 24px; }
  @media (max-width: 900px) { .toy-blocks { grid-template-columns: repeat(2, minmax(0, 1fr)); }
                              .toy-block .num { font-size: 1.7rem; white-space: nowrap; } }
  .toy-block { border: 3px solid var(--ink); border-radius: 20px; padding: 14px 18px 16px;
               box-shadow: 0 7px 0 var(--ink); color: var(--ink); }
  .toy-block .num { font-size: 2.3rem; line-height: 1.1; }
  .toy-block .lbl { font-size: 1rem; font-weight: 600; }
  .toy-block .sub { font-size: .85rem; opacity: .8; }

  /* sample questions as round pills */
  .stButton button { border-radius: 999px; border: 2px solid var(--ink); color: var(--ink);
                       background: #fff; font-weight: 600; }
  .stButton button:hover:enabled { background: var(--mustard); border-color: var(--ink); color: var(--ink); }
  .stButton button:focus-visible { outline: 3px solid var(--blue); outline-offset: 2px; }

  /* chat */
  [data-testid="stChatMessage"] { direction: rtl; text-align: right; border-radius: 18px;
                                  border: 2px solid #E4E2F3; background: #fff; }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--lilac); }
  [data-testid="stExpander"] details { border-radius: 14px; border: 2px dashed #CFCBEA; }
  [data-testid="stChatInput"] textarea { font-family: 'Assistant', sans-serif; }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""


def hero_html() -> str:
    blocks = "".join(f'<i style="background:{c}"></i>' for c in
                     ("#EF476F", "#4D7CFE", "#06D6A0", "#1B9AAA", "#FFFFFF", "#EF476F"))
    return ('<div class="toy-hero"><h1>🧸 סוכן המלאי של המחסן</h1>'
            "<p>שואלים מה להזמין, והסוכן בודק מלאי, מחשב ומסביר. כל מספר מגיע מחישוב בכלים, "
            "וכל צעד שלו גלוי מתחת לתשובה.</p>"
            f'<div class="toy-stack" aria-hidden="true">{blocks}</div></div>')


def kpis(policy: dict, stock: dict) -> list[dict]:
    """The four numbers at the top of the page, from inventory_policy() and get_stock() (no model involved)."""
    to_order = policy.get("to_order", [])
    warned = sum(1 for r in to_order if r["warnings"])
    units = sum(r["recommended_qty"] for r in to_order)
    level = round(policy.get("service_level", 0.95) * 100)
    return [
        {"num": f"{len(to_order)}", "lbl": "פריטים להזמנה היום", "sub": f"מתוך {policy.get('checked', 0)}, "
         f"ברמת שירות {level}%", "color": PALETTE["coral"]},
        {"num": f"{warned}", "lbl": "עם אזהרה", "sub": "עונתיות או היסטוריה קצרה", "color": PALETTE["mustard"]},
        {"num": f"{units:,}", "lbl": "יחידות מומלצות", "sub": "סכום הכמויות להזמנה", "color": PALETTE["mint"]},
        {"num": f"{stock.get('total_annual_holding_cost', 0):,.0f} ₪", "lbl": "עלות החזקה שנתית",
         "sub": "של המלאי שבמחסן עכשיו", "color": PALETTE["lilac"]},
    ]


def kpi_html(cards: list[dict]) -> str:
    inner = "".join(f'<div class="toy-block" style="background:{c["color"]}"><div class="num">{c["num"]}</div>'
                    f'<div class="lbl">{c["lbl"]}</div><div class="sub">{c["sub"]}</div></div>' for c in cards)
    return f'<div class="toy-blocks">{inner}</div>'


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
