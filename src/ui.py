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

# Design: "friendly assistant". A cool, airy page; a pale sky-to-lilac hero with a small robot; four soft
# pastel KPI cards, each with its own icon and a dark number in the card's hue. Rubik (supports Hebrew) everywhere.
PALETTE = {"ink": "#1D2445", "muted": "#5B6386", "page": "#F4F7FE", "line": "#E3E8F6", "blue": "#2F6BFF",
           "pink": "#FFE6EE", "pink_ink": "#B3174D", "sun": "#FFF2D6", "sun_ink": "#8F5A00",
           "mint": "#DDF7EA", "mint_ink": "#0E7A45", "sky": "#E8EDFF", "sky_ink": "#22307E"}

THEME_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Rubik:wght@400;500;700&display=swap');
  :root { --ink:#1D2445; --muted:#5B6386; --page:#F4F7FE; --line:#E3E8F6; --blue:#2F6BFF; --blue-soft:#E7EEFF; }
  [data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"],
  [data-testid="stSidebarUserContent"] { direction: rtl; text-align: right; }
  /* RTL on the content areas only. On the page or sidebar containers it breaks how Streamlit
     slides the sidebar closed on mobile, so the sidebar stays on the left. */
  [data-testid="stSidebar"][aria-expanded="false"] { visibility: hidden; }
  .stApp { background: var(--page); color: var(--ink); }
  .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp h1, .stApp h2,
  .stApp h3, .ai-hero, .ai-card, .ai-side { font-family: 'Rubik', 'Assistant', sans-serif; }
  /* not every span/div: Streamlit draws its icons with a ligature font on spans */
  [data-testid="stMainBlockContainer"] { padding-top: 2.2rem; }
  [data-testid="stHeader"] { background: transparent; }
  code, pre, [data-testid="stJson"] { direction: ltr; text-align: left; font-family: ui-monospace, monospace; }
  [data-testid="stDataFrame"] { direction: rtl; }
  /* answers: Streamlit aligns each element left, so lists showed left to right with bullets on the left */
  [data-testid="stMarkdownContainer"] { direction: rtl; text-align: right; }
  [data-testid="stMarkdownContainer"] :is(p, li, ul, ol, h1, h2, h3, h4, th, td, blockquote) {
    direction: rtl !important; text-align: right !important; }
  [data-testid="stMarkdownContainer"] :is(ul, ol) { padding-left: 0; padding-inline-start: 1.4em; }
  [data-testid="stMarkdownContainer"] table { direction: rtl; }
  /* charts lay out their own axes; right-to-left text direction clips the axis labels */
  [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { direction: ltr; }

  /* sidebar: a white panel fading into a soft blue wash at the bottom */
  [data-testid="stSidebar"] { background: linear-gradient(180deg, #FFFFFF 55%, #EAF0FF 100%);
                              border-left: 1px solid var(--line); }
  .ai-side-title { display: flex; align-items: center; gap: 10px; font-size: 1.35rem; font-weight: 700;
                   color: var(--ink); margin: 0 0 14px; }
  .ai-side-title svg { width: 24px; height: 24px; color: var(--ink); }
  .ai-tip { margin-top: 8px; background: #F5F1FF; border: 1px solid #E6DEFF; border-radius: 16px; padding: 14px 16px;
            color: var(--ink); font-size: .92rem; line-height: 1.55; }
  .ai-tip b { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; font-size: 1rem; }
  .ai-tip svg { width: 18px; height: 18px; color: #7B5CF5; }
  [data-testid="stSidebar"] .stButton button { border: 2px solid var(--blue); color: var(--blue); background: #fff;
                                               border-radius: 999px; font-weight: 600; min-height: 46px; }
  [data-testid="stSidebar"] .stButton button:hover:enabled { background: var(--blue-soft); }

  /* hero */
  .ai-hero { position: relative; overflow: hidden; border-radius: 26px; padding: 26px 36px 26px 220px;
             margin: 0 0 18px; min-height: 128px; display: flex; flex-direction: column; justify-content: center;
             background: linear-gradient(100deg, #E9F0FF 0%, #E6F6FF 55%, #DDF1FF 100%); }
  .ai-hero::after { content: ""; position: absolute; left: -60px; top: -40px; width: 260px; height: 220px;
                    border-radius: 50%; background: radial-gradient(circle, #CFE6FF 0%, transparent 70%); }
  .ai-hero h1, .ai-hero p { position: relative; z-index: 1; }  /* above the soft glow */
  .ai-hero h1 { margin: 0 0 6px; padding: 0; font-size: 2.4rem; font-weight: 700; line-height: 1.15;
                color: var(--ink); text-align: right; }
  .ai-hero p { margin: 0; font-size: 1.05rem; color: var(--muted); max-width: 46em; }
  .ai-robot { position: absolute; left: 44px; bottom: -6px; width: 150px; z-index: 1; }
  @media (max-width: 760px) { .ai-robot { display: none; } .ai-hero { padding: 22px 22px; }
                               .ai-hero h1 { font-size: 1.8rem; } }

  /* KPI cards */
  .ai-cards { container-type: inline-size; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 0 0 20px; }
  .ai-card { position: relative; overflow: hidden; border-radius: 20px; padding: 16px 20px 18px;
             border: 4px solid #fff; box-shadow: 0 6px 18px rgba(31, 45, 110, .08); }
  .ai-card::after { content: ""; position: absolute; left: -30px; bottom: -46px; width: 140px; height: 90px;
                    border-radius: 50%; background: currentColor; opacity: .07; }
  .ai-card svg { width: 34px; height: 34px; display: block; margin: 0 0 6px auto; }
  .ai-card .num { font-size: clamp(1.4rem, 3.6cqi, 2.4rem); font-weight: 700; line-height: 1.1; white-space: nowrap; }
  .ai-card .lbl { font-size: 1.08rem; font-weight: 700; color: var(--ink); margin-top: 2px; }
  .ai-card .sub { font-size: .85rem; color: var(--muted); }
  /* after the base rules, so they win */
  @media (max-width: 900px) { .ai-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
                              .ai-card .num { font-size: 1.8rem; } }
  @media (max-width: 480px) { .ai-card { padding: 12px 14px 14px; } .ai-card .num { font-size: 1.45rem; } }

  /* sample questions: white pills */
  [data-testid="stMainBlockContainer"] .stButton button { border-radius: 999px; border: 1px solid var(--line);
      background: #fff; color: var(--ink); font-weight: 500; box-shadow: 0 2px 8px rgba(31, 45, 110, .06);
      height: auto; min-height: 44px; padding: 6px 14px; }
  [data-testid="stMainBlockContainer"] .stButton button p { white-space: normal; overflow: visible;
                                                           text-overflow: clip; line-height: 1.25; }
  [data-testid="stMainBlockContainer"] .stButton button:hover:enabled { border-color: var(--blue); color: var(--blue); }
  /* view switch (chat / to order today): two pill tabs, the selected one filled blue */
  [data-testid="stButtonGroup"] { margin: 0 0 6px; }
  [data-testid="stButtonGroup"] button { border-radius: 999px !important; border: 1px solid var(--line) !important;
      background: #fff; color: var(--ink); font-weight: 600; padding: 8px 20px; margin-left: 8px; min-height: 42px; }
  [data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--blue) !important; color: #fff !important;
      border-color: var(--blue) !important; box-shadow: 0 4px 12px rgba(47, 107, 255, .25); }
  [data-testid="stButtonGroup"] button[aria-checked="true"] * { color: #fff !important; }
  .stButton button:focus-visible { outline: 3px solid var(--blue); outline-offset: 2px; }

  /* chat */
  [data-testid="stChatMessage"] { direction: rtl; text-align: right; border-radius: 18px; background: #fff;
                                  border: 1px solid var(--line); box-shadow: 0 2px 10px rgba(31, 45, 110, .05); }
  /* both avatars are "custom" (Material icons), so tell user from assistant by the message's label */
  [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] { background: var(--ink); color: #7FE3FF;
                                                                            border-radius: 50%; }
  [data-testid="stChatMessage"]:has([aria-label*="from user"]) { background: var(--blue-soft); border-color: #D6E1FF; }
  [data-testid="stChatMessage"]:has([aria-label*="from user"]) [data-testid="stChatMessageAvatarCustom"] {
      background: var(--blue); color: #fff; }
  [data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"] { color: inherit; }
  [data-testid="stExpander"] details { border-radius: 14px; border: 1px dashed #C9D3F2; background: #FBFCFF; }
  [data-testid="stBottom"] > div { background: var(--page); }
  [data-testid="stChatInput"] { border-radius: 18px; border: 1px solid var(--line); background: #fff;
                                box-shadow: 0 4px 16px rgba(31, 45, 110, .08); }
  [data-testid="stChatInputSubmitButton"] { background: var(--blue) !important; color: #fff !important;
                                            border-radius: 12px; }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""

# Simple line icons (24×24, stroke = currentColor), drawn for this app.
ICONS = {
    "calendar": '<rect x="3.5" y="5" width="17" height="15" rx="3"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "alert": '<path d="M12 4 2.8 19.5h18.4z" stroke-linejoin="round"/><path d="M12 10v4.5M12 17.2v.3"/>',
    "box": '<path d="M12 3 4 7v10l8 4 8-4V7z" stroke-linejoin="round"/><path d="M4 7l8 4 8-4M12 11v10"/>',
    "cubes": ('<path d="M12 2.5 8 4.5v4l4 2 4-2v-4z M8 11.5l-4 2v4l4 2 4-2v-4z M16 11.5l-4 2v4l4 2 4-2v-4z"'
              ' stroke-linejoin="round"/>'),
    "gear": ('<circle cx="12" cy="12" r="3"/><path d="M12 2.8v2.6M12 18.6v2.6M2.8 12h2.6M18.6 12h2.6M5.5 5.5l1.8 1.8'
             'M16.7 16.7l1.8 1.8M5.5 18.5l1.8-1.8M16.7 7.3l1.8-1.8"/>'),
    "bulb": '<path d="M9 17.5h6M10 20.5h4M12 3a6 6 0 0 0-3.5 10.9V15.5h7v-1.6A6 6 0 0 0 12 3z"/>',
}


def icon(name: str) -> str:
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" aria-hidden="true">{ICONS[name]}</svg>')


ROBOT_SVG = """<svg class="ai-robot" viewBox="0 0 160 150" aria-hidden="true">
  <path d="M30 40 22 30M24 50 12 46M34 30 32 18" stroke="#2F6BFF" stroke-width="4" stroke-linecap="round"/>
  <ellipse cx="86" cy="138" rx="42" ry="10" fill="#C9DDF7"/>
  <rect x="56" y="92" width="62" height="46" rx="22" fill="#fff" stroke="#D3DEF2" stroke-width="2"/>
  <circle cx="87" cy="114" r="7" fill="#7FE3FF"/>
  <rect x="34" y="56" width="18" height="40" rx="9" fill="#fff" stroke="#D3DEF2" stroke-width="2"
        transform="rotate(-28 43 76)"/>
  <circle cx="38" cy="50" r="11" fill="#fff" stroke="#D3DEF2" stroke-width="2"/>
  <rect x="44" y="20" width="86" height="72" rx="32" fill="#fff" stroke="#D3DEF2" stroke-width="2"/>
  <rect x="122" y="42" width="12" height="28" rx="6" fill="#4FA8FF"/>
  <rect x="56" y="34" width="62" height="44" rx="20" fill="#1D2445"/>
  <path d="M70 55q6-7 12 0M92 55q6-7 12 0" stroke="#7FE3FF" stroke-width="4" fill="none" stroke-linecap="round"/>
  <path d="M80 64q7 6 14 0" stroke="#7FE3FF" stroke-width="3.5" fill="none" stroke-linecap="round"/>
  <path d="M87 20v-8" stroke="#D3DEF2" stroke-width="3"/><circle cx="87" cy="10" r="5" fill="#4FA8FF"/>
</svg>"""


def hero_html() -> str:
    return ('<div class="ai-hero"><h1>סוכן המלאי של המחסן</h1>'
            "<p>שואלים מה להזמין, והסוכן בודק מלאי, מחשב ומסביר. כל מספר מגיע מחישוב בכלים, "
            "וכל צעד שלו גלוי מתחת לתשובה.</p>" + ROBOT_SVG + "</div>")


def sidebar_title_html(text: str) -> str:
    return f'<div class="ai-side ai-side-title">{icon("gear")}{text}</div>'


def tip_html() -> str:
    return (f'<div class="ai-side ai-tip"><b>{icon("bulb")}טיפ</b>אפשר לשאול בשפה חופשית, למשל: '
            '"כמה פאזלים יש במלאי?", "למה צריך להזמין מונופול?" '
            'או "מה הביקוש לבובות בחודש האחרון?"</div>')


def kpis(policy: dict, stock: dict) -> list[dict]:
    """The four numbers at the top of the page, from inventory_policy() and get_stock() (no model involved)."""
    to_order = policy.get("to_order", [])
    warned = sum(1 for r in to_order if r["warnings"])
    units = sum(r["recommended_qty"] for r in to_order)
    level = round(policy.get("service_level", 0.95) * 100)
    p = PALETTE
    return [
        {"num": f"{len(to_order)}", "lbl": "פריטים להזמנה היום", "sub": f"מתוך {policy.get('checked', 0)}, "
         f"ברמת שירות {level}%", "bg": p["pink"], "fg": p["pink_ink"], "icon": "calendar"},
        {"num": f"{warned}", "lbl": "עם אזהרה", "sub": "עונתיות או היסטוריה קצרה",
         "bg": p["sun"], "fg": p["sun_ink"], "icon": "alert"},
        {"num": f"{units:,}", "lbl": "יחידות מומלצות", "sub": "סכום הכמויות להזמנה",
         "bg": p["mint"], "fg": p["mint_ink"], "icon": "box"},
        {"num": f"{stock.get('total_annual_holding_cost', 0):,.0f} ₪", "lbl": "עלות החזקה שנתית",
         "sub": "של המלאי שבמחסן עכשיו", "bg": p["sky"], "fg": p["sky_ink"], "icon": "cubes"},
    ]


def kpi_html(cards: list[dict]) -> str:
    inner = "".join(f'<div class="ai-card" style="background:{c["bg"]};color:{c["fg"]}">{icon(c["icon"])}'
                    f'<div class="num">{c["num"]}</div><div class="lbl">{c["lbl"]}</div>'
                    f'<div class="sub">{c["sub"]}</div></div>' for c in cards)
    return f'<div class="ai-cards">{inner}</div>'


def warnings_text(codes: list[str]) -> str:
    return "; ".join(WARNING_LABELS.get(c, c) for c in codes) or "—"


WARNING_REASONS = {  # longer than WARNING_LABELS: the reorder table has room for a short explanation
    "low_history": "היסטוריה קצרה, פחות אמין",
    "seasonal_shift": "קפיצה עונתית בביקוש",
    "no_demand": "אין ביקוש",
}


def reorder_table(policy: dict) -> pd.DataFrame:
    """The "to order today" table: one selected row per item that inventory_policy() says to reorder.

    "נימוק" is short, for the screen: the numbers are already in the columns next to it. "נימוק מלא" repeats
    them, and goes into the purchase draft, which is read without the table.
    """
    rows = []
    for r in policy.get("to_order", []):
        notes = [WARNING_REASONS.get(w, w) for w in r["warnings"]]
        short = ". ".join(["הגיע לנקודת ההזמנה", *notes])
        full = f"מלאי + בהזמנה: {r['position']}, נקודת הזמנה: {r['rop']:g}" + "".join(f". {n}" for n in notes)
        rows.append({"לבחירה": True, 'מק"ט': r["sku"], "שם": r["name"], "מלאי": r["on_hand"],
                     "בהזמנה": r["on_order"], "נקודת הזמנה (ROP)": r["rop"],
                     "כמות להזמנה": int(r["recommended_qty"]), "נימוק": short, "נימוק מלא": full})
    return pd.DataFrame(rows, columns=["לבחירה", 'מק"ט', "שם", "מלאי", "בהזמנה", "נקודת הזמנה (ROP)",
                                       "כמות להזמנה", "נימוק", "נימוק מלא"])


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
