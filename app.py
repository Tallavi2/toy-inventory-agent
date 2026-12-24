"""The app: a Hebrew chat with the inventory agent (docs/spec.md, section 7; project guidelines, section 6).

Run locally:  streamlit run app.py
Settings come from .env locally or from the hosting platform's Secrets (BASE_URL, LLM_API_KEY, MODELS).
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src import config, tools
from src.agent import execute_approved, run_agent
from src.tools import demand_history, get_stock, inventory_policy
from src.ui import (
    SAMPLE_QUESTIONS,
    THEME_CSS,
    TOOL_LABELS,
    WARNING_REASONS,
    hero_html,
    history_for_agent,
    kpi_html,
    kpis,
    reorder_table,
    sidebar_title_html,
    tables_from_trace,
    tip_html,
)

log = logging.getLogger("app")
AVATARS = {"user": ":material/person:", "assistant": ":material/smart_toy:"}

st.set_page_config(page_title="סוכן מלאי למחסן צעצועים", page_icon="🤖", layout="wide")
st.markdown(THEME_CSS, unsafe_allow_html=True)


def load_secrets_into_env() -> None:
    """On Streamlit Cloud the settings live in st.secrets. Copy them to the environment for src.config."""
    try:
        for key in ("BASE_URL", "LLM_API_KEY", "MODEL", "MODELS"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except (StreamlitSecretNotFoundError, FileNotFoundError):  # no secrets file when running locally with .env
        log.debug("no Streamlit secrets; using the environment / .env")


load_secrets_into_env()
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- sidebar (requirement 6: model choice is a setting, not code) ----------
with st.sidebar:
    st.markdown(sidebar_title_html("הגדרות"), unsafe_allow_html=True)
    models = config.model_choices()
    model = st.selectbox("מודל", models) if models else None
    level = st.radio("רמת שירות", [0.90, 0.95, 0.99], index=1, horizontal=True,
                     format_func=lambda x: f"{round(x * 100)}%")
    if st.button("🔄 שיחה חדשה", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(tip_html(), unsafe_allow_html=True)
    st.divider()
    st.caption("האפליקציה רצה בשכבה חינמית: אחרי זמן בלי שימוש היא \"נרדמת\", "
               "והטעינה הראשונה יכולה לקחת עשרות שניות. זו לא תקלה.")
    st.caption('"היום" בנתונים הוא 15.11.2026. הנתונים סינתטיים.')

# ---------- header: hero and today's numbers (straight from the tools, no model, no quota) ----------
st.markdown(hero_html(), unsafe_allow_html=True)
st.markdown(kpi_html(kpis(inventory_policy(service_level=level), get_stock())), unsafe_allow_html=True)

VIEWS = ["💬 שיחה עם הסוכן", "📦 להזמנה היום"]
CHART_BLUE = "#2F6BFF"


def render_drafts() -> None:
    """The drafts already written (purchase_requests.csv), so the user sees what the button did."""
    drafts = tools.list_purchase_requests()
    if "error" in drafts:
        st.error(f"לא הצלחתי לקרוא את הטיוטות ({drafts['error']})")
        return
    if not drafts["count"]:
        return
    st.markdown(f"#### טיוטות שנוצרו ({drafts['count']})")
    names = {i["sku"]: i["name"] for i in get_stock()["items"]}
    df = pd.DataFrame([{"מספר": r["request_id"], 'מק"ט': r["sku"], "שם": names.get(r["sku"], ""),
                        "כמות": r["qty"], "נוצרה": r["created_at"][:16].replace("T", " "), "נימוק": r["reason"]}
                       for r in drafts["requests"]])
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("⬇️ הורדת הטיוטות (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="purchase_requests.csv", mime="text/csv")
    st.caption("טיוטה היא בקשת רכש שממתינה לאישור. שום דבר לא נשלח לספק. "
               "באפליקציה החיה הקובץ מתאפס כשהשרת מופעל מחדש.")


def render_reorder(level: float) -> None:
    """Stage 2: today's orders as a table with checkboxes, an item chart and the drafts button (spec 7)."""
    df = reorder_table(inventory_policy(service_level=level))
    st.markdown(f"#### {len(df)} פריטים להזמנה היום, ברמת שירות {round(level * 100)}%")
    st.caption("כל המספרים מחושבים בכלים, בלי מודל. אפשר לבטל סימון של פריט או לשנות כמות לפני יצירת הטיוטות.")
    edited = st.data_editor(
        df, hide_index=True, use_container_width=True, key=f"reorder-{level}",
        column_order=[c for c in df.columns if c != "נימוק מלא"],
        disabled=[c for c in df.columns if c not in ("לבחירה", "כמות להזמנה")],
        column_config={"לבחירה": st.column_config.CheckboxColumn(width="small"),
                       "כמות להזמנה": st.column_config.NumberColumn(min_value=1, step=1, format="%d"),
                       "נימוק": st.column_config.TextColumn(width="medium")})
    chosen = edited[edited["לבחירה"]] if not edited.empty else edited
    units = int(chosen["כמות להזמנה"].sum()) if not chosen.empty else 0
    has_tool = "draft_purchase_request" in tools.FUNCTIONS
    label = f"📝 צור טיוטות הזמנה ({len(chosen)} פריטים, {units:,} יחידות)"
    if st.button(label, type="primary", disabled=not has_tool or chosen.empty):
        made, failed = [], []
        for _, r in chosen.iterrows():  # the click is the user's approval (requirement 5)
            args = {"sku": r['מק"ט'], "qty": int(r["כמות להזמנה"]), "reason": r["נימוק מלא"]}
            res = execute_approved({"tool": "draft_purchase_request", "arguments": args})
            (failed if "error" in res else made).append((args["sku"], res))
        if made:
            st.success(f"נוצרו {len(made)} טיוטות הזמנה: " + ", ".join(res.get("request_id", s) for s, res in made))
        for sku, res in failed:
            st.error(f"{sku}: הטיוטה לא נוצרה ({res['error']})")
    if not has_tool:
        st.caption("יצירת טיוטות תהיה זמינה כשהכלי draft_purchase_request ייכנס לקוד.")
    render_drafts()

    st.markdown("#### פריט בפירוט")
    items = get_stock()["items"]
    names = {i["sku"]: i["name"] for i in items}
    options = list(names)
    first = df['מק"ט'].iloc[0] if not df.empty else options[0]
    sku = st.selectbox("פריט", options, index=options.index(first), format_func=lambda s: f"{names[s]} ({s})")
    p = inventory_policy(sku, service_level=level)
    h = demand_history(sku, 90)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"**ביקוש יומי, {len(h['qty'])} הימים האחרונים** (ממוצע {p['mean_daily']:g} ליום)")
        st.line_chart(pd.DataFrame({"ביקוש יומי": h["qty"]}, index=pd.to_datetime(h["dates"])),
                      color=CHART_BLUE, height=240, x_label="", y_label="יחידות")
    with right:
        st.markdown("**מלאי מול נקודת ההזמנה**")
        st.bar_chart(pd.DataFrame({"יחידות": [p["position"], p["rop"], p["ss"]]},
                                  index=["מלאי + בהזמנה", "נקודת הזמנה (ROP)", "מלאי ביטחון (SS)"]),
                     horizontal=True, color=CHART_BLUE, height=240, x_label="", y_label="", sort=False)
        if p["needs_reorder"]:
            st.markdown(f"**צריך להזמין {p['recommended_qty']:,} יחידות.**")
        else:
            st.markdown("**אין צורך להזמין כרגע.**")
        for w in p["warnings"]:
            st.caption("⚠️ " + WARNING_REASONS.get(w, w))


view = st.segmented_control("תצוגה", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed") or VIEWS[0]
if view == VIEWS[1]:
    render_reorder(level)
    st.stop()

client = config.make_client()
ready = client is not None and model is not None
if config.key_problem():
    st.warning(config.key_problem())
elif not ready:
    st.warning("החיבור למודל לא מוגדר. צריך להגדיר את BASE_URL, את LLM_API_KEY ואת MODELS "
               "(בקובץ ‎.env‎ כשמריצים מקומית, או ב-Secrets של האתר).")

# requirement 2: sample questions anyone can try immediately
clicked = None
for col, (label, question) in zip(st.columns(len(SAMPLE_QUESTIONS)), SAMPLE_QUESTIONS.items()):
    if col.button(label, help=question, use_container_width=True, disabled=not ready):
        clicked = question


def render_pending(i: int, j: int, action: dict) -> None:
    """Requirement 5: a write action runs only after the user clicks "אשר"."""
    box = st.container(border=True)
    args = action["arguments"]
    box.markdown(f"**הסוכן מציע טיוטת הזמנה וממתין לאישורך:** {args.get('qty')} יחידות של {args.get('sku')}")
    if args.get("reason"):
        box.caption(f"נימוק: {args['reason']}")
    status = action.get("status")
    if status is None:
        ok, no = box.columns(2)
        if ok.button("✅ אשר", key=f"ok-{i}-{j}"):
            action["status"], action["result"] = "approved", execute_approved(action)
            st.rerun()
        if no.button("✖ בטל", key=f"no-{i}-{j}"):
            action["status"] = "rejected"
            st.rerun()
    elif status == "rejected":
        box.info("בוטל. שום דבר לא נרשם.")
    elif "error" in action.get("result", {}):
        if "not available" in action["result"]["error"]:
            box.info("יצירת טיוטות הזמנה תהיה זמינה כשהכלי draft_purchase_request ייכנס לקוד.")
        else:
            box.error("הטיוטה לא נרשמה: " + action["result"]["error"])
    else:
        box.success(f"נרשמה טיוטת הזמנה {action['result'].get('request_id', '')}.")


def render_message(i: int, m: dict) -> None:
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        st.markdown(m["content"])
        if m["role"] != "assistant":
            return
        for title, df in m.get("tables", []):  # requirement 4: lists and numbers as a table
            st.caption(title)
            st.dataframe(df, hide_index=True, use_container_width=True)
        trace = m.get("trace", [])
        if trace:  # requirement 3: every step is visible
            meta = m.get("meta", {})
            tokens = meta.get("tokens")
            label = (f"🔧 איך הסוכן הגיע לתשובה ({len(trace)} קריאות לכלים, {meta.get('requests', '?')} בקשות "
                     f"למודל, {tokens:,} טוקנים, {meta.get('model', '')})" if isinstance(tokens, int) else
                     f"🔧 איך הסוכן הגיע לתשובה ({len(trace)} קריאות לכלים)")
            with st.expander(label):
                for t in trace:
                    st.markdown(f"**צעד {t['step']}: {TOOL_LABELS.get(t['tool'], t['tool'])}** (`{t['tool']}`)")
                    st.json({"arguments": t["arguments"], "result": t["result"]}, expanded=False)
        for j, action in enumerate(m.get("pending", [])):
            render_pending(i, j, action)


for i, m in enumerate(st.session_state.messages):
    render_message(i, m)

# requirement 1: free-text question and a visible conversation
prompt = st.chat_input("כתבו שאלה בעברית...", disabled=not ready) or clicked
if prompt:
    history = history_for_agent(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]), \
            st.spinner("הסוכן עובד... (בודק נתונים ומחשב)"):  # requirement 7
        try:
            out = run_agent(prompt, client, model, history=history,
                            system_extra=f"The service level chosen in the app is {level}. "
                                         "Use it unless the user asks for another.")
        except Exception:  # never show a traceback to the user (requirement 7); keep it in the server log
            log.exception("agent failed")
            out = {"answer": "משהו השתבש בזמן העבודה על השאלה. נסו שוב, או נסחו את השאלה אחרת.",
                   "trace": [], "pending_actions": [], "requests": 0,
                   "tokens": {"prompt": 0, "completion": 0}}
    st.session_state.messages.append({
        "role": "assistant", "content": out["answer"] or "(אין תשובה)",
        "trace": out["trace"], "tables": tables_from_trace(out["trace"]),
        "pending": [dict(a) for a in out["pending_actions"]],
        "meta": {"requests": out["requests"], "model": model,
                 "tokens": out["tokens"]["prompt"] + out["tokens"]["completion"]},
    })
    st.rerun()
