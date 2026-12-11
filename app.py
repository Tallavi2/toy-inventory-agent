"""The app: a Hebrew chat with the inventory agent (docs/spec.md, section 7; project guidelines, section 6).

Run locally:  streamlit run app.py
Settings come from .env locally or from the hosting platform's Secrets (BASE_URL, LLM_API_KEY, MODELS).
"""

from __future__ import annotations

import logging
import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src import config
from src.agent import execute_approved, run_agent
from src.tools import get_stock, inventory_policy
from src.ui import (
    SAMPLE_QUESTIONS,
    THEME_CSS,
    TOOL_LABELS,
    hero_html,
    history_for_agent,
    kpi_html,
    kpis,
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
