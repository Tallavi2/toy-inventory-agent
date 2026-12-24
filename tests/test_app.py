"""The app, run headlessly with Streamlit's AppTest and a FakeClient: no browser, no API.

Each test checks one of the interface requirements (project guidelines, section 6).
"""

import httpx
import openai
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.agent import RATE_LIMIT_MSG
from src.ui import SAMPLE_QUESTIONS

LABELS = list(SAMPLE_QUESTIONS)  # button labels; clicking sends SAMPLE_QUESTIONS[label]
from tests.fake_client import FakeClient, fake_reply

APP = "../app.py"


@pytest.fixture
def with_client(monkeypatch):
    """Returns a setter: with_client([...replies]) makes the app use a FakeClient with those replies."""
    def set_replies(replies):
        fake = FakeClient(replies)
        monkeypatch.setattr(config, "make_client", lambda: fake)
        monkeypatch.setattr(config, "model_choices", lambda: ["model-a", "model-b"])
        return fake
    return set_replies


def run_app():
    at = AppTest.from_file(APP, default_timeout=15)
    at.run()
    assert not at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    return at


def test_without_settings_shows_a_clear_message_and_disables_questions(monkeypatch):
    monkeypatch.setattr(config, "make_client", lambda: None)
    monkeypatch.setattr(config, "model_choices", list)
    at = run_app()
    assert "החיבור למודל לא מוגדר" in at.warning[0].value
    assert all(b.disabled for b in at.button if b.label in SAMPLE_QUESTIONS)


def test_sidebar_has_model_choice_service_level_and_new_chat(with_client):
    with_client([])
    at = run_app()
    assert at.sidebar.selectbox[0].options == ["model-a", "model-b"]
    assert at.sidebar.radio[0].value == 0.95
    assert any(b.label == "🔄 שיחה חדשה" for b in at.sidebar.button)
    assert any("נרדמת" in c.value for c in at.sidebar.caption)


def test_sample_question_runs_the_agent_and_shows_answer_table_and_steps(with_client):
    fake = with_client([fake_reply(calls=[("c1", "inventory_policy", "{}")]), fake_reply("צריך להזמין 3 פריטים.")])
    at = click(run_app(), LABELS[0])
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.chat_message[0].markdown[0].value == SAMPLE_QUESTIONS[LABELS[0]]  # the full question is sent
    assert at.chat_message[1].markdown[0].value == "צריך להזמין 3 פריטים."
    assert len(at.dataframe) == 1 and list(at.dataframe[0].value['מק"ט']) == ["T-01", "T-02", "T-05"]
    assert "איך הסוכן הגיע לתשובה" in at.expander[0].label and "model-a" in at.expander[0].label
    # the service level from the sidebar reaches the model
    assert "0.95" in fake.sent[0]["messages"][0]["content"]


def test_top_blocks_show_todays_numbers_and_follow_the_service_level(with_client):
    with_client([])
    at = run_app()
    html = " ".join(m.value for m in at.markdown)
    assert "פריטים להזמנה היום" in html and ">3<" in html  # fixture: T-01, T-02, T-05
    assert "1,600 ₪" in html and ">301<" in html            # holding cost; 121 + 86 + 94 units
    at.sidebar.radio[0].set_value(0.99).run()
    assert ">4<" in " ".join(m.value for m in at.markdown)  # at 99% the doll T-03 joins


def test_second_question_sends_the_history(with_client):
    fake = with_client([fake_reply("ראשונה"), fake_reply("שנייה")])
    at = click(run_app(), LABELS[1])
    click(at, LABELS[2])
    roles = [m["role"] for m in fake.sent[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_new_chat_clears_the_conversation(with_client):
    with_client([fake_reply("תשובה")])
    at = click(run_app(), LABELS[0])
    assert len(at.chat_message) == 2
    at = click(at, "🔄 שיחה חדשה")
    assert len(at.chat_message) == 0


def test_rate_limit_shows_the_friendly_message(with_client):
    req = httpx.Request("POST", "https://example.test")
    with_client([openai.RateLimitError("429", response=httpx.Response(429, request=req), body=None)])
    at = click(run_app(), LABELS[0])
    assert at.chat_message[1].markdown[0].value == RATE_LIMIT_MSG


def test_unexpected_error_never_shows_a_traceback(with_client):
    with_client([ValueError("boom")])
    at = click(run_app(), LABELS[0])
    assert "משהו השתבש" in at.chat_message[1].markdown[0].value


def test_write_action_waits_for_approval(with_client):
    args = '{"sku": "T-01", "qty": 121, "reason": "below ROP"}'
    with_client([fake_reply(calls=[("c1", "draft_purchase_request", args)]), fake_reply("הכנתי טיוטה לאישורך")])
    at = click(run_app(), LABELS[0])
    assert any(b.label == "✅ אשר" for b in at.button)  # waiting, nothing written yet
    at = click(at, "✅ אשר")
    assert any("PR-0001" in s.value for s in at.success)  # approving writes the draft


def test_rejecting_a_write_action_records_nothing(with_client):
    args = '{"sku": "T-01", "qty": 121, "reason": "r"}'
    with_client([fake_reply(calls=[("c1", "draft_purchase_request", args)]), fake_reply("טיוטה לאישורך")])
    at = click(click(run_app(), LABELS[0]), "✖ בטל")
    assert any("בוטל" in i.value for i in at.info)


def test_drafts_made_from_the_reorder_view_are_listed_below_the_button(with_client):
    with_client([])
    at = run_app()
    at.segmented_control[0].set_value("📦 להזמנה היום").run()
    assert not at.exception
    assert not any("טיוטות שנוצרו" in m.value for m in at.markdown)  # nothing yet
    at = click(at, next(b.label for b in at.button if b.label.startswith("📝 צור טיוטות הזמנה")))
    assert "נוצרו 3 טיוטות הזמנה" in at.success[0].value
    assert any("טיוטות שנוצרו (3)" in m.value for m in at.markdown)
    drafts = at.dataframe[-1].value
    assert list(drafts["מספר"]) == ["PR-0003", "PR-0002", "PR-0001"]
    assert list(drafts["מק\"ט"]) == ["T-05", "T-02", "T-01"]
