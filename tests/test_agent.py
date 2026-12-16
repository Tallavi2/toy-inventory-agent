"""Tests for the agent loop (spec, section 5). FakeClient only: no API, no quota.

The real tools run against the tiny fixture in conftest.py.
"""

import json

import httpx
import openai

from src.agent import MAX_ROWS, PROVIDER_ERROR_MSG, RATE_LIMIT_MSG, SYSTEM_PROMPT, execute_approved, run_agent
from src.tools import TOOL_SCHEMAS
from tests.fake_client import FakeClient, fake_reply, field

M = "fake-model"


def tool_msgs(request):
    return [m for m in request["messages"] if field(m, "role") == "tool"]


# ---------- the basic cycle ----------

def test_text_answer_needs_one_request_and_sends_system_prompt_and_tools():
    fake = FakeClient([fake_reply("שלום")])
    out = run_agent("היי", fake, M)
    assert out["answer"] == "שלום" and out["requests"] == 1 and out["error"] is None
    sent = fake.sent[0]
    assert sent["model"] == M and sent["tools"] == TOOL_SCHEMAS
    assert field(sent["messages"][0], "content") == SYSTEM_PROMPT
    assert field(sent["messages"][-1], "content") == "היי"


def test_tool_call_runs_the_real_tool_and_returns_its_result_to_the_model():
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}')]), fake_reply("יש 5")])
    out = run_agent("כמה פאזלים?", fake, M)
    assert out["answer"] == "יש 5" and out["requests"] == 2 and out["steps"] == 2
    [t] = out["trace"]
    assert t["tool"] == "get_stock" and t["arguments"] == {"sku": "T-01"}
    assert t["result"]["items"][0]["on_hand"] == 5
    [msg] = tool_msgs(fake.sent[1])
    assert field(msg, "tool_call_id") == "c1" and json.loads(field(msg, "content")) == t["result"]
    assert field(fake.sent[1]["messages"][-2], "tool_calls")  # the assistant message with the calls


def test_two_calls_in_one_reply_each_get_their_own_result():
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}'),
                                         ("c2", "inventory_policy", '{"sku": "T-01"}')]),
                       fake_reply("סיימתי")])
    out = run_agent("q", fake, M)
    assert [t["tool"] for t in out["trace"]] == ["get_stock", "inventory_policy"]
    assert [field(m, "tool_call_id") for m in tool_msgs(fake.sent[1])] == ["c1", "c2"]
    assert out["trace"][1]["result"]["recommended_qty"] == 121


def test_history_is_sent_between_system_prompt_and_new_question():
    history = [{"role": "user", "content": "שאלה קודמת"}, {"role": "assistant", "content": "תשובה קודמת"}]
    fake = FakeClient([fake_reply("ok")])
    run_agent("ועוד", fake, M, history=history)
    roles = [field(m, "role") for m in fake.sent[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_tokens_are_summed_over_all_requests():
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}')], prompt_tokens=100),
                       fake_reply("x", prompt_tokens=250)])
    out = run_agent("q", fake, M)
    # fake_reply always adds 5 completion tokens
    assert out["tokens"] == {"prompt": 350, "completion": 10, "max_prompt": 250}


def test_system_extra_is_appended_to_the_system_prompt():
    fake = FakeClient([fake_reply("ok")])
    run_agent("q", fake, M, system_extra="The user chose service level 0.99.")
    system = field(fake.sent[0]["messages"][0], "content")
    assert system.startswith(SYSTEM_PROMPT) and system.endswith("The user chose service level 0.99.")


# ---------- errors come back as observations, never as exceptions ----------

def test_unknown_tool_is_an_error_result():
    fake = FakeClient([fake_reply(calls=[("c1", "delete_everything", "{}")]), fake_reply("לא")])
    out = run_agent("q", fake, M)
    assert out["trace"][0]["result"] == {"error": "unknown tool"}


def test_broken_json_arguments_is_bad_arguments():
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", "not json")]), fake_reply("x")])
    assert run_agent("q", fake, M)["trace"][0]["result"] == {"error": "bad arguments"}


def test_missing_required_argument_is_bad_arguments():
    fake = FakeClient([fake_reply(calls=[("c1", "get_demand_stats", "{}")]), fake_reply("x")])
    assert run_agent("q", fake, M)["trace"][0]["result"] == {"error": "bad arguments"}


def test_tool_error_reaches_the_model_and_it_can_retry():
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", '{"sku": "פאזל"}')]),
                       fake_reply(calls=[("c2", "get_stock", '{"sku": "T-02"}')]),
                       fake_reply("יש 10")])
    out = run_agent("כמה פאזלים?", fake, M)
    assert out["trace"][0]["result"]["error"] == "ambiguous"
    assert out["trace"][1]["result"]["items"][0]["sku"] == "T-02" and out["answer"] == "יש 10"


def test_stops_after_max_steps():
    fake = FakeClient([fake_reply(calls=[(f"c{i}", "get_stock", '{"sku": "T-01"}')]) for i in range(3)])
    out = run_agent("q", fake, M, max_steps=3)
    assert out["error"] == "max_steps" and out["requests"] == 3 and "3" in out["answer"]


# ---------- the write tool is never executed by the loop ----------

def test_write_tool_becomes_pending_action_and_is_not_executed(tiny_data):
    called = []
    functions = {"draft_purchase_request": lambda **kw: called.append(kw) or {"request_id": "PR-0001"}}
    fake = FakeClient([fake_reply(calls=[("c1", "draft_purchase_request",
                                          '{"sku": "T-01", "qty": 121, "reason": "below ROP"}')]),
                       fake_reply("הכנתי טיוטה לאישורך")])
    out = run_agent("תזמין", fake, M, functions=functions, write_tools={"draft_purchase_request"})
    assert called == []  # not executed
    assert out["pending_actions"] == [{"tool": "draft_purchase_request",
                                       "arguments": {"sku": "T-01", "qty": 121, "reason": "below ROP"}}]
    assert json.loads(field(tool_msgs(fake.sent[1])[0], "content"))["status"] == "awaiting_user_approval"
    assert not (tiny_data / "purchase_requests.csv").exists()


def test_execute_approved_runs_the_action_only_when_called():
    called = []
    functions = {"draft_purchase_request": lambda **kw: called.append(kw) or {"request_id": "PR-0001"}}
    action = {"tool": "draft_purchase_request", "arguments": {"sku": "T-01", "qty": 5, "reason": "r"}}
    assert execute_approved(action, functions) == {"request_id": "PR-0001"}
    assert called == [{"sku": "T-01", "qty": 5, "reason": "r"}]


def test_execute_approved_unknown_tool_is_error():
    assert "error" in execute_approved({"tool": "nope", "arguments": {}}, {})


# ---------- provider errors: a clear message, no traceback ----------

def _response(status):
    return httpx.Response(status, request=httpx.Request("POST", "https://example.test/v1/chat/completions"))


def test_rate_limit_429_returns_a_clear_message():
    err = openai.RateLimitError("rate limited", response=_response(429), body=None)
    out = run_agent("q", FakeClient([err]), M)
    assert out["error"] == "rate_limit" and out["answer"] == RATE_LIMIT_MSG


def test_connection_error_returns_a_clear_message():
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    out = run_agent("q", FakeClient([err]), M)
    assert out["error"] == "provider_error" and out["answer"] == PROVIDER_ERROR_MSG


def test_rate_limit_after_a_tool_call_keeps_the_trace():
    err = openai.RateLimitError("rate limited", response=_response(429), body=None)
    fake = FakeClient([fake_reply(calls=[("c1", "get_stock", '{"sku": "T-01"}')]), err])
    out = run_agent("q", fake, M)
    assert out["error"] == "rate_limit" and len(out["trace"]) == 1 and out["requests"] == 2


# ---------- long results are cut ----------

def test_long_list_results_are_truncated():
    functions = {"big": lambda: {"items": list(range(MAX_ROWS + 10))}}
    fake = FakeClient([fake_reply(calls=[("c1", "big", "{}")]), fake_reply("x")])
    out = run_agent("q", fake, M, functions=functions, tool_schemas=[])
    r = out["trace"][0]["result"]
    assert len(r["items"]) == MAX_ROWS and r["truncated"] is True and r["total_rows"] == MAX_ROWS + 10
