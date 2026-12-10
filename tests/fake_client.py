"""A fake OpenAI client for tests, from the session 5 notebook (HM_05, cell 4).

It returns replies fixed in advance, in the real ChatCompletion format, and keeps a copy of every request
in .sent. No API, no quota. A reply may also be an exception instance, which is raised instead.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

from openai.types.chat import ChatCompletion


def fake_reply(text: str | None = None, calls=(), prompt_tokens: int = 10) -> ChatCompletion:
    """A reply in the library's real format. calls: list of (id, name, arguments_json)."""
    tool_calls = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}}
                  for i, n, a in calls] or None
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop",
                     "message": {"role": "assistant", "content": text, "tool_calls": tool_calls}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 5, "total_tokens": prompt_tokens + 5},
    })


class FakeClient:
    """Returns the replies in order and stores a copy of each request in self.sent."""

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        assert self.replies, "the agent sent more requests than the test expects"
        self.sent.append(copy.deepcopy(kw))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def field(m, key):
    """A message can be a dict or a library object."""
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)
