"""Settings checks. These use fake keys only; no real key is ever read or sent."""

from src import config


def test_hebrew_placeholder_key_is_reported_and_no_client_is_made(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "כאן_המפתח_שלך")
    assert "טקסט לדוגמה" in config.key_problem()
    assert config.make_client() is None  # before: the client was made and crashed on the first request


def test_plain_ascii_key_is_fine(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "  fake-test-key-123 ")
    assert config.key_problem() is None
    assert config.make_client() is not None


def test_missing_key_is_not_a_key_problem(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert config.key_problem() is None
    assert config.make_client() is None


def test_client_waits_and_retries_on_a_per_minute_limit(monkeypatch):
    # live app, 26.12.2026: the second question in a minute hit Groq's 8K tokens-per-minute limit (429).
    # The openai client waits the provider's retry-after (up to 60 s) between retries, so 3 retries
    # turn most per-minute limits into a slower answer instead of an error.
    monkeypatch.setenv("BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-test-key-123")
    client = config.make_client()
    assert client is not None and client.max_retries >= 3
