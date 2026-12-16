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
