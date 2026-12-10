"""Provider and model settings, read only from environment variables (.env locally, Secrets in the demo).

Switching provider or model is a config change, never a code change (project guidelines, section 4).
The API key is read here and passed straight to the client. It is never printed or logged.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()  # reads .env if it exists; real environment variables win


def model_choices() -> list[str]:
    """Models offered in the sidebar: MODELS="a,b" if set, else just MODEL."""
    raw = os.getenv("MODELS") or os.getenv("MODEL") or ""
    return [m.strip() for m in raw.split(",") if m.strip()]


def make_client():
    """An OpenAI-compatible client for BASE_URL with LLM_API_KEY.

    Returns None when the settings are missing, so the app can show a clear message instead of crashing.
    """
    from openai import OpenAI

    base_url, key = os.getenv("BASE_URL"), os.getenv("LLM_API_KEY")
    if not base_url or not key:
        return None
    return OpenAI(base_url=base_url, api_key=key, max_retries=1, timeout=60)
