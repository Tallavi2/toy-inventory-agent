# Instructions for AI coding tools (Claude, Cursor, Copilot, Gemini)

Project: an LLM agent that tells a toy-warehouse manager what to reorder today and how much.
The spec is `docs/spec.md`. Read it before writing code; if the code must differ from it, update the spec in the same PR.

## Stack
- Python 3.11, type hints on every function.
- `openai` client against an OpenAI-compatible provider (`BASE_URL`, `MODELS` (or a single `MODEL`), `LLM_API_KEY` from env). Switching provider = config only, never code.
- Streamlit for the UI, pandas for data, pytest for tests, ruff for lint.

## Do
- Every tool returns a JSON-serialisable `dict`. On bad input it returns `{"error": "<reason>"}` and never raises.
- All arithmetic (SS, ROP, EOQ, costs) lives in tool code, never in the model.
- Functions that call the model take `client` as a parameter (so tests can pass `FakeClient`).
- Tests use a fake client, never the real API. Expected values come from the spec, computed by hand.
- Handle edge cases listed in the spec: unknown/ambiguous item, new item, zero demand, seasonal shift.
- One-line commit messages that say what changed and why.

## Don't
- Don't hard-code, print or log the API key. `.env` is git-ignored; only `.env.example` is committed.
- Don't let the agent loop execute `draft_purchase_request`; it returns a pending action for the UI to confirm.
- Don't edit or delete existing tests to make code pass.
- Don't add libraries outside `requirements.txt` without updating it in the same PR.
- Don't commit to `main`; work on a branch and open a PR.
