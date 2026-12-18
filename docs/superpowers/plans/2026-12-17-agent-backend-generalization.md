# Agent Backend Generalization — Increment 2a

Goal: any OpenAI-compatible agent works as `LLM_BACKEND=openai` (aliases
`hermes`, `agent`) with the model from env; unknown backend names fail fast
at startup instead of silently falling back to Nanobot.

Scope (deliberately small, zero-regression defaults):
- `backends.HermesBackend(url, api_key="", model="")`: payload model =
  constructor model, else `HERMES_MODEL` env, else the historical default
  `omniroute/oc/hy3-free` (production behavior unchanged when env is unset).
- `main.py`: `LLM_MODEL` env (fallback `HERMES_MODEL`); `_build_llm_backend`
  accepts `openai`/`agent` as aliases of `hermes`, passes the model, and
  raises `ValueError` for any other non-empty unknown name. Empty name keeps
  the legacy Nanobot path.

Out of scope: LAN-default de-hardcoding (TTS/STT/Speaker presets), OpenCode
adapter — separate increments.

Tests: `tests/test_llm_backend_selection.py` (written first, watched RED).
