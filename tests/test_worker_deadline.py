"""W1.4 (13.12.2026 review): a timed-out worker thread must stop causing
side effects, and parallel turns must not share the honesty buffers.

Runs only where smolagents is installed (worker image); skips elsewhere.
"""

import asyncio
import json
import os
import sys
import threading
import time

import pytest

pytest.importorskip("smolagents")

_WORKER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "smolagents-worker")
)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

import app as worker_app  # noqa: E402
import tools  # noqa: E402


def _fn(tool):
    return getattr(tool, "func", tool)


def test_media_control_refuses_after_the_deadline(monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "_http_json", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(tools.time, "sleep", lambda _s: None)
    tools.reset_action_events()
    token = tools._DEADLINE.set(time.monotonic() - 1.0)
    try:
        out = _fn(tools.media_control)("media_pause", "", "", "")
    finally:
        tools._DEADLINE.reset(token)
    assert "не выполнено" in out
    assert calls == [], "the service call must never be sent after the deadline"
    events = tools.get_action_events()
    assert events and events[-1]["ok"] is False


def test_ha_action_refuses_after_the_deadline(monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "mcp_call", lambda *a, **k: calls.append(a) or "{}")
    tools.reset_action_events()
    token = tools._DEADLINE.set(time.monotonic() - 1.0)
    try:
        out = _fn(tools.ha_action)("intent__HassTurnOn", "{}")
    finally:
        tools._DEADLINE.reset(token)
    assert "не выполнено" in out
    assert calls == [], "HA must never be called after the deadline"


def test_handle_sets_a_deadline_for_the_worker_thread(monkeypatch):
    seen = {}

    def _fake_run(text, context, hist):
        seen["deadline"] = tools._DEADLINE.get()
        return "готово"

    monkeypatch.setattr(worker_app, "_run_agent", _fake_run)

    async def _collect():
        req = worker_app.InvokeRequest(text="x", session_id="t", stream_name="kitchen")
        return [c async for c in worker_app._handle(req)]

    asyncio.run(_collect())
    assert seen["deadline"] is not None
    assert seen["deadline"] > time.monotonic()


@pytest.mark.asyncio
async def test_parallel_turns_never_run_the_agent_concurrently(monkeypatch):
    """The honesty buffers are process-global; two agent runs at once let
    one turn's reset/veto see the other turn's events. Single-flight."""
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def _fake_run(text, context, hist):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            time.sleep(0.3)
            return "готово"
        finally:
            with lock:
                active["now"] -= 1

    monkeypatch.setattr(worker_app, "_run_agent", _fake_run)

    async def _collect(txt):
        req = worker_app.InvokeRequest(text=txt, session_id=txt, stream_name="kitchen")
        return [c async for c in worker_app._handle(req)]

    await asyncio.gather(_collect("a"), _collect("b"))
    assert active["max"] == 1, (
        f"agent runs overlapped x{active['max']} — honesty buffers are shared"
    )


def test_the_model_gets_three_short_attempts(monkeypatch):
    """A flaky free pool: 40 s x 3 shots inside the 120 s budget beats
    60 s x 2, which one slow provider can consume entirely (23.12.2026)."""
    captured = {}

    class FakeModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(worker_app, "OpenAIModel", FakeModel)
    monkeypatch.setattr(worker_app.config, "LLM_CALL_TIMEOUT", 40.0, raising=False)
    monkeypatch.setattr(worker_app.config, "LLM_MAX_RETRIES", 2, raising=False)

    worker_app._build_model(True)

    assert captured["client_kwargs"] == {"timeout": 40.0, "max_retries": 2}
    assert captured["api_base"].endswith("/v1")
