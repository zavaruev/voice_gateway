"""W2.2 (13.12.2026): no LLM backend call may hang forever.

- HermesBackend POST carried no timeout at all: a trickling endpoint held
  the voice turn (and the camera's _processing_utterance flag) forever.
- NanobotBackend's per-message 45 s wait reset on every trickle message:
  unbounded total.
- stream_chat's budget was per-target, so failover doubled the promised
  90 s. One deadline per turn now.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

import backends


class _FakeResp:
    status = 200

    def __init__(self, lines):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    @property
    def content(self):
        async def gen():
            for line in self._lines:
                yield line
        return gen()


@pytest.mark.asyncio
async def test_hermes_session_carries_total_and_sock_read_timeouts(monkeypatch):
    captured = {}

    class _Sess:
        def __init__(self, *a, **kw):
            captured.update(kw)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, *a, **k):
            lines = [
                'data: {"choices":[{"delta":{"content":"[neutral] Привет."}}]}\n',
                "data: [DONE]\n",
            ]
            return _FakeResp([line.encode() for line in lines])

    monkeypatch.setattr(backends.aiohttp, "ClientSession", _Sess)
    be = backends.HermesBackend(url="http://x", api_key="")
    q = asyncio.Queue()
    await asyncio.wait_for(
        be.generate_response("t", "s", "test", q), timeout=5
    )
    timeout = captured.get("timeout")
    assert timeout is not None, "Hermes ClientSession built without a timeout"
    assert timeout.total == backends._HERMES_TOTAL_S
    assert timeout.sock_read == backends._HERMES_SOCK_READ_S


@pytest.mark.asyncio
async def test_nanobot_trickle_ends_at_the_total_deadline(monkeypatch):
    monkeypatch.setattr(backends, "_NANOBOT_TOTAL_S", 0.3)
    from aiohttp import WSMsgType

    class _WS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send_json(self, *a, **k):
            return None

        async def receive(self):
            return SimpleNamespace(
                type=WSMsgType.TEXT,
                data=json.dumps({"type": "message", "text": "привет. "}),
            )

    class _Sess:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def ws_connect(self, *a, **k):
            return _WS()

    monkeypatch.setattr(backends.aiohttp, "ClientSession", _Sess)
    be = backends.NanobotBackend(url="ws://x", token="t", salt="")
    q = asyncio.Queue()
    # Without a total bound this trickle never ends; wait_for turns the
    # hang into a readable failure instead of a stuck suite.
    await asyncio.wait_for(be.generate_response("t", "s", "test", q), timeout=5)
    items = []
    while not q.empty():
        items.append(q.get_nowait())
    assert items and items[-1] is None, items


def test_call_budget_uses_backend_total_plus_margin():
    assert backends.call_budget(SimpleNamespace(total_timeout=300)) == 330.0
    assert backends.call_budget(SimpleNamespace()) == 330.0
