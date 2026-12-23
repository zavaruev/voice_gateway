"""ARI client: the gateway's ear on Asterisk call control.

The AMI listener (ami_events.py) hears raw channel events; ARI is the
Stasis application interface that can also ANSWER and control a call. This
file pins the connection contract: the events WebSocket URL, JSON parsing,
and a live round trip against a fake ARI server.
"""

import asyncio
import json

import pytest
from aiohttp import web

import ari_client


def test_events_url_carries_the_app_and_credentials():
    url = ari_client.events_url("http://127.0.0.1:8088", "dobby", "u", "s")
    assert url == "ws://127.0.0.1:8088/ari/events?app=dobby&api_key=u:s"


def test_an_https_base_becomes_wss():
    url = ari_client.events_url("https://ari.example/", "app", "u", "s")
    assert url.startswith("wss://ari.example/ari/events?")


def test_parse_event_reads_json_and_skips_garbage():
    assert ari_client.parse_event('{"type": "StasisStart"}') == {"type": "StasisStart"}
    assert ari_client.parse_event("not json") is None
    assert ari_client.parse_event("[]") is None


@pytest.mark.asyncio
async def test_client_receives_ari_events():
    received = []

    async def handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps({"type": "StasisStart",
                                     "channel": {"id": "c1"}}))
        await asyncio.sleep(0.2)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/ari/events", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    async def on_event(ev):
        received.append(ev)
        client.stop()

    client = ari_client.AriClient(
        f"http://127.0.0.1:{port}", "u", "s", "dobby", on_event, reconnect=0.05
    )
    try:
        await asyncio.wait_for(client.run(), timeout=5)
    finally:
        await runner.cleanup()

    assert received and received[0]["type"] == "StasisStart"


class _FakeResp:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class _FakeSession:
    calls = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def request(self, method, url, params=None):
        _FakeSession.calls.append((method, url, params or {}))
        if url.endswith("/ari/channels"):
            return _FakeResp(200, {"id": "chan-1"})
        if url.endswith("/ari/bridges"):
            return _FakeResp(200, {"id": "bridge-1"})
        return _FakeResp(204)


def _client():
    return ari_client.AriClient("http://ari", "u", "s", "dobby", on_event=None)


def test_originate_creates_a_channel_in_the_app(monkeypatch):
    _FakeSession.calls = []
    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _FakeSession)

    chan = asyncio.run(_client().originate("PJSIP/102"))

    assert chan == "chan-1"
    method, url, params = _FakeSession.calls[-1]
    assert method == "POST" and url == "http://ari/ari/channels"
    assert params["endpoint"] == "PJSIP/102" and params["app"] == "dobby"


def test_a_bridge_takes_its_channels_one_at_a_time(monkeypatch):
    # One request with two channel params added only one of them and the
    # call had no audio (live, 23.12.2026).
    _FakeSession.calls = []
    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _FakeSession)
    client = _client()

    bridge = asyncio.run(client.create_bridge())
    asyncio.run(client.add_to_bridge(bridge, "c1"))
    asyncio.run(client.add_to_bridge(bridge, "c2"))

    assert bridge == "bridge-1"
    adds = [c for c in _FakeSession.calls if c[1].endswith("/addChannel")]
    assert len(adds) == 2
    assert [c[2]["channel"] for c in adds] == ["c1", "c2"]


def test_answer_and_hangup_are_sent(monkeypatch):
    _FakeSession.calls = []
    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _FakeSession)
    client = _client()

    asyncio.run(client.answer("c1"))
    asyncio.run(client.delete_channel("c1"))

    assert ("POST", "http://ari/ari/channels/c1/answer", {}) in _FakeSession.calls
    assert ("DELETE", "http://ari/ari/channels/c1", {}) in _FakeSession.calls


def test_list_channels_reads_the_channel_array(monkeypatch):
    _FakeSession.calls = []
    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _FakeSession)
    monkeypatch.setattr(_FakeSession, "request", lambda self, method, url, params=None: (
        _FakeSession.calls.append((method, url, params or {})) or
        _FakeResp(200, [{"id": "c1", "name": "PJSIP/102-1", "state": "Ring"}])
    ))

    channels = asyncio.run(_client().list_channels())

    assert channels[0]["id"] == "c1"
    assert _FakeSession.calls[-1][0] == "GET"
    assert _FakeSession.calls[-1][1].endswith("/ari/channels")


def test_external_media_requests_the_rtp_bridge(monkeypatch):
    _FakeSession.calls = []
    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _FakeSession)

    asyncio.run(_client().external_media("127.0.0.1:50558"))

    method, url, params = _FakeSession.calls[-1]
    assert method == "POST" and url == "http://ari/ari/channels/externalMedia"
    assert params == {
        "app": "dobby", "external_host": "127.0.0.1:50558",
        "format": "slin16", "transport": "udp", "encapsulation": "rtp",
    }


def test_add_to_bridge_retries_while_the_channel_enters_stasis(monkeypatch):
    """originate returns before the channel is in Stasis; addChannel can
    answer 409 for a moment (23.12.2026: the call died right here)."""
    calls = []

    class _Resp:
        def __init__(self, status):
            self.status = status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class _Sess:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def request(self, method, url, params=None):
            calls.append(url)
            return _Resp(409 if len(calls) < 3 else 204)

    monkeypatch.setattr(ari_client.aiohttp, "ClientSession", _Sess)

    asyncio.run(_client().add_to_bridge("b1", "c1"))

    assert len(calls) == 3
