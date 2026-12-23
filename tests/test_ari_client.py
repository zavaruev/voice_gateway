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
