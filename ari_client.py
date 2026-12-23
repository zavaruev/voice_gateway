"""ARI client: the gateway's ear (and later hand) on Asterisk call control.

The AMI listener (ami_events.py) hears raw channel events; ARI is the Stasis
application interface that can also ANSWER and control a call. This module
keeps the connection contract small: build the events WebSocket URL, parse
JSON events, dispatch them, reconnect forever until stopped.
"""
import asyncio
import json
import logging
from urllib.parse import urlsplit

import aiohttp

logger = logging.getLogger("ari_client")

_RECONNECT_S = 5.0


def events_url(base: str, app: str, user: str, secret: str) -> str:
    """The ARI events WebSocket URL (ws for http, wss for https)."""
    parts = urlsplit(str(base or "").strip())
    scheme = "wss" if parts.scheme == "https" else "ws"
    host = parts.netloc or parts.path
    return f"{scheme}://{host}/ari/events?app={app}&api_key={user}:{secret}"


def parse_event(raw) -> dict | None:
    """One ARI event as a dict, or None for anything that is not an object."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class AriClient:
    """Persistent ARI event session with reconnect; stop() ends it."""

    def __init__(self, base: str, user: str, secret: str, app: str, on_event,
                 reconnect: float = _RECONNECT_S):
        self.base = str(base or "")
        self.user = str(user or "")
        self.secret = str(secret or "")
        self.app = str(app or "")
        self.on_event = on_event
        self.reconnect = float(reconnect)
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    # --- call control (REST actions) ------------------------------------

    async def _api(self, method: str, path: str, params=None):
        """One ARI REST action; None for 204/empty bodies."""
        url = f"{self.base.rstrip('/')}{path}"
        auth = aiohttp.BasicAuth(self.user, self.secret)
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(auth=auth, timeout=timeout) as session:
            async with session.request(method, url, params=params or {}) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"ARI {method} {path}: HTTP {resp.status}")
                if resp.status == 204:
                    return None
                try:
                    return await resp.json()
                except Exception:
                    return None

    async def list_channels(self) -> list[dict]:
        data = await self._api("GET", "/ari/channels")
        return data if isinstance(data, list) else []

    async def originate(self, endpoint: str) -> str:
        """Create a channel to `endpoint` (e.g. PJSIP/102) in this app."""
        data = await self._api(
            "POST", "/ari/channels", {"endpoint": endpoint, "app": self.app}
        )
        return str((data or {}).get("id") or "")

    async def external_media(self, host: str, fmt: str = "slin16") -> str:
        """A media channel that exchanges RTP with `host` (our UDP socket).

        encapsulation=none is NOT supported by Asterisk (501), so rtp it is.
        """
        data = await self._api(
            "POST", "/ari/channels/externalMedia",
            {"app": self.app, "external_host": host, "format": fmt,
             "transport": "udp", "encapsulation": "rtp"},
        )
        return str((data or {}).get("id") or "")

    async def answer(self, channel_id: str) -> None:
        await self._api("POST", f"/ari/channels/{channel_id}/answer")

    async def create_bridge(self) -> str:
        data = await self._api("POST", "/ari/bridges", {"type": "mixing"})
        return str((data or {}).get("id") or "")

    async def add_to_bridge(self, bridge_id: str, channel_id: str) -> None:
        # ONE channel per request: a single call with two channel params
        # silently added only one and the call had no audio (23.12.2026).
        # originate returns before the channel is in Stasis, so a 409 can
        # come back for a moment: retry briefly instead of killing the call.
        last = None
        for _ in range(5):
            try:
                await self._api(
                    "POST", f"/ari/bridges/{bridge_id}/addChannel",
                    {"channel": channel_id},
                )
                return
            except RuntimeError as e:
                last = e
                await asyncio.sleep(0.25)
        if last is not None:
            raise last

    async def delete_channel(self, channel_id: str) -> None:
        await self._api("DELETE", f"/ari/channels/{channel_id}")

    async def run(self) -> None:
        while not self._stopped:
            url = events_url(self.base, self.app, self.user, self.secret)
            try:
                timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.ws_connect(url) as ws:
                        logger.info("ARI connected: app=%s", self.app)
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            ev = parse_event(msg.data)
                            if ev is not None:
                                await self.on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("ARI dropped: %s", type(e).__name__)
            if not self._stopped:
                await asyncio.sleep(self.reconnect)
