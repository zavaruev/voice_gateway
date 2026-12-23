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
