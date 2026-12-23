"""Asterisk AMI listener: live SIP events for house announcements.

Why AMI and not the NVR's SIP API: its call journal is written when a call
ends (one INSERT carrying the result), so an announcement from it is always
late. AMI streams DialBegin the moment a camera or the panel starts calling.
The protocol is plain text: `Key: value` lines, one event per blank line.
"""
import asyncio
import logging
from dataclasses import dataclass

logger = logging.getLogger("ami_events")

_RECONNECT_S = 5.0


@dataclass
class AmiEvent:
    event: str
    fields: dict


def parse_block(block) -> AmiEvent | None:
    """One AMI message (lines up to a blank line) as an event, or None."""
    lines = block.splitlines() if isinstance(block, str) else list(block)
    fields = {}
    for line in lines:
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    event = fields.pop("Event", "")
    return AmiEvent(event, fields) if event else None


def extensions_of(ev: AmiEvent) -> list[str]:
    """Every extension the event names, caller side first.

    DialBegin fields differ by direction: an inbound camera call carries
    Channel/CallerIDNum for the camera, while a DIALED camera line puts it in
    DestChannel/DestCallerIDNum (captured live 23.12.2026).
    """
    out: list[str] = []
    for key in ("CallerIDNum", "DestCallerIDNum"):
        value = str(ev.fields.get(key) or "").strip()
        if value and value != "<unknown>":
            out.append(value)
    for key in ("Channel", "DestChannel"):
        channel = str(ev.fields.get(key) or "")
        if "/" in channel:
            value = channel.split("/", 1)[1].split("-", 1)[0]
            if value:
                out.append(value)
    return out


def room_of_event(ev: AmiEvent, accounts: dict) -> str | None:
    """The room a DialBegin rings for, when a camera or intercom calls.

    accounts is number -> {"display_name", "kind", ...} from the NVR SIP API;
    calls from app lines (3XX) or unknown numbers are not house events.
    """
    if ev.event != "DialBegin":
        return None
    for ext in extensions_of(ev):
        account = accounts.get(ext)
        if not account:
            continue
        if str(account.get("kind") or "") == "app":
            # Operator phones are not house events: only cameras and intercoms.
            continue
        return str(account.get("display_name") or "") or None
    return None


class AmiListener:
    """Persistent AMI session: log in with events on, dispatch parsed events.

    Reconnects forever with a fixed delay; stop() ends the loop.
    """

    def __init__(self, addr: str, user: str, secret: str, on_event,
                 reconnect: float = _RECONNECT_S):
        self.addr = str(addr or "")
        self.user = str(user or "")
        self.secret = str(secret or "")
        self.on_event = on_event
        self.reconnect = float(reconnect)
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def _endpoints(self) -> list[tuple[str, int]]:
        host, _, port = self.addr.partition(":")
        number = int(port or 5038)
        out = [(host or "127.0.0.1", number)]
        if out[0][0] not in ("127.0.0.1", "localhost"):
            # The address may be a compose service name that does not exist in
            # this network; Asterisk runs on the same host (host network).
            out.append(("127.0.0.1", number))
        return out

    async def run(self) -> None:
        while not self._stopped:
            for host, port in self._endpoints():
                if self._stopped:
                    return
                try:
                    await self._session(host, port)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning(
                        "AMI %s:%s dropped: %s", host, port, type(e).__name__)
                    continue
                if self._stopped:
                    return
            if not self._stopped:
                await asyncio.sleep(self.reconnect)

    async def _session(self, host: str, port: int) -> None:
        reader, writer = await asyncio.open_connection(host, port)
        logger.info("AMI connected: %s:%s", host, port)
        try:
            writer.write(
                (
                    f"Action: Login\r\nUsername: {self.user}\r\n"
                    f"Secret: {self.secret}\r\nEvents: on\r\n\r\n"
                ).encode()
            )
            await writer.drain()
            block: list[str] = []
            while not self._stopped:
                line = await reader.readline()
                if not line:
                    raise ConnectionError("AMI closed the connection")
                text = line.decode("utf-8", "replace").rstrip("\r\n")
                if text:
                    block.append(text)
                    continue
                if block:
                    ev = parse_block(block)
                    block = []
                    if ev is not None:
                        await self.on_event(ev)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
