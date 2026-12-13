"""Publish voice-gateway events into the NVR's audio-event stream.

The NVR is the house's event journal. Its audio detector (YAMNet) publishes
sound events to NATS `cameras.<camera_id>.audio`, the backend stores them in
`audio_events` and the UI and notification channels read them from there.

A wake word is an audio event too, but it is NOT something YAMNet can find:
the model has no wake-word class and fires plain `speech` on any speech,
television included. The authoritative detector is this gateway (per-room
Vosk streaming matcher with measured token allowlists, AGC and gates), so the
event is published FROM here into the same channel instead of being detected
twice. The design is `docs/superpowers/specs/2026-12-07-wake-word-nvr-events-design.md`.

Two deliberate choices:

* A raw asyncio NATS PUB, not a client library. The whole use is one
  fire-and-forget message; a library would add a dependency and a reconnect
  state machine for nothing. PING/PONG is the flush barrier: the server
  answers PONG only after it has processed what was sent before it.
* Failures never raise. This runs in the wake path, and an NVR that is down
  must cost a log line, not the turn that woke us.
"""

import asyncio
import json
import logging
import math
import os
import time

logger = logging.getLogger("nvr_events")

# Room -> NVR camera UUID lives in env, one variable per room, with the room
# name uppercased exactly like every other per-room setting in this project
# (`CAMERA_PLAY_AUDIO_URL_CAMERA-CORRIDOR1`): a hyphen is legal in an env name,
# and rewriting it to an underscore would silently lose the room.
_CAMERA_ID_PREFIX = "NVR_CAMERA_ID_"

# The subject the NVR's backend already subscribes to. It unmarshals the
# payload as its own AudioEventMessage, so the keys below are a contract.
_SUBJECT_TEMPLATE = "cameras.{camera_id}.audio"

# The NVR's event class for this event. It is NOT in the backend's
# `domain.AudioClasses` on purpose: that list is the YAMNet detection
# vocabulary offered in the per-camera settings, and YAMNet can never produce
# this class. The UI has its own display label for it.
EVENT_CLASS = "wake_word"

_DEFAULT_NATS_PORT = 4222


# Runtime room -> camera UUID from the NVR voice config (set_camera_ids).
# Checked BEFORE env: the NVR owns its cameras, so a stale hand-written
# variable must not win; env stays for rooms not migrated to the pull yet.
_RUNTIME_IDS: dict[str, str] = {}


def set_camera_ids(mapping: dict[str, str]) -> None:
    """Replace the runtime room -> camera map (the NVR is the source)."""
    _RUNTIME_IDS.clear()
    for room, cam in (mapping or {}).items():
        room, cam = str(room).strip().lower(), str(cam).strip()
        if room and cam:
            _RUNTIME_IDS[room] = cam


# NATS address from the NVR voice config; empty means "use NVR_NATS_URL".
_RUNTIME_NATS_URL = ""


def set_nats_url(url: str) -> None:
    """Set the NATS address from the NVR config (empty restores the env)."""
    global _RUNTIME_NATS_URL
    _RUNTIME_NATS_URL = str(url or "").strip()


def nats_url() -> str:
    """The NATS address to publish to: the NVR's config first, env second."""
    return _RUNTIME_NATS_URL or (os.getenv("NVR_NATS_URL") or "").strip()


def camera_id_for(room: str) -> str:
    """The NVR camera UUID for `room`, or "" when unmapped."""
    runtime = _RUNTIME_IDS.get(str(room).strip().lower())
    if runtime:
        return runtime
    # The f-string IS the wiring: the per-room scheme is built at runtime, so a
    # literal search for the full name finds nothing (the doc gate resolves
    # this prefix on purpose).
    return (os.getenv(f"NVR_CAMERA_ID_{room.upper()}") or "").strip()


def build_wake_event(
    room: str,
    wake: str = "computer",
    peak: int = 0,
    now: float | None = None,
) -> dict:
    """The NVR AudioEventMessage for one fired wake.

    `confidence` is 1.0 because the event is only built after the gateway's
    gates and arbitration confirmed it -- it is not a model score, and the
    NVR's confidence bar shows "confirmed", not "likely". `loudness_db` is
    the dBFS of the measured peak (0 dBFS = full scale), the same unit the
    NVR uses for its own detector's events. `duration_sec` is 0: the word's
    exact length is not measured, and a made-up number would be worse than
    an honest zero. The room travels in metadata because the NVR knows the
    camera, not our room names.
    """
    peak = max(0, int(peak))
    # 20*log10(peak/32768); a zero peak is floored well below any real level.
    loudness = (
        20.0 * math.log10(peak / 32768.0) if peak > 0 else -100.0
    )
    return {
        "camera_id": camera_id_for(room),
        "timestamp": time.time() if now is None else now,
        "event_class": EVENT_CLASS,
        "confidence": 1.0,
        "loudness_db": round(loudness, 1),
        "duration_sec": 0.0,
        "metadata": {
            "room": room,
            "wake": wake,
            "peak": peak,
            "source": "voice_gateway",
        },
    }


async def _publish(
    url: str, subject: str, payload: bytes, timeout: float = 2.0
) -> None:
    """Send ONE NATS PUB message, confirm the server took it, close.

    The protocol use is four lines: CONNECT, PUB, PING, and wait for PONG.
    Any exception propagates to `publish_wake`, which logs it.
    """
    rest = url.split("://", 1)[-1]
    host, _, port = rest.partition(":")
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, int(port or _DEFAULT_NATS_PORT)), timeout
    )
    try:
        writer.write(
            b'CONNECT {"verbose":false,"pedantic":false,'
            b'"lang":"python","version":"voice_gateway","protocol":1}\r\n'
        )
        writer.write(
            f"PUB {subject} {len(payload)}\r\n".encode() + payload + b"\r\nPING\r\n"
        )
        await writer.drain()
        # The server speaks first (INFO); skip everything until PONG.
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout)
            if not line or line.startswith(b"PONG"):
                return
            if line.startswith(b"-ERR"):
                raise RuntimeError(line.decode(errors="replace").strip())
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def publish_wake(
    room: str, wake: str = "computer", peak: int = 0
) -> bool:
    """Publish a fired wake as an NVR audio event. Never raises.

    Returns True only when the NVR acknowledged the message. An empty
    `NVR_NATS_URL` is the off switch, and an unmapped room is refused rather
    than published under an invented id (the NVR would drop it anyway).
    """
    url = nats_url()
    if not url:
        return False
    camera_id = camera_id_for(room)
    if not camera_id:
        logger.warning(
            f"[{room}] NVR wake event skipped: no {_CAMERA_ID_PREFIX}{room.upper()}"
        )
        return False

    event = build_wake_event(room, wake=wake, peak=peak)
    payload = json.dumps(event, ensure_ascii=False).encode()
    subject = _SUBJECT_TEMPLATE.format(camera_id=camera_id)
    try:
        await _publish(url, subject, payload)
    except Exception as e:  # never into the audio path
        logger.warning(f"[{room}] NVR wake event not delivered: {e!r}")
        return False
    logger.info(
        f"[{room}] NVR wake event published: {EVENT_CLASS} "
        f"(camera {camera_id[:8]}, peak {int(peak)})"
    )
    return True
