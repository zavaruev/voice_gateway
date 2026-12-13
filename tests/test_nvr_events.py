"""Wake word as an NVR audio event (`nvr_events.py`).

The NVR's audio pipeline publishes sound events to NATS
`cameras.<camera_id>.audio`, and its backend stores them in `audio_events`.
The wake word cannot be detected by the NVR's YAMNet classifier, so the
gateway -- the authoritative detector -- publishes it into that same channel.

These tests pin the payload CONTRACT (the keys and types the NVR's
`AudioEventMessage` unmarshals), the per-room env mapping, and the one rule
that matters most in a live audio path: a missing or broken NVR must never
raise, block, or otherwise disturb the wake that produced the event.

Runs inside the voice_gateway image like the rest of the suite.
"""

import asyncio
import json

import pytest

import nvr_events


LIVINGROOM_ID = "e21e0a29-be66-4f2b-b245-e6383bbec74d"
CORRIDOR_ID = "adf08108-a2b7-4e60-a991-7be81a4decd9"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """No test may inherit a mapping or a URL from the environment."""
    monkeypatch.delenv("NVR_NATS_URL", raising=False)
    for room in ("LIVINGROOM", "KITCHEN", "CAMERA-CORRIDOR1"):
        monkeypatch.delenv(f"NVR_CAMERA_ID_{room}", raising=False)


# --- payload contract ------------------------------------------------------


def test_payload_matches_the_nvr_audio_event_contract(monkeypatch):
    """The keys must be exactly the ones `AudioEventMessage` unmarshals.

    A renamed key would not fail loudly: the NVR's json.Unmarshal leaves the
    field zero, so the event would still save -- with an empty camera id and
    be dropped, or with class "" and be unreadable in the journal.
    """
    monkeypatch.setenv("NVR_CAMERA_ID_LIVINGROOM", LIVINGROOM_ID)
    ev = nvr_events.build_wake_event(
        "livingroom", wake="computer", peak=16384, now=1000.0
    )
    assert ev["camera_id"] == LIVINGROOM_ID
    assert ev["timestamp"] == 1000.0
    assert ev["event_class"] == "wake_word"
    assert 0.0 < ev["confidence"] <= 1.0
    # 16384 is half scale -> 20*log10(0.5) = -6.02 dBFS
    assert ev["loudness_db"] == pytest.approx(-6.0, abs=0.1)
    assert ev["duration_sec"] == 0.0
    assert ev["metadata"]["room"] == "livingroom"
    assert ev["metadata"]["wake"] == "computer"
    assert ev["metadata"]["peak"] == 16384
    assert ev["metadata"]["source"] == "voice_gateway"


def test_payload_is_json_serialisable():
    """NATS carries bytes; the payload must round-trip through json."""
    ev = nvr_events.build_wake_event("kitchen", wake="dobbi", peak=100, now=1.5)
    assert json.loads(json.dumps(ev)) == ev


def test_a_silent_peak_does_not_divide_by_zero():
    ev = nvr_events.build_wake_event("kitchen", wake="computer", peak=0, now=1.0)
    assert ev["loudness_db"] < -90


# --- env mapping -----------------------------------------------------------


def test_hyphenated_room_uses_the_same_env_scheme(monkeypatch):
    """`camera-corridor1` -> `NVR_CAMERA_ID_CAMERA-CORRIDOR1`.

    The same convention as CAMERA_PLAY_AUDIO_URL_CAMERA-CORRIDOR1: a hyphen is
    legal in an env name, and a "cleaner" underscore would silently mismatch
    the compose entry and lose the room.
    """
    monkeypatch.setenv(f"NVR_CAMERA_ID_CAMERA-CORRIDOR1", CORRIDOR_ID)
    assert nvr_events.camera_id_for("camera-corridor1") == CORRIDOR_ID


def test_no_camera_mapping_means_no_event(monkeypatch):
    """An unmapped room refuses; it must not publish under a made-up id."""
    monkeypatch.setenv("NVR_NATS_URL", "nats://127.0.0.1:4222")
    assert nvr_events.camera_id_for("kitchen") == ""
    assert (
        asyncio.run(nvr_events.publish_wake("kitchen", wake="computer", peak=1000))
        is False
    )


def test_empty_url_means_off(monkeypatch):
    """Empty URL is the off switch even when a mapping exists."""
    monkeypatch.setenv("NVR_CAMERA_ID_LIVINGROOM", LIVINGROOM_ID)
    assert (
        asyncio.run(
            nvr_events.publish_wake("livingroom", wake="computer", peak=1000)
        )
        is False
    )


# --- the wire --------------------------------------------------------------

# --- real round trip against a minimal NATS server -------------------------


class _FakeNATS:
    """Minimal NATS server: reads CONNECT/PUB/PING, answers PONG."""

    def __init__(self):
        self.messages: list[tuple[str, bytes]] = []
        self._server: asyncio.AbstractServer | None = None

    async def _handler(self, reader, writer):
        writer.write(b'INFO {"server_id":"test"}\r\n')
        await writer.drain()
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                if line.startswith(b"PUB "):
                    parts = line.split()
                    subject, size = parts[1].decode(), int(parts[2])
                    payload = await reader.readexactly(size + 2)  # + CRLF
                    self.messages.append((subject, payload[:-2]))
                elif line.startswith(b"PING"):
                    writer.write(b"PONG\r\n")
                    await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._handler, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *_exc):
        self._server.close()
        await self._server.wait_closed()

    @property
    def port(self) -> int:
        return self._server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
async def test_the_event_reaches_nats_on_the_nvr_subject(monkeypatch):
    monkeypatch.setenv("NVR_CAMERA_ID_LIVINGROOM", LIVINGROOM_ID)
    async with _FakeNATS() as srv:
        monkeypatch.setenv("NVR_NATS_URL", f"nats://127.0.0.1:{srv.port}")
        ok = await nvr_events.publish_wake(
            "livingroom", wake="computer", peak=4096
        )
    assert ok is True
    assert len(srv.messages) == 1
    subject, payload = srv.messages[0]
    assert subject == f"cameras.{LIVINGROOM_ID}.audio"
    ev = json.loads(payload)
    assert ev["event_class"] == "wake_word"
    assert ev["camera_id"] == LIVINGROOM_ID


@pytest.mark.asyncio
async def test_a_broken_nvr_never_raises_into_the_audio_path(monkeypatch):
    """The wake path calls this fire-and-forget: a dead NVR must be a log
    line, never an exception that could break the turn that woke us."""
    monkeypatch.setenv("NVR_CAMERA_ID_LIVINGROOM", LIVINGROOM_ID)
    monkeypatch.setenv("NVR_NATS_URL", "nats://127.0.0.1:1")  # refused
    assert (
        await nvr_events.publish_wake("livingroom", wake="computer", peak=1000)
        is False
    )


def test_runtime_camera_ids_win_over_env(monkeypatch):
    """NVR-конфиг приходит с живыми UUID: env может быть устаревшим."""
    monkeypatch.setenv("NVR_CAMERA_ID_PANTRY", "old")
    nvr_events.set_camera_ids({"pantry": "new"})
    try:
        assert nvr_events.camera_id_for("pantry") == "new"
    finally:
        nvr_events.set_camera_ids({})


def test_env_fills_rooms_the_runtime_map_lacks(monkeypatch):
    monkeypatch.setenv("NVR_CAMERA_ID_KITCHEN", "env-id")
    nvr_events.set_camera_ids({"pantry": "new"})
    try:
        assert nvr_events.camera_id_for("kitchen") == "env-id"
    finally:
        nvr_events.set_camera_ids({})


def test_set_camera_ids_replaces_the_whole_map():
    nvr_events.set_camera_ids({"a": "1", "b": "2"})
    nvr_events.set_camera_ids({"a": "3"})
    try:
        assert nvr_events.camera_id_for("a") == "3"
        # A room unticked on the NVR no longer publishes under the old id.
        assert nvr_events.camera_id_for("b") == ""
    finally:
        nvr_events.set_camera_ids({})


def test_the_nats_url_comes_from_the_nvr_config_first(monkeypatch):
    """The NATS address rides in the same config as the camera UUIDs: the
    manual variable stays as fallback, but must not beat the NVR."""
    monkeypatch.setenv("NVR_NATS_URL", "nats://env:4222")
    nvr_events.set_nats_url("nats://nvr:4222")
    try:
        assert nvr_events.nats_url() == "nats://nvr:4222"
        nvr_events.set_nats_url("")
        assert nvr_events.nats_url() == "nats://env:4222"
    finally:
        nvr_events.set_nats_url("")
