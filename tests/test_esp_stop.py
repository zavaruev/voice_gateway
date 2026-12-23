"""The «заткнись» stop word on ESP satellites (21.12.2026).

The camera path had the emergency stop since 13.12; the ESP path had none, so
«заткнись» went to the LLM as an ordinary command. One word, no synonyms (the
camera rule), optional wake prefix; it cancels the current turn instead of
opening a follow-up window.
"""

import asyncio

import pytest

import main as m
from camera_client import _STOP_CONFIRM_PHRASE


class _WS:
    def __init__(self):
        self.sent = []

    async def send_json(self, msg):
        self.sent.append(msg)


@pytest.mark.parametrize(
    "text",
    [
        "заткнись",
        "Заткнись!",
        "компьютер, заткнись",
        "Компьютер заткнись!",
        "домовой заткнись",
    ],
)
def test_stop_word_variants(text):
    assert m.is_stop_command(text) is True


@pytest.mark.parametrize(
    "text",
    ["молчи", "хватит", "заткнись пожалуйста", "не заткнись", "", "компьютер"],
)
def test_non_stop_texts(text):
    assert m.is_stop_command(text) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["LISTENING", "PROCESSING"])
async def test_stop_without_playback_answers_and_stands_by(monkeypatch, status):
    """PROCESSING alone is not an active turn: the dispatch may not have
    started yet, and a flag nobody consumes left the device stuck (21.12)."""
    spoken, standby = [], []

    async def fake_tts(text, ws, sid, state):
        spoken.append(text)

    async def fake_standby(ws, state):
        standby.append(True)

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    monkeypatch.setattr(m, "reset_to_standby", fake_standby)

    active = await m._esp_emergency_stop(_WS(), {"sid": "s1", "status": status})

    assert active is False
    assert spoken == [_STOP_CONFIRM_PHRASE]
    assert standby == [True]


@pytest.mark.asyncio
async def test_stop_during_speech_flags_the_turn_without_interleaving_audio(
    monkeypatch,
):
    spoken = []

    async def fake_tts(text, ws, sid, state):
        spoken.append(text)

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    state = {"sid": "s1", "status": "SPEAKING", "watchdog": None}

    assert await m._esp_emergency_stop(_WS(), state) is True
    assert state["stop_requested"] is True
    assert spoken == [], "the turn's finaliser speaks the confirmation, not us"


@pytest.mark.asyncio
async def test_finaliser_confirms_and_closes_a_stopped_turn(monkeypatch):
    spoken, standby = [], []

    async def fake_tts(text, ws, sid, state):
        spoken.append(text)

    async def fake_standby(ws, state):
        standby.append(True)

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    monkeypatch.setattr(m, "reset_to_standby", fake_standby)
    state = {"sid": "s1", "stop_requested": True}

    assert await m._finalize_turn_followup(_WS(), state, "длинный ответ") is False
    assert spoken == [_STOP_CONFIRM_PHRASE]
    assert standby == [True]
    assert "stop_requested" not in state


@pytest.mark.asyncio
async def test_echo_guard_still_attempts_stt_for_the_stop_word(monkeypatch):
    """After playback the guard lingers 3 s; «заткнись» said in that margin
    was dropped before STT (21.12). With barge on the utterance reaches the
    gates marked stop-only, and the marker does not leak afterwards."""
    import time

    import camera_client

    calls = []

    async def fake_gates(frames, state, decoder=None):
        calls.append(state.get("_barge_only"))
        return False, 0.0, 0.0, decoder or object()

    monkeypatch.setattr(m, "_process_audio_metrics_and_gates", fake_gates)
    monkeypatch.setattr(m, "ESP_STOP_BARGE", True)
    monkeypatch.setattr(camera_client, "GLOBAL_TTS_UNTIL", time.time() + 10)
    state = {"status": "LISTENING", "sid": "s1"}

    await m.process_audio_and_send([b"x"] * 16, state, _WS())

    assert calls == [True]
    assert "_barge_only" not in state


@pytest.mark.asyncio
async def test_echo_guard_skips_when_barge_is_off(monkeypatch):
    import time

    import camera_client

    monkeypatch.setattr(m, "ESP_STOP_BARGE", False)
    monkeypatch.setattr(camera_client, "GLOBAL_TTS_UNTIL", time.time() + 10)
    state = {"status": "SPEAKING", "sid": "s1"}

    await m.process_audio_and_send([], state, _WS())

    assert "_barge_only" not in state
    assert state["status"] == "LISTENING"


@pytest.mark.asyncio
async def test_barge_utterance_that_is_not_stop_never_reaches_the_llm(
    monkeypatch,
):
    dispatched = []

    async def fake_dispatch(*args, **kwargs):
        dispatched.append(args)

    monkeypatch.setattr(m, "_dispatch_hermes", fake_dispatch)
    monkeypatch.setattr(m, "llm_backend", object())
    monkeypatch.setattr(m, "LLM_BACKEND", "cascade")
    state = {
        "_barge_only": True,
        "status": "SPEAKING",
        "sid": "s1",
        "mac": "AA:BB",
        "last_activity": 0.0,
    }

    await m._handle_successful_transcription(
        "включи свет", "uid", state, _WS(), 0.0, 0.0
    )

    assert dispatched == []
    assert "_barge_only" not in state
    assert state["status"] == "LISTENING"


class _Vad:
    def reset(self):
        pass


def _base_state(**extra):
    state = {
        "sid": "s1", "status": "LISTENING", "vad": _Vad(), "http_session": None,
        "mac": "AA:BB", "tasks": set(), "frames": [], "silence": 0,
        "has_speech": False, "last_activity": 0.0, "version": 1,
        "tts_started": False,
    }
    state.update(extra)
    return state


@pytest.mark.asyncio
async def test_barge_flag_is_cleared_when_the_utterance_is_dropped(monkeypatch):
    """A barge utterance that dies at the cheap gates must not leave the
    stop-only flag set for the next, normal command."""
    import time

    import camera_client

    monkeypatch.setattr(m, "ESP_STOP_BARGE", True)
    monkeypatch.setattr(camera_client, "GLOBAL_TTS_UNTIL", time.time() + 10)
    state = _base_state()

    await m.process_audio_and_send([], state, _WS())

    assert "_barge_only" not in state


@pytest.mark.asyncio
async def test_stop_word_wins_over_the_speaker_lock(monkeypatch):
    """Another speaker already holds the turn lock, but «заткнись» from a
    second person must still stop the dialogue (21.12.2026: the lock ate it)."""
    stopped = []

    async def fake_gates(frames, state, decoder=None):
        return True, 0.1, 1.0, decoder or object()

    async def fake_uid(audio, sess):
        return "marina"

    async def fake_stt(audio, sess):
        return "заткнись"

    async def fake_stop(ws, state):
        stopped.append(True)
        return True

    async def no_emotion(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "_process_audio_metrics_and_gates", fake_gates)
    monkeypatch.setattr(m, "fetch_speaker_id", fake_uid)
    monkeypatch.setattr(m, "fetch_transcription", fake_stt)
    monkeypatch.setattr(m, "_esp_emergency_stop", fake_stop)
    monkeypatch.setattr(m, "_check_speaker_lock", lambda uid, sid: False)
    monkeypatch.setattr(m, "trigger_emotion", no_emotion)
    monkeypatch.setattr(m, "pack_ogg", lambda frames: b"ogg")

    await m.process_audio_and_send([b"x"] * 16, _base_state(), _WS())

    assert stopped == [True]


@pytest.mark.asyncio
async def test_wake_clears_a_leftover_stop_request(monkeypatch):
    """A stop flag set after its turn's finaliser ran must not silently
    cancel the NEXT turn: a wake starts clean."""
    state = _base_state(
        status="IDLE", tts_cooldown_until=0.0, stop_requested=True,
        available_tools=[{"name": "self.screen.set_brightness"}],
    )
    ctx = m.WSContext(
        d={"type": "listen", "state": "start"}, state=state, device_ws=_WS(),
        session_id="s1", dec=None, nano_session=None, nano_listener_task=None,
    )

    await m.handle_ws_text_message(ctx)

    assert "stop_requested" not in state


@pytest.mark.asyncio
async def test_a_stopped_stream_does_not_leave_the_echo_guard_armed(monkeypatch):
    """The guard is sized for the whole sentence before streaming; when the
    user stops it, the unplayed remainder must not keep other rooms deaf."""
    import time

    import camera_client

    monkeypatch.setattr(
        m, "decode_mp3_to_pcm", lambda data, rate: b"\x00\x00" * (rate * 10)
    )

    class _Enc:
        def __init__(self, *args):
            pass

        def encode(self, chunk, n):
            return chunk[:11]

    monkeypatch.setattr(m.opuslib, "Encoder", _Enc)
    monkeypatch.setattr(camera_client, "GLOBAL_TTS_UNTIL", 0.0)
    state = {"tts_started": True, "stop_requested": True}

    ok = await m.stream_tts_pcm(b"\x00", _WS(), "s1", state, send_stop=False)

    assert ok is True
    assert camera_client.GLOBAL_TTS_UNTIL - time.time() < 2, (
        "echo guard stayed armed for the unplayed remainder"
    )


@pytest.mark.asyncio
async def test_a_sip_call_is_announced_in_every_live_room(monkeypatch):
    """The doorbell must reach the satellites, not the quiet-hours guard:
    a call is not a proactive chat message."""
    spoken = []
    standby = []

    async def fake_tts(text, ws, sid, state):
        spoken.append((sid, text))

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    monkeypatch.setattr(m, "active_sessions", {"s1": _WS(), "s2": _WS()})
    monkeypatch.setattr(
        m, "session_states", {"s1": {"sid": "s1", "tasks": set()},
                              "s2": {"sid": "s2", "tasks": set()}})

    await m.announce_sip_call("entrance1")

    await asyncio.sleep(0)
    assert sorted(sid for sid, _ in spoken) == ["s1", "s2"]
    assert all("entrance1" in text for _, text in spoken)


@pytest.mark.asyncio
async def test_a_sip_call_also_shows_the_room_frame(monkeypatch):
    """The doorbell shows who is there: the announcement goes with the live
    go2rtc frame of the calling room on the newest satellite."""
    shown = []

    async def fake_tts(text, ws, sid, state):
        return None

    async def fake_frame(room):
        return b"JPEG"

    async def fake_preview(ws, state, item):
        shown.append((state["sid"], item.data))

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    monkeypatch.setattr(m, "fetch_room_frame", fake_frame)
    monkeypatch.setattr(m, "show_preview", fake_preview)
    monkeypatch.setattr(m, "active_sessions", {"s1": _WS(), "s2": _WS()})
    monkeypatch.setattr(
        m, "session_states", {"s1": {"sid": "s1", "tasks": set()},
                              "s2": {"sid": "s2", "tasks": set()}})

    await m.announce_sip_call("entrance1")
    await asyncio.sleep(0)

    assert shown and shown[0][0] == "s2"
    import base64
    assert base64.b64decode(shown[0][1]) == b"JPEG"


def test_room_frame_url_uses_the_configured_go2rtc(monkeypatch):
    monkeypatch.setenv("GO2RTC_HOST", "10.0.0.5")
    monkeypatch.setenv("GO2RTC_PORT", "1984")
    assert m.room_frame_url("kitchen") == (
        "http://10.0.0.5:1984/api/frame.jpeg?src=kitchen")


@pytest.mark.asyncio
async def test_a_sip_call_sends_the_frame_to_telegram(monkeypatch):
    """Whoever is not near a satellite still sees the visitor: the same
    go2rtc frame goes to the allowed Telegram chats."""
    photos = []

    class Api:
        async def send_photo(self, chat_id, photo, caption="", reply_to=None):
            photos.append((chat_id, photo, caption))

    class Bot:
        api = Api()

    async def fake_tts(text, ws, sid, state):
        return None

    async def fake_frame(room):
        return b"JPEG"

    async def fake_preview(ws, state, item):
        return None

    monkeypatch.setattr(m, "generate_and_stream_tts", fake_tts)
    monkeypatch.setattr(m, "fetch_room_frame", fake_frame)
    monkeypatch.setattr(m, "show_preview", fake_preview)
    monkeypatch.setattr(m, "_telegram_bot", Bot())
    monkeypatch.setattr(m, "TELEGRAM_ALLOWED_CHAT_IDS", {"111", "222"})
    monkeypatch.setattr(m, "active_sessions", {"s1": _WS()})
    monkeypatch.setattr(m, "session_states", {"s1": {"sid": "s1", "tasks": set()}})

    await m.announce_sip_call("entrance1")
    await asyncio.sleep(0)

    assert sorted(c for c, _, _ in photos) == ["111", "222"]
    assert all(p == b"JPEG" and "entrance1" in cap for _, p, cap in photos)
