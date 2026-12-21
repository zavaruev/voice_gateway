"""The «заткнись» stop word on ESP satellites (21.12.2026).

The camera path had the emergency stop since 13.12; the ESP path had none, so
«заткнись» went to the LLM as an ordinary command. One word, no synonyms (the
camera rule), optional wake prefix; it cancels the current turn instead of
opening a follow-up window.
"""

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
    was dropped before STT (21.12). With barge on the utterance is
    transcribed, but marked stop-only."""
    import time

    import camera_client

    monkeypatch.setattr(m, "ESP_STOP_BARGE", True)
    monkeypatch.setattr(camera_client, "GLOBAL_TTS_UNTIL", time.time() + 10)
    state = {"status": "LISTENING", "sid": "s1"}

    await m.process_audio_and_send([], state, _WS())

    assert state.get("_barge_only") is True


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
