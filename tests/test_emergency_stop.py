"""Emergency stop word «заткнись» (13.12.2026).

One word, no synonyms: a bare «заткнись» in any room cancels the current
dialogue on ALL cameras and answers with the offended confirmation
«Поняла. Умолкаю.» from exactly one room. The accidental-wake cascade this
exists to kill: a stray «компьютер» in conversation opens a window, the next
speech becomes a "command", and follow-up windows keep the room answering
itself for minutes.
"""
import asyncio
import re
import time
from collections import deque

import numpy as np
import pytest

import camera_client
from camera_client import (
    STOP_WORD,
    CameraConfig,
    CameraSession,
    _STOP_CONFIRM_PHRASE,
    _STOP_CONFIRM_PHRASE_DOBBI,
)
from vosk_wake import WAKE_TOKENS


def _session(name="test_stream"):
    return CameraSession(
        CameraConfig(stream_name=name, go2rtc_host="127.0.0.1", go2rtc_port=1984)
    )


async def _flush(n=12):
    for _ in range(n):
        await asyncio.sleep(0)


def _silence_tts(s, spoken):
    """Replace the network TTS + speaker POST with recorders. The real
    `_tts_fetch`/`_speak_pcm` are the slow/external level; everything the
    stop logic itself does stays real."""

    async def fake_fetch(text, *a, **kw):
        spoken.append(("fetch", str(text)))
        return b"\x00\x10" * 4800

    async def fake_speak(pcm, reply="", wait=None, **kw):
        spoken.append(("speak", reply))
        return False

    s._tts_fetch = fake_fetch
    s._speak_pcm = fake_speak
    return spoken


def _no_dispatch(s, dispatched):
    async def fake_call(txt, uid="camera"):
        dispatched.append(txt)

    s._call_nanobot = fake_call
    s._cancel_wake_greeting = lambda: None
    return dispatched


class _FakeMatcher:
    """Stand-in for VoskWakeMatcher with scripted fire behaviour and a loud
    peak window, so the energy gate sees a shouted word, not silence."""

    def __init__(self, fires=False):
        self.active = True
        self._fires = fires
        self.fed = []
        self.reset_calls = 0
        self.begin_calls = 0
        self._peak_win = deque([30000] * 12, maxlen=50)
        self.last_from_final = False
        self.last_partial = ""
        self.last_kind = "computer"
        self.near_misses = 0
        self.last_near_miss = ""
        self.triggers = 0
        self.decodes = 0

    def feed(self, pcm, relax=False):
        self.fed.append(pcm)
        return self._fires

    def begin(self):
        self.begin_calls += 1
        self.active = True

    def reset(self):
        self.reset_calls += 1

    def wake_evidence_peak(self):
        return 30000

    def wake_evidence_loud(self, bar):
        return 12


# --- transcript trigger ----------------------------------------------------


@pytest.mark.asyncio
async def test_a_bare_zatknis_in_a_wake_window_stops_without_dispatch():
    """The break this catches: «заткнись» reaching the LLM as a command — the
    room would answer its own stop word and keep the dialogue open."""
    s = _session()
    s._wake_detected = True
    s._followup_only = False
    dispatched = _no_dispatch(s, [])
    spoken = _silence_tts(s, [])

    await s._handle_wake_or_command("заткнись", "camera")

    assert dispatched == []
    assert s._wake_detected is False, "the wake window must close on the stop word"
    await _flush()
    assert spoken == [
        ("fetch", "Поняла. Умолкаю."),
        ("speak", "Поняла. Умолкаю."),
    ], spoken


@pytest.mark.asyncio
async def test_kompyuter_zatknis_stops_too():
    s = _session()
    s._wake_detected = True
    s._followup_only = False
    dispatched = _no_dispatch(s, [])
    _silence_tts(s, [])

    await s._handle_wake_or_command("Компьютер, заткнись!", "camera")

    assert dispatched == []
    assert s._wake_detected is False


@pytest.mark.asyncio
async def test_zatknis_in_a_followup_window_wins_over_the_peak_gate():
    """A quiet «заткнись» from across the room is below `_FOLLOWUP_MIN_PEAK`;
    the peak gate alone would drop it silently (window closed, no word).
    The stop word must be recognised BEFORE that gate, which the spoken
    confirmation distinguishes from the plain peer-ignore path."""
    s = _session()
    s._wake_detected = True
    s._followup_only = True
    s._followup_is_question = False
    s._followup_chain = 0
    s._last_utt_peak = 100
    dispatched = _no_dispatch(s, [])
    spoken = _silence_tts(s, [])

    await s._handle_wake_or_command("заткнись", "camera")

    assert dispatched == []
    assert s._wake_detected is False
    await _flush()
    assert ("speak", "Поняла. Умолкаю.") in spoken, spoken


@pytest.mark.asyncio
async def test_molchi_and_hvatit_are_not_stop_words():
    """One emergency word, no synonyms: «молчи»/«хватит» stay ordinary
    commands and must still reach the backend."""
    for text in ("молчи", "хватит"):
        s = _session()
        s._wake_detected = True
        s._followup_only = False
        dispatched = _no_dispatch(s, [])
        spoken = _silence_tts(s, [])

        await s._handle_wake_or_command(text, "camera")

        assert dispatched == [text], (text, dispatched)
        await _flush()
        assert spoken == [], (text, spoken)


@pytest.mark.asyncio
async def test_stop_confirm_disabled_still_stops_silently():
    s = _session()
    s._stop_confirm = False
    s._wake_detected = True
    s._followup_only = False
    dispatched = _no_dispatch(s, [])
    spoken = _silence_tts(s, [])

    await s._handle_wake_or_command("заткнись", "camera")

    assert dispatched == []
    assert s._wake_detected is False
    await _flush()
    assert spoken == [], spoken


# --- global: all cameras ----------------------------------------------------


@pytest.mark.asyncio
async def test_zatknis_stops_dialogue_on_all_cameras():
    """The break this catches: stopping only the room that heard the word
    while another room keeps talking nonsense. Confirmation comes from
    exactly one room — a chorus of «Поняла» from every camera is not it."""
    origin = _session("origin_room")
    other = _session("other_room")
    origin._wake_detected = True
    origin._followup_only = False
    other._wake_detected = True
    other._followup_only = False
    player = asyncio.create_task(asyncio.sleep(60))
    utt = asyncio.create_task(asyncio.sleep(60))
    other._player_task = player
    other._utt_task = utt
    _no_dispatch(origin, [])
    origin_spoken = _silence_tts(origin, [])
    other_spoken = _silence_tts(other, [])
    try:
        await origin._handle_wake_or_command("заткнись", "camera")
        await _flush()

        assert origin._wake_detected is False
        assert other._wake_detected is False, "the other room kept its window open"
        assert player.done() and player.cancelled(), "the other room's player kept running"
        assert utt.done() and utt.cancelled(), "the other room's turn kept running"
        assert origin_spoken == [
            ("fetch", "Поняла. Умолкаю."),
            ("speak", "Поняла. Умолкаю."),
        ], origin_spoken
        assert other_spoken == [], other_spoken
    finally:
        for t in (player, utt):
            if not t.done():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)


# --- matcher trigger ---------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_matcher_cancels_a_turn_that_is_thinking():
    """While the LLM thinks there is no transcript path: the utterance is
    dropped by `_process_utterance`'s `_processing_utterance` guard. The
    always-listening stop matcher is the only thing that can cancel the
    turn, and it must cancel the in-flight tasks, not just close a window."""
    s = _session()
    s._wake_detected = True
    s._vosk_wake = _FakeMatcher(fires=False)
    s._stop_wake = _FakeMatcher(fires=True)
    s._wake_audio = lambda chunk: chunk
    player = asyncio.create_task(asyncio.sleep(60))
    utt = asyncio.create_task(asyncio.sleep(60))
    s._player_task = player
    s._utt_task = utt
    spoken = _silence_tts(s, [])
    chunk = b"\x10\x27" * 2560
    s16 = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
    try:
        consumed = await s._vosk_wake_step(chunk, s16, time.time())
        await _flush()

        assert consumed is True
        assert player.done() and player.cancelled()
        assert utt.done() and utt.cancelled()
        assert ("speak", "Поняла. Умолкаю.") in spoken, spoken
    finally:
        for t in (player, utt):
            if not t.done():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_matcher_in_idle_is_a_silent_noop():
    """«Заткнись» said to a person in an idle room opens nothing and says
    nothing — otherwise the camera would hold a sulky monologue at the TV."""
    s = _session()
    s._wake_detected = False
    s._vosk_wake = _FakeMatcher(fires=False)
    s._stop_wake = _FakeMatcher(fires=True)
    s._wake_audio = lambda chunk: chunk
    spoken = _silence_tts(s, [])
    chunk = b"\x10\x27" * 2560
    s16 = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)

    await s._vosk_wake_step(chunk, s16, time.time())
    await _flush()

    assert s._wake_detected is False
    assert spoken == [], spoken


# --- barge-in while TTS plays -----------------------------------------------


@pytest.mark.asyncio
async def test_barge_feed_is_off_unless_enabled():
    """Default: while TTS sounds, the mic stays muted and the stop matcher
    is NOT fed (the mic-mute regression `test_the_mic_is_muted...` pins).
    The barge feed is opt-in per room until the offline spike passes."""
    s = _session()
    s._speaking_until = time.time() + 60
    s._stop_barge = False
    fake = _FakeMatcher(fires=True)
    s._stop_wake = fake
    s._resample_generic = lambda pcm, rate: pcm
    s._is_echo = lambda pcm: False

    await s._feed_audio(b"\x10\x27" * 2560, 16000)

    assert fake.fed == []


@pytest.mark.asyncio
async def test_barge_feed_stops_the_dialogue_while_tts_plays(caplog):
    """The log must say `via barge`: «via matcher» while TTS sounds can
    only mean the word was caught in a gap, and a live barge test would
    otherwise be indistinguishable from the between-sentences path."""
    import logging

    s = _session()
    s._speaking_until = time.time() + 60
    s._stop_barge = True
    s._wake_detected = True
    s._stop_wake = _FakeMatcher(fires=True)
    s._resample_generic = lambda pcm, rate: pcm
    # Even when the chunk correlates with our own TTS: a shout over the
    # speaker is a mixture that contains the echo, and dropping it before
    # the matcher (the old barge wiring) eats exactly the word that matters.
    s._is_echo = lambda pcm: True
    spoken = _silence_tts(s, [])

    with caplog.at_level(logging.INFO, logger="camera"):
        await s._feed_audio(b"\x10\x27" * 2560, 16000)
        await _flush()

    assert s._stop_wake.fed, "the muted chunk never reached the stop matcher"
    assert s._wake_detected is False
    assert ("speak", "Поняла. Умолкаю.") in spoken, spoken
    assert any(
        "EMERGENCY STOP via barge" in r.message for r in caplog.records
    ), [r.message for r in caplog.records]


@pytest.mark.asyncio
async def test_cooldown_does_not_block_a_new_active_dialogue():
    """Review finding (13.12.2026): the 3 s cooldown used to return before
    `had` was even computed, so a dialogue started *after* a global stop
    could not be stopped again inside the cooldown window. The cooldown
    must only suppress stops that have nothing to cancel."""
    s = _session()
    s._wake_detected = True
    s._followup_only = False
    _no_dispatch(s, [])
    _silence_tts(s, [])
    first = asyncio.create_task(asyncio.sleep(60))
    s._player_task = first
    try:
        await s._handle_wake_or_command("заткнись", "camera")
        await _flush()
        assert first.done() and first.cancelled()

        # A new dialogue inside the cooldown window (started <3 s later).
        s._wake_detected = True
        second = asyncio.create_task(asyncio.sleep(60))
        s._player_task = second
        await s._handle_wake_or_command("заткнись", "camera")
        await _flush()
        assert second.done() and second.cancelled(), (
            "cooldown swallowed a stop with a live dialogue behind it"
        )
        assert s._wake_detected is False
    finally:
        for t in (first, second):
            if not t.done():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)


@pytest.mark.asyncio
async def test_confirmation_falls_back_when_origin_confirm_disabled():
    """Review finding: confirmer was fixed to the origin room; with its
    confirmation disabled (`CAMERA_STOP_CONFIRM=false`) no room spoke at
    all, even though another room's dialogue had just been cancelled."""
    origin = _session("origin_room")
    origin._stop_confirm = False
    origin._wake_detected = True
    origin._followup_only = False
    other = _session("other_room_fb")
    other._wake_detected = True
    _no_dispatch(origin, [])
    _no_dispatch(other, [])
    origin_spoken = _silence_tts(origin, [])
    other_spoken = _silence_tts(other, [])

    await origin._handle_wake_or_command("заткнись", "camera")
    await _flush()

    assert origin_spoken == [], origin_spoken
    assert other_spoken == [
        ("fetch", "Поняла. Умолкаю."),
        ("speak", "Поняла. Умолкаю."),
    ], other_spoken


@pytest.mark.asyncio
async def test_player_stops_at_generation_bump_without_opening_followup():
    """The player-side fence: a stop that lands mid-turn (generation bump,
    player task not yet cancelled) must stop the next sentence AND must
    not open a follow-up window on its way out."""
    s = _session()
    s._wake_detected = True
    spoken = []
    first_started = asyncio.Event()
    release = asyncio.Event()

    async def fake_speak(pcm, reply="", wait=None, **kw):
        spoken.append(reply)
        if len(spoken) == 1:
            first_started.set()
            await release.wait()
        return True  # a question sentence: would open a window unguarded

    async def fake_fetch(text, *a, **kw):
        return b"\x00\x10" * 4800

    s._speak_pcm = fake_speak
    s._tts_fetch = fake_fetch
    q: asyncio.Queue = asyncio.Queue()
    player = asyncio.create_task(s._nanobot_player_task(q))
    await q.put("Первый вопрос?")
    await asyncio.wait_for(first_started.wait(), 5)
    s._stop_gen = int(getattr(s, "_stop_gen", 0) or 0) + 1
    release.set()
    await q.put("Второй вопрос?")
    await q.put(None)
    await asyncio.wait_for(player, 10)

    assert spoken == ["Первый вопрос?"], spoken
    assert s._followup_open is False
    assert s._wake_detected is False


# --- stop matcher segment hygiene -------------------------------------------


@pytest.mark.asyncio
async def test_stop_matcher_resets_at_turn_and_playback_boundaries():
    """Live finding (14.12.2026, 01:07 MSK): in prod the stop matcher lost
    the race to the Whisper transcript even on a clean follow-up shout,
    while offline replay of the clean decoder dump decodes «заткнись»
    fine. The difference is segment pollution: during playback the barge
    path feeds loud TTS into the same recogniser, and nothing ever resets
    it except the 30 s rollover. Boundaries: turn end (`_back_to_wake`),
    clip start (`_arm_tts_inflight`) and clip end (`_close_tts_inflight`)
    must each start a fresh segment."""
    s = _session()
    fake = _FakeMatcher(fires=False)
    s._stop_wake = fake

    s._back_to_wake()
    await _flush()
    assert fake.reset_calls >= 1 and fake.begin_calls >= 1, (
        "turn end did not reset the stop matcher"
    )

    n = fake.reset_calls
    s._arm_tts_inflight(time.time(), 1.0)
    await _flush()
    assert fake.reset_calls > n, "clip start did not reset the stop matcher"

    n = fake.reset_calls
    s._close_tts_inflight(1.0)
    await _flush()
    assert fake.reset_calls > n, "clip end did not reset the stop matcher"


@pytest.mark.asyncio
async def test_stop_matcher_fire_logs_its_hypothesis(caplog):
    """The stop matcher's hypothesis was invisible in prod logs (no diag,
    no fire line with text) — the 01:07 MSK miss could not be diagnosed
    from logs alone. A fired matcher must log what it heard."""
    import logging

    s = _session()
    s._wake_detected = True
    fake = _FakeMatcher(fires=True)
    fake.last_partial = "да заткнись"
    s._stop_wake = fake
    _silence_tts(s, [])

    with caplog.at_level(logging.INFO, logger="camera"):
        assert await s._feed_stop_matcher(b"\x10\x27" * 2560) is True
        await _flush()

    assert any(
        "stop matcher" in r.message and "да заткнись" in r.message
        for r in caplog.records
    ), [r.message for r in caplog.records]


@pytest.mark.asyncio
async def test_stop_feed_is_skipped_under_vad_backlog_wake_still_fed():
    """14.12.2026: host saturation (loadavg 21) stalled every VAD consumer
    at once; the bounded queue shed oldest chunks and the holes ate wake
    words whole — kitchen decodes its shouts fine offline, never in prod.
    Under backlog the wake matcher keeps its full-rate feed and the stop
    matcher (auxiliary) skips chunks instead of competing for the same
    consumer budget."""
    s = _session()
    s._vosk_wake = _FakeMatcher(fires=False)
    s._stop_wake = _FakeMatcher(fires=True)
    s._wake_audio = lambda chunk: chunk
    q: asyncio.Queue = asyncio.Queue(maxsize=256)
    for _ in range(20):
        q.put_nowait(b"\x00" * 2560)
    s._vad_queue = q
    chunk = b"\x10\x27" * 2560
    s16 = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)

    await s._vosk_wake_step(chunk, s16, time.time())

    assert s._vosk_wake.fed, "wake matcher must keep its feed under backlog"
    assert s._stop_wake.fed == [], "stop matcher fed despite the backlog"


@pytest.mark.asyncio
async def test_stop_feed_skipped_when_no_dialogue_anywhere():
    """CPU (14.12.2026): two Vosk feeds per chunk per room cost ~39% of a
    core each across the house. When NO room has an active dialogue there
    is nothing for a stop to cancel — the stop matcher is not fed at all
    (wake feed untouched). The moment any room is in dialogue, every room
    feeds again: a shout in an idle room must still stop a talking one."""
    import camera_client as cc

    cc._ALL_CAMERA_SESSIONS.clear()
    s = _session()
    cc._ALL_CAMERA_SESSIONS.add(s)
    s._wake_detected = False
    fake = _FakeMatcher(fires=True)
    s._stop_wake = fake

    assert await s._feed_stop_matcher(b"\x10\x27" * 2560) is False
    assert fake.fed == [], "stop matcher fed with no dialogue anywhere"

    other = _session("other_room_idle_skip")
    cc._ALL_CAMERA_SESSIONS.add(other)
    other._wake_detected = True
    _silence_tts(s, [])
    assert await s._feed_stop_matcher(b"\x10\x27" * 2560) is True
    assert fake.fed, "stop matcher not fed while another room is in dialogue"


# --- confirmation ------------------------------------------------------------


@pytest.mark.asyncio
async def test_confirmation_is_skipped_when_a_new_dialogue_started():
    """The offended line must never talk over a fresh wake: the generation
    is bumped by a new stop, and an open wake window means the user is
    already asking the next thing."""
    s = _session()
    spoken = _silence_tts(s, [])
    s._wake_detected = True

    await s._speak_stop_confirmation(gen=999, kind="computer")
    assert spoken == [], spoken

    s._stop_gen = 999
    await s._speak_stop_confirmation(gen=999, kind="computer")
    assert spoken == [], "spoke over an open wake window"

    s._wake_detected = False
    await s._speak_stop_confirmation(gen=999, kind="computer")
    assert spoken == [
        ("fetch", "Поняла. Умолкаю."),
        ("speak", "Поняла. Умолкаю."),
    ], spoken


@pytest.mark.asyncio
async def test_dobbi_confirmation_is_the_masculine_pair():
    s = _session()
    spoken = _silence_tts(s, [])
    s._stop_gen = 7

    await s._speak_stop_confirmation(gen=7, kind="dobbi")

    assert spoken == [
        ("fetch", "Понял. Умолкаю."),
        ("speak", "Понял. Умолкаю."),
    ], spoken


def test_confirmation_phrases_carry_no_trigger_words():
    """The break this catches: the confirmation's own echo re-opening a
    wake window or re-firing the stop — the room saying «Поняла» must not
    be heard as an address word or as the stop word itself."""
    for phrase in (_STOP_CONFIRM_PHRASE, _STOP_CONFIRM_PHRASE_DOBBI):
        words = set(re.findall(r"[а-яёa-z]+", phrase.lower()))
        assert STOP_WORD not in words, phrase
        assert not (words & WAKE_TOKENS), phrase
        assert "?" not in phrase, phrase


def test_stop_word_is_exactly_zatknis():
    """Change-detector by design: the emergency word is one literal. If
    someone adds synonyms here, that is a product decision, not a refactor,
    and this test is where it has to argue for itself."""
    assert STOP_WORD == "заткнись"
    assert camera_client._STOP_TOKENS == frozenset({"заткнись"})
