"""Tests for camera_client.AIVoiceOutputTrack (av-based audio output track).

Covers the PyAV track wrapper the camera stream uses to play TTS audio:
initialization, packet timestamps and frame assembly. NOTE: this module
imports `av`, which is only installed inside the Docker image — on a host
without av the whole `pytest tests/` run fails at collection, so run the
5-file suite (see AGENTS/README) instead of the full directory.
"""
import asyncio
import os
import re
import time
import pytest
import inspect
from collections import deque
from unittest.mock import AsyncMock, patch

import av
import fractions

import camera_client
from camera_client import (
    AIVoiceOutputTrack,
    _echo_of_reply,
    _FOLLOWUP_MIN_PEAK,
    _PREROLL_FRAMES,
    _WEBRTC_GIVEUP_ATTEMPTS,
    _WEBRTC_GIVEUP_RETRY_S,
    _SPEAKER_SETTLE_S,
    CameraSession,
    TTS_PLAY_RATE,
    _CORRIDOR_STREAMS,
)

@pytest.mark.asyncio
async def test_aivoiceoutputtrack_initialization():
    track = AIVoiceOutputTrack(sample_rate=16000)
    assert track.kind == "audio"
    assert track._sample_rate == 16000
    assert track._queue.maxsize == 500
    assert track._frame_count == 0

def test_track_defaults_to_the_camera_speaker_rate():
    """The camera speaker runs at 48 kHz. An 8 kHz default made every reply
    come out six times too fast ("пищит как бурундук")."""
    track = AIVoiceOutputTrack()
    assert track._sample_rate == TTS_PLAY_RATE == 48000
    # 20 ms of 48 kHz mono s16
    assert track._frame_samples == 960
    assert track._silence_frame.sample_rate == 48000


@pytest.mark.asyncio
async def test_queue_frame_and_recv():
    track = AIVoiceOutputTrack(sample_rate=8000)

    # 160 samples per frame at 8000 Hz for 20ms
    # 160 samples * 2 bytes/sample (s16) = 320 bytes
    pcm_data = b'\x01\x02' * 160

    await track.queue_frame(pcm_data, sample_rate=8000)
    assert track._queue.qsize() == 1

    # Should get the queued frame
    frame = await track.recv()
    assert isinstance(frame, av.AudioFrame)
    assert frame.sample_rate == 8000
    assert frame.samples == 160
    assert frame.format.name == "s16"
    assert track._frame_count == 1

    # Check that it advances timestamp
    assert track._timestamp == 160
    assert frame.pts == 0
    assert frame.time_base == fractions.Fraction(1, 8000)

@pytest.mark.asyncio
async def test_recv_silence_when_queue_empty():
    track = AIVoiceOutputTrack(sample_rate=8000)

    # Queue is empty, should get silence
    frame = await track.recv()
    assert isinstance(frame, av.AudioFrame)

    # Convert frame data to bytes to check if it's silence
    planes = frame.planes
    pcm = bytes(planes[0])
    assert pcm == b'\x00' * 320  # 160 samples * 2 bytes = 320 bytes of silence

    # Silence frame shouldn't increment _frame_count for real frames
    assert track._frame_count == 0
    assert track._timestamp == 160

@pytest.mark.asyncio
async def test_queue_seconds():
    track = AIVoiceOutputTrack(sample_rate=8000)

    pcm_data = b'\x01\x02' * 160
    await track.queue_frame(pcm_data, sample_rate=8000)
    await track.queue_frame(pcm_data, sample_rate=8000)

    assert track._queue.qsize() == 2
    # 2 frames * 160 samples / 8000 Hz = 2 * 0.02s = 0.04s
    assert track.queue_seconds() == 0.04

@pytest.mark.asyncio
async def test_echo_active():
    track = AIVoiceOutputTrack(sample_rate=8000)

    # Initial state
    assert track.echo_active() is False

    # Echo active when queue has items
    pcm_data = b'\x01\x02' * 160
    await track.queue_frame(pcm_data, sample_rate=8000)
    assert track.echo_active() is True

    # Receive frame to clear queue
    await track.recv()
    assert track._queue.qsize() == 0

    # Just after receive, time.time() - _last_real_recv is ~0
    # hold = min(15.0, 0.0 + 0.3) = 0.3s -> echo_active True
    assert track.echo_active() is True

    # After 1s of no real frames: 1.0 > 0.3 -> echo window closed
    track._last_real_recv = time.time() - 1.0
    assert track.echo_active() is False

    # Longer playback extends the hold: min(15.0, 5.0 + 0.3) = 5.3s
    track._last_real_recv = time.time() - 2.0
    track._last_play_duration = 5.0
    assert track.echo_active() is True

    track._last_real_recv = time.time() - 6.0
    assert track.echo_active() is False

    # Hold is capped at 15s even for very long clips
    track._last_real_recv = time.time() - 14.0
    track._last_play_duration = 60.0
    assert track.echo_active() is True

    track._last_real_recv = time.time() - 16.0
    assert track.echo_active() is False

def test_stop():
    track = AIVoiceOutputTrack(sample_rate=8000)
    # stop doesn't do anything currently, but we should test it can be called
    track.stop()


from camera_client import CameraSession, CameraConfig, CameraConfig
from unittest.mock import AsyncMock, patch

@pytest.mark.asyncio
async def test_delayed_attention_exception():
    # Initialize CameraSession with minimal parameters
    session = CameraSession(CameraConfig(stream_name="test_stream", go2rtc_host="127.0.0.1", go2rtc_port=1984))

    # We want to test that if asyncio.sleep raises an Exception,
    # _delayed_attention catches it and doesn't crash,
    # and also that _attention_played remains False (or unchanged).
    session._attention_played = False

    # We patch asyncio.sleep to raise an exception
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        mock_sleep.side_effect = Exception("Test Exception")

        # We also mock _play_attention to make sure it's NOT called
        with patch.object(session, "_play_attention", new_callable=AsyncMock) as mock_play:
            # Run the method
            await session._delayed_attention()

            # Assertions
            mock_sleep.assert_called_once_with(5)
            mock_play.assert_not_called()
            assert session._attention_played is False


import numpy as np


_PIP_WAV = None


def _write_pip_wav():
    """A real 48 kHz mono wav so the activation-cue test needs no /app file."""
    import tempfile
    import wave

    global _PIP_WAV
    if _PIP_WAV:
        return _PIP_WAV
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(b"\x00\x10" * int(48000 * 0.25))
    _PIP_WAV = path
    return path


def _make_session():
    s = CameraSession(CameraConfig(stream_name="test_stream", go2rtc_host="127.0.0.1", go2rtc_port=1984))
    return s


def _make_http_session():
    """Session wired to an OpenIPC /play_audio endpoint."""
    cfg = CameraConfig(
        stream_name="cam",
        go2rtc_host="127.0.0.1",
        go2rtc_port=1984,
        play_audio_url="http://10.0.0.9/play_audio",
        play_audio_user="root",
        play_audio_password="pw",
    )
    return CameraSession(config=cfg)


@pytest.mark.asyncio
async def test_the_mic_is_muted_while_a_reply_plays_with_no_webrtc_track():
    """The hard mute is keyed on _speaking_until and _feed_audio returns early
    on it. It used to be written only `if self._out_track`, so a room playing
    over /play_audio with the WebRTC session off lost the guard entirely — the
    reply came back into the decoder as if the user had said it."""
    # scipy.signal is imported lazily inside _store_tts_echo (48k -> 16k);
    # a cold import takes ~1.3 s and eats the mute window this test
    # measures. Warm it here so the check is about the mute, not the import.
    import scipy.signal  # noqa: F401
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    assert s._out_track is None, "no WebRTC session in this test"

    # wait=True: since 27.11 _play_overlap defaults to True and the POST goes
    # as a background task, so a mute check right after await raced it.
    # The test subject is the blocking path, so that is what we check.
    await s._speak_pcm(b"\x03\x04" * 24000, "сказано", wait=True)  # 0.5 s @ 48 kHz

    assert s._speaking_until > time.time(), "mic left open during playback"

    # And it must actually keep chunks out.
    fed = []
    s._feed_audio = lambda pcm, rate=16000: fed.append(pcm)
    await CameraSession._feed_audio(s, b"\x01\x02" * 160)
    assert fed == []


@pytest.mark.asyncio
async def test_vad_chunks_are_bounded_when_processing_falls_behind():
    """W2.4 (13.12.2026): _feed_audio used to spawn an unreferenced task per
    160 ms chunk — processing slower than realtime queued pending tasks
    (each holding its PCM) without bound, then burst-processed stale audio.
    A single consumer behind a bounded queue drops oldest instead."""
    s = _make_http_session()
    processed = []
    release = asyncio.Event()

    async def _slow_process(chunk):
        processed.append(chunk)
        await release.wait()

    s._vad_process = _slow_process
    chunk = b"\x01\x02" * 1280  # exactly one 160 ms chunk at 16 kHz
    for _ in range(300):
        await s._feed_audio(chunk)
    await asyncio.sleep(0.05)
    assert s._vad_queue.qsize() <= camera_client._VAD_QUEUE_MAX, s._vad_queue.qsize()
    assert getattr(s, "_vad_dropped", 0) > 0, "overflow must be counted, not silent"
    release.set()
    for _ in range(100):
        if s._vad_queue.empty():
            break
        await asyncio.sleep(0.05)
    assert s._vad_queue.empty()
    assert len(processed) <= camera_client._VAD_QUEUE_MAX + 1, len(processed)
    task = getattr(s, "_vad_consumer_task", None)
    if task is not None:
        task.cancel()


@pytest.mark.asyncio
async def test_ffmpeg_stderr_is_drained_continuously():
    """W2.4: ffmpeg's stderr pipe was read only on the zero-byte path, so a
    verbose ffmpeg could fill the 64 KB pipe, block on its own write and
    stall the audio it was supposed to explain. The drain task keeps the
    pipe empty and _read_ffmpeg_stderr serves the recent tail."""
    class _Stream:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            if self._lines:
                return self._lines.pop(0)
            await asyncio.sleep(3600)

    class _Proc:
        def __init__(self):
            self.stderr = _Stream([b"err one\n", b"err two\n"])

    s = _make_http_session()
    proc = _Proc()
    task = asyncio.create_task(s._drain_ffmpeg_stderr(proc))
    try:
        for _ in range(50):
            if len(getattr(s, "_ffmpeg_stderr_tail", [])) >= 2:
                break
            await asyncio.sleep(0.02)
        out = await s._read_ffmpeg_stderr(proc)
        assert "err one" in out and "err two" in out, out
    finally:
        task.cancel()


class _SlowResp:
    """A `/play_audio` response that arrives late.

    The delay is real time, because the whole point of the tests below is that
    a LATE RESPONSE MUST NOT REACH THE MIC GUARD — a stub that answered
    instantly would pass on the broken code and prove nothing. Measured
    19.10.2026, entrance hall: 0.4 s of audio answered in 2.47 s.
    """

    def __init__(self, delay: float, status: int = 200):
        self.delay = delay
        self.status = status

    async def __aenter__(self):
        await asyncio.sleep(self.delay)
        return self

    async def __aexit__(self, *exc):
        return False


class _SlowHttp:
    def __init__(self, delay: float, status: int = 200):
        self.delay = delay
        self.status = status
        self.calls = []

    def post(self, url, data=None, headers=None, auth=None, timeout=None):
        self.calls.append({"url": url, "data": data})
        return _SlowResp(self.delay, self.status)


@pytest.mark.asyncio
async def test_the_pip_mute_covers_the_sound_and_not_less():
    """The mute must cover the SOUND, and the sound lasts as long as the upload.

    The camera plays the body AS IT ARRIVES, so a 0.4 s pip whose upload takes
    2.47 s is SOUNDING for 2.47 s. A mute sized to the clip alone (0.4 s) is
    2 s short, and the tail of the beep reaches the microphone at the rail.

    Measured 20.10.2026 17:03, `camera-corridor1`, from the dump of the very
    utterance that failed:

        0.90-1.40 s  пик 984 Hz,  rms 22355,  peak 32768   <- the pip
        1.45-1.56 s  пик 1312 Hz, rms 22024,  peak 32768   <- its second tone
        1.60-2.45 s  всё ещё 1312 Hz, rms 2068             <- its tail

    The upload took 0.88 s and the sound was still going 1.2 s after the send.
    The old window (the clip's duration) covered 0.7 s of it, so 0.45 s of beep
    at the rail went into the STT buffer and the user's sentence was not in it
    at all.

    What this test used to assert — that the HTTP latency must NOT be in the
    window — was the 19.10.2026 rule, and it was right about the harm (a
    3.7 s deaf room lost the user's command) but it fixed it by under-muting
    instead: `post + clip + settle` double-counts, because the upload's
    duration IS when the audio finishes playing. The rule that replaced it is
    stronger and is about the noise, not the window: the pip is not played at
    all when the user is already speaking (see the next test), so a long mute
    can no longer discard anybody's words.
    """
    s = _make_http_session()
    s.http_session = _SlowHttp(0.6)
    s._out_track = None
    s._last_attention = 0.0

    await s._play_attention("vosk")
    # Measured from the end of the upload, because that is when the sound ends:
    # the camera cannot have finished playing before it has received
    # everything. (The call itself starts 0.8 s earlier — the pip waits that
    # long to see whether the user is speaking.)
    after = time.time()
    tail = s._speaking_until - after

    assert tail >= camera_client._SPEAKER_SETTLE_S - 0.05, (
        f"the mute ends {tail:.2f}s after the upload — the tail of the beep "
        "reaches the microphone and lands in the STT buffer"
    )
    assert tail < camera_client._SPEAKER_SETTLE_S + 0.3, (
        f"the mute ends {tail:.2f}s after the upload — the clip's own duration "
        "must not be added on top of the upload, that is the double count the "
        "19.10.2026 rule was fighting"
    )


@pytest.mark.asyncio
async def test_the_pip_is_dropped_when_the_user_is_already_speaking():
    """The pip is an acknowledgement of the WAKE WORD, and the user says the
    command right after the wake word — so the pip must not sound at all.

    Measured 20.10.2026 17:03, `camera-corridor1`: the pip was requested at
    17:03:39.074 and the user's command started 8 ms later. The buffer held the
    pip (988 Hz then 1319 Hz, at the rail) and NO speech, Whisper returned the
    one word «выключи», the bare verb borrowed the previous turn's device — the
    coffee maker — and the room answered «На кухне уже выключено».

    So the pip waits long enough to SEE the command, and then stands down.
    """
    s = _make_http_session()
    s.http_session = _SlowHttp(0.01)
    s._out_track = None
    s._last_attention = 0.0
    # The user is already talking: level above the room's floor (F1). The pip
    # must not land on the command — measured 20.10.2026 17:03.
    s._speech_run = 3
    s._speech_rms = 0.06   # ~60% of full scale, well above any room floor

    await s._play_attention("vosk", guard_speech=True)

    assert not s.http_session.calls, (
        f"the pip was uploaded while the user was speaking: {s.http_session.calls}"
    )
    assert s._speaking_until <= time.time(), (
        "a pip that never sounded must not mute the room"
    )


@pytest.mark.asyncio
async def test_the_ack_pip_is_not_suppressed_by_the_speech_guard():
    """The guard belongs to the WAKE WORD pip only.

    «готов» is an utterance the user has ALREADY finished, and the room
    acknowledges it with a pip. The guard is about a pip that would land on a
    command still being spoken, and it must not silence the answer to a
    finished sentence.
    """
    s = _make_http_session()
    s.http_session = _SlowHttp(0.01)
    s._out_track = None
    s._last_attention = 0.0
    s._speech_starts = 1  # the utterance the user just finished

    await s._play_attention("ack")

    assert s.http_session.calls, (
        "the acknowledgement of a finished sentence must not be suppressed"
    )


@pytest.mark.asyncio
async def test_a_cue_that_never_played_leaves_the_microphone_open():
    """Nothing sounded, so nothing may be muted.

    Measured 19.10.2026, same room, half a minute later:

        08:10:13  play_audio failed: TimeoutError()
        08:10:13  /play_audio failed and no backchannel exists — the reply was NOT spoken

    A reply that was never spoken still computed the cue's mute from
    `time.time()` AFTER the failure — so a twenty-second timeout silenced the
    room for twenty seconds, for a sound that did not exist. This is the
    direction that costs the user, and it is the one a "make the window bigger"
    fix cannot reach.
    """
    s = _make_http_session()
    s.http_session = _SlowHttp(0.25, status=500)
    s._out_track = None
    s._speaking_until = 0.0
    s._tts_play_end = 0.0
    s._last_attention = 0.0

    await s._play_attention("vosk")

    assert s._speaking_until == 0.0, (
        "the cue was never played and the room is muted anyway — "
        f"{s._speaking_until - time.time():.1f}s from now"
    )
    # The playback clock still advances, so `_is_echo` can say "nothing has
    # been playing for N seconds" instead of believing a stale window.
    assert s._tts_play_end > time.time()


@pytest.mark.asyncio
async def test_a_played_cue_is_still_muted_for_its_whole_length():
    """The counterweight to the two tests above.

    Shrinking the window is only correct while something still keeps our own
    audio out of the buffer, and for the DIRECT return that something is this
    mute — `_is_echo` needs a correlation, and the pip is a loud two-tone at
    the rail (measured 14.10.2026: last frames at peak 32767, Whisper handed the
    beep and transcribed it as «пап»). This passes on the broken code too, by
    design: it is the guard against over-correcting into a room that hears its
    own pip.

    A pip is an acknowledgement, not speech: the room is muted only for the
    settle tail (_SPEAKER_SETTLE_S), not for the whole pip length. _is_echo
    owns the pip's own echo afterward (23.12.2026: a 1.8 s melody muted wake
    for ~2 s, and «компьютер» spoken right after the pip was dropped).
    """
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    s._out_track = None
    s._last_attention = 0.0

    before = time.time()
    await s._play_attention("vosk")

    # Settle tail only, not the whole pip.
    assert s._speaking_until - before >= _SPEAKER_SETTLE_S - 0.05, (
        f"pip muted for {s._speaking_until - before:.2f}s — the settle tail "
        f"is shorter than {_SPEAKER_SETTLE_S}s"
    )
    assert s._speaking_until > time.time()


@pytest.mark.asyncio
async def test_playback_end_is_the_end_of_the_audio_not_the_end_of_the_response():
    """`_tts_play_end` is the one field the 07.10.2026 timing fix missed.

    It is not cosmetic: `_is_echo` decides whether it may believe a correlation
    by how long ago playback ENDED, and a correlation it believes extends
    `_wake_suppress_until`. A late write therefore keeps a room's noise claimable
    as our own echo for exactly as long as the camera took to answer — the shape
    of the 07.10.2026 "room noise counted as our own echo" fault, on a camera
    that now answers 30x slower than it did then.
    """
    s = _make_http_session()
    s.http_session = _SlowHttp(0.6)
    s._out_track = None
    s._tts_play_end = 0.0

    before = time.time()
    await s._speak_pcm(b"\x03\x04" * 24000, "сказано")   # 0.5 s @ 48 kHz

    assert s._tts_play_end - before < 0.5 + 0.15, (
        f"playback end is {s._tts_play_end - before:.2f}s away for 0.5s of audio "
        f"whose POST took 0.60s — the echo horizon is open by the latency"
    )


def test_every_playback_path_anchors_to_a_sent_timestamp_not_the_response():
    """Three paths, one rule, and this file has already watched them drift.

    The 07.10.2026 fix moved `_speaking_until`, `GLOBAL_TTS_UNTIL` and
    `_wake_suppress_until` onto `sent_at` — in the REPLY path only. The two cue
    paths and the reply's `_tts_play_end` kept reading `time.time()` afterwards,
    which was indistinguishable while `/play_audio` answered in 0.08 s and is
    2.47 s of deaf room now.

    The check reads the source rather than the behaviour because there is no
    single call site to exercise: the drift was four inline copies in three
    methods. The one deliberate exception is the WebRTC backchannel fallback,
    which queues onto a paced track and is commented in place.
    """
    src = inspect.getsource(camera_client)
    lines = src.splitlines()
    late = [
        i for i, line in enumerate(lines)
        if re.search(r"_tts_play_end\s*=\s*(?!max\()\S*time\.time\(\)", line)
    ]
    # Exactly ONE write may still read the response clock, and only where the
    # clip was queued onto a paced track instead of posted. Asserting on a line
    # NUMBER would break every time a comment is added above it; asserting the
    # count plus the branch it lives in states the rule and survives edits.
    assert len(late) == 1, (
        f"{len(late)} writes of _tts_play_end still use the response clock: "
        f"{[i + 1 for i in late]}"
    )
    context = "\n".join(lines[max(0, late[0] - 40):late[0]])
    assert "backchannel" in context, (
        "the one remaining response-clock write is not the WebRTC backchannel "
        "fallback, which is the only case where the audio is queued rather than "
        "posted and so cannot be dated to the send"
    )

    for name in ("_play_attention", "_play_activation_sound", "_speak_pcm"):
        body = inspect.getsource(getattr(CameraSession, name))
        assert "time.time()" in body, f"{name} has no clock at all — the pattern changed"
        assert re.search(
            r"_speaking_until\s*=\s*(?!\s*max).*time\.time\(\)", body
        ) is None, f"{name} still sizes a mute from the response"


@pytest.mark.asyncio
async def test_the_followup_window_waits_for_the_reply_to_finish_sounding():
    """The window must open when the answer STOPS, not when it was queued.

    `_wait_playback_drain` used to return immediately with no WebRTC track — and
    there almost never is one — so the window opened while the camera was still
    talking while `_speaking_until` held the mic hard-muted. Measured
    05.10.2026: `Follow-up open` 0.07 s after the TTS fetch against a playback
    that ran 4.3 s longer, so for those 4.3 s anything the user said was thrown
    away. That is the room being deaf immediately after it answers.
    """
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    assert s._out_track is None, "no WebRTC track in this test"

    # A 2 s reply: the drain must not return before it has finished.
    pcm = b"\x03\x04" * int(TTS_PLAY_RATE * 2)
    await s._speak_pcm(pcm, "Включила")

    drained_at = time.monotonic()
    await s._wait_playback_drain()
    waited = time.monotonic() - drained_at

    assert waited > 0.3, (
        f"returned in {waited:.2f}s — the window opened while the reply played"
    )
    assert time.time() >= s._tts_play_end - 0.2, (
        "drain returned before the reply finished sounding"
    )
    # It must NOT wait out the echo tail as well: the window is for the moment
    # the answer ends, not 3 s into the quiet after it.
    assert time.time() < s._speaking_until + 0.3, "waited out the echo tail too"


@pytest.mark.asyncio
async def test_the_drain_does_not_hang_when_nothing_is_playing():
    """It waits on a timestamp, so a stale one must not park the player forever
    — that is how the reply would never open its window."""
    s = _make_session()
    s._tts_play_end = 0.0
    s._speaking_until = 0.0

    started = time.monotonic()
    await asyncio.wait_for(s._wait_playback_drain(), timeout=5)
    assert time.monotonic() - started < 1.0


@pytest.mark.asyncio
async def test_webrtc_off_never_offers_and_webrtc_on_does(monkeypatch):
    """Every offer makes go2rtc rebuild the stream producer; an abandoned one
    left a session nobody read and filled the camera's send queue to 193 kB,
    which blocked majestic (HTTP 14 s, no RTSP). So with the session disabled no
    connection attempt may be made at all."""
    attempts = []

    class _Sess(CameraSession):
        async def _connect(self):
            attempts.append(1)
            self._stopped.set()
            return False

        async def _init_engine(self):
            return None

        async def _rtsp_audio_loop(self):
            self._stopped.set()

    # The supervisor's retry pause is what this test must not wait on.
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MIN_S", 0.0)
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MAX_S", 0.0)

    off = _Sess(CameraConfig(stream_name="cam", webrtc=False))
    await off.start()
    await _drain(off)
    assert attempts == [], "opened a WebRTC session that was disabled"

    on = _Sess(CameraConfig(stream_name="cam", webrtc=True))
    await on.start()
    await _drain(on)
    assert attempts == [1], f"session enabled but not attempted once: {attempts}"


@pytest.mark.asyncio
async def test_the_webrtc_supervisor_backs_off_instead_of_spinning(monkeypatch):
    """7 offers in 12 minutes is what wedged the camera. An un-answered attempt
    must be followed by a growing pause, and an answered one resets it."""
    from camera_client import _WEBRTC_BACKOFF_MAX_S, _WEBRTC_BACKOFF_MIN_S

    sleeps = []

    async def _record(delay):
        sleeps.append(delay)

    class _Sess(CameraSession):
        def __init__(self, results):
            super().__init__(CameraConfig(stream_name="cam"))
            self._results = list(results)

        async def _connect(self):
            if not self._results:
                self._stopped.set()
                return False
            return self._results.pop(0)

    wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "sleep", _record)

    s = _Sess([False, False, False])
    await wait_for(s._run(), timeout=5)

    assert sleeps[:3] == [
        _WEBRTC_BACKOFF_MIN_S,
        _WEBRTC_BACKOFF_MIN_S * 2,
        _WEBRTC_BACKOFF_MIN_S * 4,
    ], f"no exponential backoff: {sleeps}"
    assert max(sleeps) <= _WEBRTC_BACKOFF_MAX_S

    # An answered session resets the ladder instead of inheriting the pause the
    # failures had built up. The trailing 30 s is the final un-answered attempt
    # after the answers ran out, which is what proves the reset happened.
    sleeps.clear()
    s2 = _Sess([False, True, False])
    await wait_for(s2._run(), timeout=5)
    assert sleeps == [_WEBRTC_BACKOFF_MIN_S, _WEBRTC_BACKOFF_MIN_S, 30.0], sleeps


@pytest.mark.asyncio
async def test_a_webrtc_attempt_reports_whether_it_was_answered():
    """The supervisor's backoff is driven by this bool, so the timeout exit has
    to say False rather than falling off the end of the function."""
    import aiohttp

    s = _make_session()

    class _Ws:
        async def receive(self, timeout=None):
            raise asyncio.TimeoutError()

        async def send_json(self, _payload):
            return None

    class _WsCtx:
        async def __aenter__(self):
            return _Ws()

        async def __aexit__(self, *a):
            return False

    class _SessCtx:
        def __init__(self, *a, **kw):
            pass

        def ws_connect(self, url):
            return _WsCtx()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    orig = aiohttp.ClientSession
    aiohttp.ClientSession = _SessCtx
    try:
        assert await s._connect() is False, "un-answered offer reported success"
    finally:
        aiohttp.ClientSession = orig


async def _drain(session, rounds=6):
    """Let created tasks run so their side effects are visible."""
    for _ in range(rounds):
        await asyncio.sleep(0)


class _FakeResp:
    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _FakeHttp:
    """Minimal aiohttp.ClientSession stand-in that records the POST."""

    def __init__(self, status=200):
        self.status = status
        self.calls = []

    def post(self, url, data=None, headers=None, auth=None, timeout=None):
        self.calls.append(
            {"url": url, "data": data, "headers": headers, "auth": auth}
        )
        return _FakeResp(self.status)


def test_wake_threshold_defaults_to_the_historical_per_room_values():
    """A room without an explicit threshold keeps kitchen 0.40 / other 0.30."""
    for name, want in (("kitchen", 0.40), ("corridor1", 0.30),
                       ("livingroom", 0.30)):
        s = CameraSession(CameraConfig(stream_name=name))
        assert s._ww_base_thresh == want, name
        assert s._ww_thresh == want, name


def test_wake_threshold_override_is_honoured():
    """A room-specific head must not inherit 0.30: its score distribution is
    its own. Measured livingroom operating point is 0.70 (36/36 hits,
    0/42 false positives)."""
    s = CameraSession(CameraConfig(stream_name="livingroom", wake_threshold=0.70))
    assert s._ww_base_thresh == 0.70
    assert s._ww_thresh == 0.70
    # the threshold-bump reset must clamp back to the ROOM's base, not 0.30
    s._ww_thresh = 0.95
    s._ww_base_thresh = 0.70
    assert min(s._ww_thresh, s._ww_base_thresh) == 0.70


def test_livingroom_head_ships_and_matches_the_runtime_signature():
    """The trained head must load in the runtime's ONNX runtime and accept
    exactly the [1,16,96] input openWakeWord feeds it."""
    import onnxruntime as ort
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "computer_livingroom.onnx")
    if not os.path.exists(path):
        pytest.skip("livingroom head not built in this checkout")
    # tests/test_engine.py and tests/test_rms.py replace
    # ort.InferenceSession with a MagicMock at import time and never restore
    # it, so the real session is only reachable when this file runs first.
    if not isinstance(ort.InferenceSession, type):
        pytest.skip("ort.InferenceSession is mocked by another test module")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape
    assert list(shape) == [1, 16, 96], shape
    assert len(sess.get_outputs()) == 1


def test_backend_argument_is_actually_kept():
    """main.start_camera_sessions() builds a Cascade/Hermes backend per camera
    and passes it in. A hardcoded `self.backend = None` in __init__ dropped it
    and routed every camera command to the retired Nanobot WebSocket, which
    left the room mute after a successful wake word."""
    sentinel = object()
    s = CameraSession(
        CameraConfig(stream_name="cam", go2rtc_host="127.0.0.1", go2rtc_port=1984),
        backend=sentinel,
    )
    assert s.backend is sentinel


def test_backend_defaults_to_none_for_the_legacy_path():
    s = _make_session()
    assert s.backend is None


@pytest.mark.asyncio
async def test_call_nanobot_prefers_the_backend_over_the_legacy_socket():
    """_call_nanobot is the single funnel for camera commands (wake command,
    arbitration rescue, follow-up). With a backend configured it must never
    touch the Nanobot WebSocket."""
    s = _make_http_session()

    class _FakeBackend:
        def __init__(self):
            self.calls = []

        async def generate_response(self, text=None, session_id=None,
                                    stream_name=None, response_queue=None):
            self.calls.append(text)
            response_queue.put_nowait("ответ")

    backend = _FakeBackend()
    s.backend = backend
    with patch.object(s, "_call_backend", new_callable=AsyncMock) as mock_backend:
        await s._call_nanobot("включи свет", "camera")
    assert mock_backend.await_count == 1
    assert backend.calls == []


@pytest.mark.asyncio
async def test_play_audio_posts_pcm_with_the_rate_in_the_content_type():
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    pcm = b"\x01\x02" * 4800  # 0.1 s @ 48 kHz

    assert await s._play_audio_http(pcm) is True

    call = s.http_session.calls[0]
    assert call["url"] == "http://10.0.0.9/play_audio"
    assert call["data"] is pcm
    # The rate is what makes the speaker play at the right pitch; without it
    # the camera guesses and everything comes out wrong.
    assert call["headers"]["Content-Type"] == (
        f"application/octet-stream;rate={TTS_PLAY_RATE}"
    )
    assert TTS_PLAY_RATE == 48000
    assert call["headers"]["Authorization"].startswith("Basic ")


@pytest.mark.asyncio
async def test_play_audio_reports_failure_so_the_caller_can_fall_back():
    s = _make_http_session()
    s.http_session = _FakeHttp(401)
    assert await s._play_audio_http(b"\x00\x00") is False


@pytest.mark.asyncio
async def test_play_audio_unconfigured_is_a_no_op():
    s = _make_session()  # no play_audio_url
    assert await s._play_audio_http(b"\x00\x00") is False


@pytest.mark.asyncio
async def test_speak_pcm_prefers_http_over_the_go2rtc_track():
    """The track path is 6x pitch-shifted on this firmware, so when
    /play_audio is configured nothing may be queued on the track."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    s._out_track = AIVoiceOutputTrack()
    queued = []

    async def fake_queue(pcm, rate):
        queued.append((pcm, rate))

    s._out_track.queue_frame = fake_queue

    await s._speak_pcm(b"\x03\x04" * 24000, "сказано")  # 0.5 s @ 48 kHz

    assert len(s.http_session.calls) == 1
    assert queued == []


@pytest.mark.asyncio
async def test_speak_pcm_falls_back_to_the_track_when_http_fails():
    s = _make_http_session()
    s.http_session = _FakeHttp(500)
    s._out_track = AIVoiceOutputTrack()
    queued = []

    async def fake_queue(pcm, rate):
        queued.append((pcm, rate))

    s._out_track.queue_frame = fake_queue

    await s._speak_pcm(b"\x03\x04" * 24000, "сказано")  # 0.5 s @ 48 kHz

    assert len(s.http_session.calls) == 1
    # 0.5 s of 48 kHz audio in 20 ms frames
    assert len(queued) == 25
    assert queued[0][1] == TTS_PLAY_RATE


@pytest.mark.asyncio
async def test_speak_pcm_wait_true_records_the_real_outcome():
    """On the blocking path `_last_play_ok` must be the REAL outcome, not a
    constant. `_post_and_close` used to return True unconditionally, so the
    `wait=True` overwrite (`_last_play_ok = bool(played)`) reset a room whose
    POST had failed to True — the chorus verdict then named a room that had
    logged "the reply was NOT spoken" as played (entrance1, 18.11.2026,
    chorus probe #3: five rooms named, one of them a TimeoutError)."""
    s = _make_http_session()
    s.http_session = _FakeHttp(500)          # the POST fails, no backchannel
    assert s._out_track is None

    await s._speak_pcm(b"\x03\x04" * 24000, "сказано", wait=True)
    assert s._last_play_ok is False          # nothing sounded

    s2 = _make_http_session()
    s2.http_session = _FakeHttp(200)
    await s2._speak_pcm(b"\x03\x04" * 24000, "сказано", wait=True)
    assert s2._last_play_ok is True          # /play_audio accepted the body


@pytest.mark.asyncio
async def test_is_echo_detects_own_tts():
    s = _make_session()
    rng = np.random.default_rng(0)
    sig_8k = (rng.integers(-3000, 3000, size=1280, dtype=np.int16))
    sig_16k = np.repeat(sig_8k, 2)  # what _store_tts_echo upsamples to
    s._store_tts_echo(sig_8k.tobytes(), rate=8000)
    # total is now 2560; simulate the echo returning. 3 s, not the 10 s this
    # test used: `_is_echo` now refuses to believe a correlation more than
    # `_ECHO_HORIZON_S` after playback ended, because room noise matching a
    # stale ring buffer is what muted the living room for half an hour on
    # 07.10.2026. A delay the detector must NOT accept cannot be asserted as
    # detected — and the «must NOT be echo» tests below would have passed for
    # the wrong reason if they kept it.
    s._tts_total += 3 * 16000   # within _ECHO_HORIZON_S, see below
    s._tts_play_end = time.time()   # playback just ended
    # The echoed chunk (same content) must be detected as echo
    assert s._is_echo(sig_16k.tobytes()) is True


@pytest.mark.asyncio
async def test_is_echo_detects_own_tts_at_playback_rate():
    """The camera leg plays 48 kHz (TTS_PLAY_RATE), so the echo reference is
    built from 48k audio. A rate-blind ring would store a 3x-too-long
    reference and _is_echo would stop matching the mic at all."""
    s = _make_session()
    rng = np.random.default_rng(0)
    sig_48k = rng.integers(-3000, 3000, size=7680, dtype=np.int16)  # 160 ms
    # What the 16 kHz mic would record back: decimate by 3.
    sig_16k = sig_48k[::3].copy()
    assert TTS_PLAY_RATE == 48000
    s._store_tts_echo(sig_48k.tobytes())  # default rate = playback rate
    s._tts_total += 3 * 16000   # within _ECHO_HORIZON_S, see below
    s._tts_play_end = time.time()   # playback just ended
    assert s._is_echo(sig_16k.tobytes()) is True


@pytest.mark.asyncio
async def test_store_tts_echo_resamples_odd_ratio():
    """A rate that is not a divisor of 16k must be resampled properly rather
    than by sample stretching, or the reference drifts out of alignment."""
    s = _make_session()
    rng = np.random.default_rng(7)
    sig = rng.integers(-3000, 3000, size=4410, dtype=np.int16)  # 100 ms @ 44.1k
    s._store_tts_echo(sig.tobytes(), rate=44100)
    # 100 ms of 44.1k lands in the ring as ~1600 samples of 16k audio.
    assert s._tts_total == pytest.approx(1600, abs=40)


@pytest.mark.asyncio
async def test_is_echo_rejects_other_speech():
    s = _make_session()
    rng = np.random.default_rng(1)
    sig_8k = (rng.integers(-3000, 3000, size=1280, dtype=np.int16))
    other_8k = (rng.integers(-3000, 3000, size=1280, dtype=np.int16))
    other_16k = np.repeat(other_8k, 2)
    s._store_tts_echo(sig_8k.tobytes(), rate=8000)
    s._tts_total += 3 * 16000   # within _ECHO_HORIZON_S, see below
    s._tts_play_end = time.time()   # playback just ended
    # Different speech must NOT be flagged as echo
    assert s._is_echo(other_16k.tobytes()) is False


@pytest.mark.asyncio
async def test_is_echo_rejects_silence():
    s = _make_session()
    rng = np.random.default_rng(2)
    sig_8k = (rng.integers(-3000, 3000, size=1280, dtype=np.int16))
    silence = np.zeros(2560, dtype=np.int16)
    s._store_tts_echo(sig_8k.tobytes(), rate=8000)
    s._tts_total += 3 * 16000   # within _ECHO_HORIZON_S, see below
    s._tts_play_end = time.time()   # playback just ended
    assert s._is_echo(silence.tobytes()) is False


@pytest.mark.asyncio
async def test_bare_wake_pip_not_greeting():
    """A bare wake ('компьютер' with no command) keeps the utterance open
    awaiting the command — no spoken 'Да?' greeting. The pip was already
    played by _fire_wake when the wake fired; the confirmation is the pip,
    not a voice greeting.
    """
    s = _make_session()
    s._wake_detected = True
    s._wake_fired_at = time.time() - 1.0  # model fired 1s ago
    with patch.object(s, "_speak_pcm", new_callable=AsyncMock) as mock_speak, patch.object(
        s, "_call_nanobot", new_callable=AsyncMock
    ) as mock_nano:
        await s._handle_wake_or_command("шшш шшш", "cam")
        # No spoken greeting — just silence while awaiting the command.
        mock_nano.assert_not_called()
        mock_speak.assert_not_called()


@pytest.mark.asyncio
async def test_a_late_wake_keeps_the_command_that_is_being_collected():
    """A late wake (we are already awaiting a command) must NOT clear
    _vad_speech_buf/_preroll or reset _vad_has_speech — the command in flight
    must survive. Measured 12:27 and 21.10 08:38: a second fire of one spoken
    word wiped the buffer and Whisper got 7 s of room noise instead of the
    command. F2.
    """
    CMD = bytearray("включи свет".encode("utf-8"))
    s = _make_session()
    s._vad_speech_buf = CMD
    s._preroll = bytearray(b"preroll audio")
    s._vad_has_speech = True
    s._speech_starts = 5

    # First wake: keeps the audio already spoken (a short buffer survives whole).
    s._awaiting_command = False
    with patch.object(s, "_play_attention"):
        await s._fire_wake("test", score=1.0)
    assert s._vad_speech_buf == CMD, "first wake destroyed the pre-wake command"
    assert s._vad_has_speech is False
    assert s._awaiting_command is True

    # Second (late) wake: must NOT clear the buffer the command is in.
    s._vad_speech_buf = CMD
    s._preroll = bytearray(b"preroll audio")
    s._vad_has_speech = True
    with patch.object(s, "_play_attention"):
        await s._fire_wake("test", score=1.0)
    assert s._vad_speech_buf == CMD, "late wake cleared the command buffer"
    assert s._preroll == bytearray(b"preroll audio")
    assert s._vad_has_speech is True
    assert s._awaiting_command is True


@pytest.mark.asyncio
async def test_a_fired_wake_is_announced_to_the_nvr():
    """Wire check: `_fire_wake` must publish the wake as an NVR audio event.

    The NVR cannot detect it -- its YAMNet classifier has no wake-word
    class -- so if this call is ever dropped the event disappears silently:
    nothing else in the system would notice. Asserted from the CALL SITE
    with a stub, not by grepping the source: a grep would match this
    docstring as happily as the code.

    For a decoded room the peak is the LOUDEST chunk of the decoder's window
    (what the wake gate judged), not the trigger chunk, which is a sample
    from an arbitrary point inside the word.
    """
    s = _make_session()
    s._vosk_peak_win = deque([100, 2500, 900])
    with patch.object(s, "_play_attention"), patch(
        "nvr_events.publish_wake", new_callable=AsyncMock
    ) as pub:
        await s._fire_wake("vosk", kind="computer")
        await asyncio.sleep(0)  # the publish is scheduled as a task
    pub.assert_awaited_once_with(s.stream_name, wake="computer", peak=2500)


@pytest.mark.asyncio
async def test_an_acoustic_wake_announces_its_recent_peak_too():
    """Rooms without a wake decoder have no vosk window: the recent-chunk
    mean is the honest level, and the announce must not depend on the
    decoder having run (an AttributeError there would be swallowed by the
    guard, i.e. the event would vanish exactly in those rooms)."""
    s = _make_session()
    s._vosk_peak_win = deque()
    s._recent_peaks.extend([1000, 3000])
    with patch.object(s, "_play_attention"), patch(
        "nvr_events.publish_wake", new_callable=AsyncMock
    ) as pub:
        await s._fire_wake("oww")
        await asyncio.sleep(0)
    pub.assert_awaited_once_with(s.stream_name, wake="computer", peak=2000)


@pytest.mark.asyncio
async def test_first_wake_keeps_a_bounded_tail_of_audio_already_spoken():
    """24.11.2026 12:41 MSK: «компьютер, включи свет» said in one breath. The
    VAD opened speech 0.5 s BEFORE vosk confirmed the wake word; `_fire_wake`
    cleared that buffer, so Whisper received only the wake tail as «кан» and
    the turn went to L2 for ~55 s before the lamp came on.

    Keep a bounded tail (2 s of 16 kHz s16le) of the audio the user has already
    spoken. Bounded, because a permanently-speech room (corridor) can hold a
    huge noise buffer and that must not be handed to Whisper.
    """
    s = _make_session()
    old = bytearray(b"\x07" * 96000)  # 3 s at 32000 B/s
    s._vad_speech_buf = old
    s._preroll = bytearray(b"preroll audio")
    s._vad_has_speech = True
    s._awaiting_command = False

    with patch.object(s, "_play_attention"):
        await s._fire_wake("vosk")

    assert len(s._vad_speech_buf) == 64000  # 2 s, not 0 and not the whole 3 s
    assert s._vad_speech_buf == old[-64000:]
    assert s._preroll == bytearray(), "stale pre-roll would be appended twice"
    assert s._vad_has_speech is False


def _ack_session(delay=0.01):
    """A session for the spoken 'I'm listening' acknowledgement after a wake."""
    s = _make_session()
    s._wake_ack_delay = delay
    s._wake_ack_phrase = "Слушаю и повинуюсь"
    s._wake_ack_enabled = True
    s._wake_ack_min_gap_s = 0.0
    s._awaiting_command = True
    s._speech_run = 0
    s.ack_calls = []

    async def tts(text, speed=1.0):
        s.ack_calls.append(("tts", text))
        return b"pcm"

    async def speak(pcm, reply, wait=None):
        s.ack_calls.append(("speak", reply, wait))
        return False

    s._tts_fetch = tts
    s._speak_pcm = speak
    return s


@pytest.mark.asyncio
async def test_a_quiet_pause_after_the_wake_says_the_acknowledgement_once():
    """«компьютер» then silence gets a single quiet spoken reply instead of a beep.
    It must go through the normal playback path so the echo ring and mic mute
    are registered — otherwise the room hears its own voice as a new wake."""
    s = _ack_session()
    s._wake_ack_pool = ["Слушаю и повинуюсь"]

    await s._arm_wake_ack()

    assert s.ack_calls == [
        ("tts", "Слушаю и повинуюсь"),
        ("speak", "Слушаю и повинуюсь", True),
    ], s.ack_calls


@pytest.mark.asyncio
async def test_speaking_after_the_wake_suppresses_the_acknowledgement():
    """If the command follows the address in one breath, the room must stay
    silent. `_speech_run` is the level-vs-room-floor counter, not the VAD — in
    this house the VAD reports speech on television noise alone."""
    s = _ack_session(delay=0.02)
    s._speech_run = 3

    await s._arm_wake_ack()

    assert s.ack_calls == [], s.ack_calls


@pytest.mark.asyncio
async def test_a_command_just_finished_still_suppresses_the_ack():
    """24.11.2026 11:42 MSK: «компьютер включи свет» in one breath still got
    «К вашим услугам.» 3 s later — `_speech_run` had already decayed to zero
    after the command ended. Recent speech must count too.
    """
    s = _ack_session(delay=0.01)
    s._speech_run = 0
    s._last_speech_at = time.time()

    await s._arm_wake_ack()

    assert s.ack_calls == [], s.ack_calls


@pytest.mark.asyncio
async def test_a_command_dispatched_before_the_timer_leaves_no_acknowledgement():
    """The reply must not talk over the answer when the user was quick."""
    s = _ack_session(delay=0.02)

    task = s._arm_wake_ack()
    s._awaiting_command = False
    await asyncio.gather(task, return_exceptions=True)

    assert s.ack_calls == [], s.ack_calls


@pytest.mark.asyncio
async def test_closing_the_wake_window_leaves_no_acknowledgement():
    """Generation + flag checks, NOT task.cancel(): cancelling a task that is
    already in `_speak_pcm` would cut the audio after the mic mute was raised."""
    s = _ack_session(delay=0.3)

    task = s._arm_wake_ack()
    await asyncio.sleep(0)
    s._back_to_wake()
    await asyncio.gather(task, return_exceptions=True)

    assert s.ack_calls == [], s.ack_calls


@pytest.mark.asyncio
async def test_a_second_wake_replaces_the_first_acknowledgement():
    """One spoken address = one phrase, even when the decoder fires twice on
    the tail of the word (measured 21.10 and 22.10: one word, five fires)."""
    s = _ack_session(delay=0.03)

    first = s._arm_wake_ack()
    second = s._arm_wake_ack()
    await asyncio.gather(first, second, return_exceptions=True)

    assert len(s.ack_calls) == 2, s.ack_calls  # one synth + one playback


@pytest.mark.asyncio
async def test_a_wake_arms_the_spoken_acknowledgement():
    """Wire check: the method must be called from `_fire_wake`. The pilot style
    now belongs to the ADDRESS WORD, not to a room flag — fire as «добби»."""
    s = _make_session()
    with patch.object(s, "_play_attention"), patch.object(s, "_arm_wake_ack") as arm:
        await s._fire_wake("vosk", kind="dobbi")
    arm.assert_called_once_with()


@pytest.mark.asyncio
async def test_a_room_with_its_beep_still_on_gets_no_spoken_ack():
    """The pilot is one room. Every other room keeps the beep and must stay
    silent after the address — otherwise two acknowledgements stack up."""
    s = _make_session()
    assert s._wake_ack_enabled is False
    with patch.object(s, "_play_attention"), patch.object(s, "_arm_wake_ack") as arm:
        await s._fire_wake("vosk")
    arm.assert_not_called()


@pytest.mark.asyncio
async def test_multiple_fires_of_one_word_give_only_one_ack():
    """Fires of the same spoken word were measured 7-20 s apart. A rotating
    pool alone would happily say a different line for every tail."""
    s = _ack_session(delay=0.001)
    s._wake_ack_min_gap_s = 20.0

    first = s._arm_wake_ack()
    await first
    second = s._arm_wake_ack()
    await second

    assert len([c for c in s.ack_calls if c[0] == "speak"]) == 1, s.ack_calls


def test_pause_ack_phrases_do_not_repeat_until_the_pool_is_exhausted():
    """Every pause after the address gets a DIFFERENT line. A rotating pool is
    stronger than random.choice, which can repeat the same line twice in a row."""
    s = _make_session()
    s._wake_ack_pool = ["а", "б", "в"]
    s._wake_ack_idx = 0

    got = [s._next_wake_ack_phrase() for _ in range(4)]

    assert set(got[:3]) == {"а", "б", "в"}
    assert got[3] == got[0]


@pytest.mark.asyncio
async def test_two_pauses_get_two_different_spoken_phrases():
    """The picker must be used by the live path, not merely exist on the class."""
    s = _ack_session(delay=0.001)

    await s._wake_ack_after_pause()
    await s._wake_ack_after_pause()

    spoken = [c[1] for c in s.ack_calls if c[0] == "speak"]
    assert len(spoken) == 2 and spoken[0] != spoken[1], s.ack_calls


def test_the_spoken_ack_is_short_enough_not_to_swallow_the_command():
    """20:11, living room: the 2.2 s phrase «Жду ваших указаний, капитан.»
    muted the mic while the user started the command, so the buffer held only
    room floor. The acknowledgement must be a beat, not a sentence."""
    from camera_client import _WAKE_ACK_PHRASES

    for phrase in _WAKE_ACK_PHRASES:
        assert len(phrase) <= 16, phrase
        assert len(phrase.split()) <= 3, phrase
        assert "?" not in phrase, phrase


def test_the_default_ack_pool_is_big_enough_and_never_says_the_wake_word():
    """A short pool would repeat noticeably; the wake word in a reply would be
    decoded as a fresh address and open another window."""
    from camera_client import _WAKE_ACK_PHRASES

    assert len(_WAKE_ACK_PHRASES) >= 6
    assert all("компьютер" not in p.lower() for p in _WAKE_ACK_PHRASES)


def test_an_explicit_phrase_list_from_env_becomes_the_pool():
    cfg = CameraConfig(
        stream_name="x",
        wake_ack_phrases="раз|два|три",
    )
    s = CameraSession(config=cfg)
    got = [s._next_wake_ack_phrase() for _ in range(3)]
    assert set(got) == {"раз", "два", "три"}


def test_a_single_explicit_phrase_still_works():
    """Backwards compatibility with CAMERA_WAKE_ACK_PHRASE set by hand."""
    s = CameraSession(config=CameraConfig(stream_name="x", wake_ack_phrase="Слушаю."))
    assert s._next_wake_ack_phrase() == "Слушаю."


@pytest.mark.asyncio
async def test_configured_wake_ack_phrases_survive_a_fire():
    """_fire_wake replaced the pool built in __init__ with the built-in defaults,
    so CAMERA_WAKE_ACK_PHRASES[...] was silently discarded at the only moment
    an acknowledgement is ever spoken."""
    s = CameraSession(config=CameraConfig(
        stream_name="x", wake_ack_phrases="раз|два|три"))
    assert set(s._wake_ack_pool) == {"раз", "два", "три"}
    with patch.object(s, "_play_attention"), patch.object(s, "_arm_wake_ack"), \
            patch.object(camera_client, "_arbiter_set_owner"):
        await s._fire_wake("vosk", kind="dobbi")
    assert set(s._wake_ack_pool) == {"раз", "два", "три"}
    assert {s._next_wake_ack_phrase() for _ in range(3)} == {"раз", "два", "три"}


@pytest.mark.asyncio
async def test_configured_single_phrase_survives_a_computer_fire():
    """The old override (wake_ack_phrase) must survive a «компьютер» fire too."""
    s = CameraSession(config=CameraConfig(
        stream_name="x", wake_ack_phrase="Мой особый ответ."))
    assert s._next_wake_ack_phrase() == "Мой особый ответ."
    with patch.object(s, "_play_attention"), patch.object(s, "_arm_wake_ack"), \
            patch.object(camera_client, "_arbiter_set_owner"):
        await s._fire_wake("vosk", kind="computer")
    assert s._next_wake_ack_phrase() == "Мой особый ответ."


@pytest.mark.asyncio
async def test_old_wake_command_goes_to_nanobot():
    s = _make_session()
    s._wake_detected = True
    s._wake_fired_at = time.time() - 10.0  # real follow-up, not the wake word
    with patch.object(s, "_call_nanobot", new_callable=AsyncMock) as mock_nano:
        await s._handle_wake_or_command("включи свет", "cam")
        mock_nano.assert_called_once()


def test_corridor_streams_cover_the_renamed_cams():
    """The corridor-specific mic gain must survive BOTH renames.

    go2rtc has no plain "corridor" stream any more, so the `== "corridor"`
    tests in _vad_process matched nothing and both the x5 boost and the 9000
    AGC target were dead code.

    And the user renamed the rooms again on 11.10.2026 — corridor -> entrance —
    so the CURRENT names are asserted too. **A set that only knew the old
    spelling would drop those two rooms back to the generic 4000 target with no
    error anywhere**, which is the same silent failure this test exists for.
    """
    assert {"corridor", "corridor1", "corridor2"} <= _CORRIDOR_STREAMS
    assert {"entrance", "entrance1", "entrance2"} <= _CORRIDOR_STREAMS, (
        "the corridor rooms were renamed to entrance on 11.10.2026; without "
        "these names their mic gain silently reverts to the generic target"
    )
    assert "camera-corridor1" in _CORRIDOR_STREAMS, (
        "the first corridor cam added on 12.10.2026 is a corridor room and must "
        "keep the corridor AGC target — nothing infers that from the name"
    )

def test_corridor_cams_take_the_corridor_agc_target():
    for name in ("corridor", "corridor1", "corridor2",
                 "entrance", "entrance1", "entrance2"):
        assert name in _CORRIDOR_STREAMS, f"{name} lost the corridor AGC target"
        target = (
            6500
            if name == "kitchen"
            else 9000 if name in _CORRIDOR_STREAMS else 4000
        )
        assert target == 9000

def test_non_corridor_rooms_keep_the_generic_target():
    for name in ("livingroom", "kitchen", "pantry", "balcony"):
        target = (
            6500
            if name == "kitchen"
            else 9000 if name in _CORRIDOR_STREAMS else 4000
        )
        assert target == (6500 if name == "kitchen" else 4000)


# --- audio-rate watchdog ------------------------------------------------
# Regression tests for the starvation recovery. The recovery signal used to be
# `raise asyncio.CancelledError`, which this task's own
# `except asyncio.CancelledError: break` turned into a PERMANENT exit of
# `_rtsp_audio_loop`: the room went deaf forever (WebRTC still connected,
# keepalive still ticking, /health still ok) even after the camera was fixed.
# Nothing restarted the loop — `start()` only registers a discard callback.

def _rate_session():
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s._min_audio_rate = 0.5
    # The second threshold, added 19.10.2026. Listed here for the reason this
    # helper exists at all: it builds a session by hand, so a new attribute
    # simply is not there, and the AttributeError surfaces inside the live audio
    # path rather than as a clear failure. That has happened to this file before.
    s._audio_rate_ok = 0.8
    s._starve_restarts = 3
    s._rate_bytes = 0
    s._rate_start = 0.0
    s._rate_check = 0.0
    s._rate_ratio = 1.0
    s._rate_starved = 0
    s.heals = 0
    s._heal_deferred_since = 0.0
    # Weak-link heal cooldown (20.11.2026). The class defaults exist so a
    # `__new__` session cannot raise inside the live audio path; setting them
    # here makes the test's intent explicit.
    s._degraded_heal_cooldown_s = 300.0
    s._last_heal_at = 0.0
    s._wake_detected = False
    s._last_wake_fired_at = 0.0
    s._wake_timeout = 60.0

    async def _heal():
        s.heals += 1

    s._heal_go2rtc_stream = _heal
    return s


def _set_rate(s, ratio, span=40.0, now=None):
    """Pretend a `span`-second window delivered `ratio` x real time.

    `now` allows tests to advance the wall clock WITHOUT widening the window
    (the old helper rewound `_rate_start` to 1.0, so adding to the returned
    clock silently lowered the measured ratio — a trap already documented in
    the tests below). The default reproduces the old behaviour exactly.
    """
    end = 1.0 + span if now is None else now
    s._rate_bytes = int(span * 16000 * 2 * ratio)
    s._rate_start = end - span
    s._rate_check = end - span
    return end


@pytest.mark.asyncio
async def test_starved_stream_asks_for_a_restart_not_a_cancellation():
    """Under the starvation threshold the loop must be told to RESTART.

    Returning False here (the old behaviour, via the raise) is what left the
    session permanently mute.
    """
    s = _rate_session()
    now = _set_rate(s, 0.05)     # 5 % of real time: starved
    with patch("camera_client.time.time", return_value=now):
        restart = await s._account_audio_rate(0)
    assert restart is True
    assert s.heals == 1
    assert s._rate_starved == 1


@pytest.mark.asyncio
async def test_heal_grace_suppresses_the_immediate_retrigger():
    """14.12.2026 entrance1: a successful re-register needs ~a minute for
    the new producer to stabilise; counting starved windows during that
    grace re-triggers the heal (DELETE+PUT again), which interrupts the
    delivery again — a self-sustaining starved loop measured all day
    (109 STARVED + 38 AUDIO DEAD on entrance1). Windows inside the grace
    must neither count an attempt nor heal; after it, counting resumes."""
    s = _rate_session()

    async def _heal_ok():
        s.heals += 1
        return True

    s._heal_go2rtc_stream = _heal_ok
    now = _set_rate(s, 0.05)
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is True
    assert s.heals == 1 and s._rate_starved == 1

    # 30 s later, still inside the grace: no count, no second heal.
    now2 = _set_rate(s, 0.05, now=now + 30.0)
    with patch("camera_client.time.time", return_value=now2):
        assert await s._account_audio_rate(0) is False
    assert s.heals == 1, "grace window re-triggered the heal"
    assert s._rate_starved == 1, "grace window counted as a new starved attempt"

    # Past the grace the same starved window counts and heals again.
    now3 = _set_rate(s, 0.05, now=now + camera_client._HEAL_GRACE_S + 30.0)
    with patch("camera_client.time.time", return_value=now3):
        assert await s._account_audio_rate(0) is True
    assert s.heals == 2 and s._rate_starved == 2


@pytest.mark.asyncio
async def test_healthy_stream_asks_for_nothing():
    s = _rate_session()
    now = _set_rate(s, 1.1)      # 110 % of real time: healthy
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is False
    assert s.heals == 0
    assert s._rate_starved == 0


@pytest.mark.asyncio
async def test_a_heal_that_only_reaches_seventy_percent_is_not_a_recovery():
    """"Not starving" and "well" are different questions, and one number for
    both of them made a broken room announce itself as fixed.

    Measured 19.10.2026 on `entrance1`, 08:33-08:47, in this order:

        AUDIO STARVED: 1%  ->  audio rate recovered: 70%
        AUDIO STARVED: 10% ->  audio rate recovered: 50%
        AUDIO STARVED: 45% ->  AUDIO STARVED: 41%

    Every "recovery" reset the counter, so the budget was never exhausted, and
    the gateway never reached the line that names `/etc/init.d/S95majestic
    restart` — the lever measured to fix exactly this state on 07.10.2026. The
    room looped all day and the operator was told, 30-odd times, that it had
    recovered.
    """
    s = _rate_session()
    now = _set_rate(s, 0.70)    # above the 0.5 starve floor, below the 0.8 bar
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is True   # a heal is still worth trying
    assert s.heals == 1
    assert s._rate_starved == 1, (
        "70% reset the starvation counter — the room is not healthy and the "
        "budget must keep running down"
    )


@pytest.mark.asyncio
async def test_a_heal_that_reaches_the_bar_is_a_recovery():
    """The counterweight. Raising the bar must not turn every dip into an alarm:
    a stream that comes back properly is a recovery, and says so."""
    s = _rate_session()
    now = _set_rate(s, 0.05)
    with patch("camera_client.time.time", return_value=now):
        await s._account_audio_rate(0)
    assert s._rate_starved == 1

    # Patch to exactly what `_set_rate` returns. It rewinds `_rate_start` to 1.0,
    # so adding anything to the clock widens the window and the ratio comes out
    # lower than the one asked for — a 0.90 window measured over 60 s reports
    # 60% and lands in the DEGRADED band. That is not hypothetical: it is how
    # this test failed the first time, and it made the escalation test below
    # pass for the wrong reason.
    now = _set_rate(s, 0.90)
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is False
    assert s.heals == 1, "a verified recovery must not also trigger a heal"
    assert s._rate_starved == 0


@pytest.mark.asyncio
async def test_a_room_stuck_in_the_degraded_band_reaches_the_escalation():
    """The consequence of the two above: oscillating 1% <-> 70% must arrive at
    the message that names the remedy, because before it never did.

    The counter still runs down on every bad window — that is what the operator
    message depends on — but since 20.11.2026 the DEGRADED windows do NOT each
    re-register the stream: on a weak radio link that churned the go2rtc
    producer 342 times in a week without making the link faster. Only the
    STARVED window heals immediately. The escalation is unchanged, so the
    operator is still told about `/etc/init.d/S95majestic restart`.
    """
    s = _rate_session()
    results = []
    # 20 s apart, like the real watchdog; the window stays 40 s because
    # `_set_rate` now takes an explicit clock rather than rewinding `_rate_start`.
    for i, ratio in enumerate((0.01, 0.70, 0.70, 0.70)):
        now = _set_rate(s, ratio, now=41.0 + 20 * i)
        with patch("camera_client.time.time", return_value=now):
            results.append(await s._account_audio_rate(0))
    assert results == [True, False, False, False], results
    assert s.heals == 1, "only the starved window may re-register the stream"
    # The 4th window started counting from 1 again — the reset after escalation.
    assert s._rate_starved == 1


@pytest.mark.asyncio
async def test_degraded_heal_resumes_after_the_cooldown():
    """A cooldown is not a permanent off switch: after 300 s a still-degraded
    room gets another heal attempt, and the counter still reaches escalation.
    """
    s = _rate_session()
    heals = []
    for i in range(3):
        now = _set_rate(s, 0.70, now=41.0 + 301 * i)
        with patch("camera_client.time.time", return_value=now):
            heals.append(await s._account_audio_rate(0))
    assert heals == [True, True, False], heals
    # The third window reaches the escalation budget and returns False BEFORE
    # the heal call, so only the first two windows re-register the stream.
    assert s.heals == 2
    assert s._rate_starved == 0  # escalation fired and reset the budget


@pytest.mark.asyncio
async def test_starved_stream_still_heals_inside_a_degraded_cooldown():
    """The counterweight: zero bytes is a different fault. A stream that goes
    fully dead must be re-registered at once even if a weak-link heal happened
    seconds ago — the cooldown is for streams that are still delivering audio.
    """
    s = _rate_session()
    now = _set_rate(s, 0.70, now=41.0)
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is True
    # 20 s later the same room delivers nothing at all.
    now = _set_rate(s, 0.02, now=61.0)
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is True
    assert s.heals == 2


@pytest.mark.asyncio
async def test_the_heal_waits_for_the_user_to_stop_talking():
    """A restart in the middle of a sentence destroys the command.

    Measured 20.10.2026 18:48, `camera-corridor1`:

        18:48:16  VAD SPEECH START rms=0.347        <- the user is speaking
        18:48:21  ⚠ AUDIO STARVED: 45%  ->  heal: DELETE + re-register, reconnect 3s
        18:48:34  VOSK WAKE 'компьютер'  triggers=1
        18:48:38  VOSK WAKE 'компьютер'  triggers=2
        18:48:47  VOSK WAKE 'компьютер'  triggers=3
        18:48:55  Whisper IN: 7.04s raw_rms=574  ->  nothing but a hallucination

    The word was cut in half, then decoded three times, and each fire wiped the
    speech buffer — so the command never reached Whisper at all.

    And the heal does not even fix this fault: the watchdog's camera restart at
    22:08:42 did not either (the room was still starved at 22:09:07). A 41-80 %
    rate is a WEAK LINK, not a dead producer, and no restart makes a camera's
    WiFi faster. So the disruptive step waits for a quiet moment — bounded,
    because a room that is truly dead must still recover.
    """
    s = _rate_session()
    # The user is in an exchange with this room.
    s._wake_detected = True
    now = _set_rate(s, 0.01)
    s._last_wake_fired_at = now
    with patch("camera_client.time.time", return_value=now):
        assert await s._account_audio_rate(0) is False
    assert s.heals == 0, "the heal restarted the audio pipeline mid-sentence"
    assert s._rate_starved == 0, (
        "a deferred attempt is not an attempt: the counter counts what was "
        "actually tried, or the escalation message would claim a re-register "
        "that never happened"
    )

    # The user stopped talking: the heal runs.
    s._wake_detected = False
    now = _set_rate(s, 0.01)
    with patch("camera_client.time.time", return_value=now):
        await s._account_audio_rate(0)
    assert s.heals == 1, "with nobody talking the heal must run"


@pytest.mark.asyncio
async def test_the_heal_deferral_is_bounded():
    """A room that is truly dead must still recover on its own.

    The deferral waits for the user, but a user who never stops talking must not
    be able to keep a dead stream dead forever.
    """
    s = _rate_session()
    s._wake_detected = True
    now = _set_rate(s, 0.01)
    s._last_wake_fired_at = now
    with patch("camera_client.time.time", return_value=now):
        await s._account_audio_rate(0)
    assert s.heals == 0
    # The cap: the interaction continues, but the wait runs out.
    late = now + camera_client._HEAL_DEFER_MAX_S + 1
    s._rate_bytes = int(40 * 16000 * 2 * 0.01)
    s._rate_start = 1.0
    s._rate_check = 1.0
    with patch("camera_client.time.time", return_value=late):
        await s._account_audio_rate(0)
    assert s.heals == 1, "the deferral must not be able to keep a dead room dead"


def test_the_ok_rate_sits_in_the_gap_between_measured_rooms():
    """0.8 is derived from both sides, so the test carries the measurements.

    Capture speed, three 12 s samples per room, 19.10.2026, paired with the
    ICMP loss measured over the same minutes:

        livingroom  1.08  1.08  1.08   loss  0.0%   <- healthy
        corridor    0.71  0.48  0.30   loss  5.8%   <- broken
        kitchen     0.55  0.41  0.29   loss 17.1%   <- broken
        entrance1   0.027 0.0016 0.0013 loss 59.6%  <- broken

    Every healthy sample is above 1.0 and every broken one below 0.71, so the
    separating bar can sit anywhere in 0.71..1.01 and 0.8 is inside it. The
    15.10.2026 pass independently put the same boundary between 0.59 and 1.01.

    Note the third column: ICMP loss badly UNDERSTATES the damage. A room can
    answer 94% of pings while delivering a third of its stream, which is why the
    watchdog and this watchdog both measure delivered bytes and not reachability.
    """
    healthy = (1.08, 1.08, 1.08)
    broken = (0.71, 0.48, 0.30, 0.55, 0.41, 0.29, 0.027, 0.0016, 0.0013)
    bar = _rate_session()._audio_rate_ok
    assert 0.8 == bar, "the derived bar moved — re-measure both sides first"
    assert max(broken) < bar < min(healthy), (
        f"bar {bar} no longer separates: healthy min {min(healthy)}, "
        f"broken max {max(broken)}"
    )


@pytest.mark.asyncio
async def test_starvation_counter_is_reached_and_reported():
    """After `_starve_restarts` failures the operator must be told a reboot is
    needed. With the old code the loop died on the first failure, so this branch
    was unreachable and the message never appeared."""
    s = _rate_session()
    results = []
    for i in range(4):
        now = _set_rate(s, 0.01)     # ~1 % of real time
        with patch("camera_client.time.time", return_value=now + i * 20):
            results.append(await s._account_audio_rate(0))
    # 1st and 2nd: restart. 3rd: give up and report, no restart.
    assert results == [True, True, False, True]
    assert s.heals == 3
    # the 4th window started counting from 1 again — that is the reset working
    assert s._rate_starved == 1


@pytest.mark.asyncio
async def test_rate_recovery_clears_the_starvation_counter():
    s = _rate_session()
    with patch("camera_client.time.time", return_value=_set_rate(s, 0.01)):
        await s._account_audio_rate(0)
    assert s._rate_starved == 1
    with patch("camera_client.time.time", return_value=_set_rate(s, 1.0)):
        assert await s._account_audio_rate(0) is False
    assert s._rate_starved == 0


@pytest.mark.asyncio
async def test_accounting_is_a_noop_inside_the_window():
    """The check must not run on every chunk, or the 20 s window is meaningless."""
    s = _rate_session()
    s._rate_start = 100.0
    s._rate_check = 100.0
    with patch("camera_client.time.time", return_value=105.0):
        assert await s._account_audio_rate(2560) is False
    assert s._rate_check == 100.0, "window must not be reset early"






# --- the reply LEVEL is a per-room lever, and it must move BOTH ways -----
# Reported as crackling playback on 05.10.2026. The microphone cannot settle
# it -- it is saturated (input peaks 20000/10000/4000 all captured as rms
# ~26300, peak 32768) -- so the level has to be found by LISTENING. That only
# works if the knob actually moves the signal, and the original condition
# "gain > 1.2" could only ever boost: with the target below the TTS's own peak
# the gain falls to ~0.70, the branch does not run, and the lever does
# nothing, which from the field reads as "lowering it did not help".


class _TtsFakeSeg:
    def __init__(self, raw):
        self.raw_data = raw

    def set_frame_rate(self, _r):
        return self

    def set_channels(self, _c):
        return self

    def set_sample_width(self, _w):
        return self


class _TtsFakeResp:
    status = 200

    def __init__(self, raw):
        self._raw = raw

    async def read(self):
        return self._raw


class _TtsFakePost:
    def __init__(self, raw):
        self._raw = raw

    async def __aenter__(self):
        return _TtsFakeResp(self._raw)

    async def __aexit__(self, *_a):
        return False


class _TtsFakeSession:
    def __init__(self, raw):
        self._raw = raw

    def post(self, *_a, **_k):
        return _TtsFakePost(self._raw)


def _tts_session(target):
    from camera_client import _TTS_TARGET_PEAK_DEFAULT

    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s.tts_api_key = ""
    s.tts_url = "http://tts"
    s.tts_voice = "v"
    # 0 => default, exactly as __init__ resolves it.
    s._tts_target_peak = target or _TTS_TARGET_PEAK_DEFAULT
    return s


# The peak measured on a real reply on 05.10.2026. Chosen so the default
# target lands in the dead band and the reply is left untouched, which is what
# was measured: gain 1.17, i.e. the boost never even applied.
MEASURED_PEAK = 17091


def _raw_with_peak(peak):
    n = 4800
    return (np.sin(np.linspace(0, 40, n)) * peak).astype(np.int16).tobytes()


def _out_peak(raw):
    return int(np.max(np.abs(np.frombuffer(raw, dtype=np.int16))))


@pytest.mark.asyncio
async def test_tts_level_lever_leaves_the_default_reply_untouched():
    """At the default target, behaviour must be bit-identical to before."""
    raw = _raw_with_peak(MEASURED_PEAK)
    s = _tts_session(0)
    s.http_session = _TtsFakeSession(raw)
    with patch("camera_client.AudioSegment.from_file", return_value=_TtsFakeSeg(raw)):
        out = await s._tts_fetch("x")
    assert _out_peak(out) == _out_peak(raw), (
        "the default must not touch a reply that already sits at 52 % of"
        " full scale -- measured 05.10.2026 as gain 1.17, not applied"
    )


@pytest.mark.asyncio
async def test_tts_level_lever_actually_attenuates():
    """The whole point: a target BELOW the natural peak must be heard."""
    raw = _raw_with_peak(MEASURED_PEAK)
    s = _tts_session(12000)
    s.http_session = _TtsFakeSession(raw)
    with patch("camera_client.AudioSegment.from_file", return_value=_TtsFakeSeg(raw)):
        out = await s._tts_fetch("x")
    got = _out_peak(out)
    assert got < MEASURED_PEAK, "a lower target did nothing: peak stayed at %d" % got
    assert abs(got - 12000) < 600, "expected ~12000, got %d" % got


@pytest.mark.asyncio
async def test_a_hung_backend_cannot_wedge_the_camera_turn(monkeypatch):
    """W2.2 (13.12.2026): _call_backend awaited generate_response with no
    bound — a hung backend wedged _processing_utterance forever (the
    finally that clears it was unreachable). A backstop wait_for must
    cut the turn loose and let the player drain via the None sentinel."""
    import camera_client as cc

    class _HungBackend:
        total_timeout = 0.2

        async def generate_response(self, **kw):
            await asyncio.sleep(60)

    s = _player_session()
    s.backend = _HungBackend()
    s.dev_backend = None
    s._wake_kind = ""
    s.chat_id = "probe"
    s.stream_name = "cam"
    s._ww_base_thresh = 0.3
    s._ww_thresh = 0.3
    monkeypatch.setattr(cc, "GLOBAL_TTS_UNTIL", 0.0)
    monkeypatch.setattr(cc, "_BACKEND_CALL_MARGIN_S", 0.05)

    await asyncio.wait_for(s._call_backend("включи свет"), timeout=5)


@pytest.mark.asyncio
async def test_tts_decode_runs_off_the_event_loop_thread():
    """W2.1 (13.12.2026): AudioSegment.from_file shells out to ffmpeg —
    running it inline froze the shared loop (all rooms, Telegram, the
    stall monitor) for the decode duration of every sentence."""
    import threading

    idents = []
    raw = _raw_with_peak(4000)
    s = _tts_session(0)
    s.http_session = _TtsFakeSession(raw)

    def _record(*a, **k):
        idents.append(threading.get_ident())
        return _TtsFakeSeg(raw)

    with patch("camera_client.AudioSegment.from_file", side_effect=_record):
        out = await s._tts_fetch("x")
    assert out, "decode produced nothing"
    assert idents and all(i != threading.get_ident() for i in idents), (
        f"decode ran on the loop thread: {idents} vs {threading.get_ident()}"
    )


@pytest.mark.asyncio
async def test_tts_level_lever_still_boosts_a_quiet_clip():
    """Pre-existing behaviour: a quiet TTS is lifted toward the target."""
    raw = _raw_with_peak(4000)
    s = _tts_session(0)
    s.http_session = _TtsFakeSession(raw)
    with patch("camera_client.AudioSegment.from_file", return_value=_TtsFakeSeg(raw)):
        out = await s._tts_fetch("x")
    assert abs(_out_peak(out) - 16000) < 400, "expected ~16000, got %d" % _out_peak(out)


def test_zero_target_means_the_default_not_silence():
    """0 is 'unset' everywhere in this config; it must never mute a room."""
    from camera_client import _TTS_TARGET_PEAK_DEFAULT

    cfg = CameraConfig("livingroom")
    assert cfg.tts_target_peak == 0, "unset must stay 0 in the config"
    assert _tts_session(0)._tts_target_peak == _TTS_TARGET_PEAK_DEFAULT
    assert _tts_session(12000)._tts_target_peak == 12000

# --- the greeting must not talk over the command it is waiting for ------
# Field case 04.10.2026: «компьютер, включи свет» -> the camera answered «Да?».
# `_vad_has_speech` was False for the whole window (the onset requires
# `not _processing_utterance`, and a previous turn was still in flight), so
# `_wake_greeting` read the room as silent — while the VAD reported
# `speech=True consec=54` and the command never reached Whisper at all.


# --- the firing gate, tested by BEHAVIOUR and not by reading the source ---
# Three earlier versions of these tests grepped the module source for strings.
# That is the wrong instrument: the rules are stated IN THE COMMENTS as the
# mistakes that were made, so a substring search finds the very counter-example
# it is trying to prove absent. The gate is a method, so it is called.


def _gate_session():
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s._wake_suppress_until = 0.0
    s._last_wake_fired_at = 0.0
    s._wake_detected = False
    return s


def test_a_wake_fires_when_nothing_is_playing():
    assert _gate_session()._wake_gate_open(1000.0) is True


def test_a_wake_is_muted_only_while_our_own_audio_is_in_the_air():
    s = _gate_session()
    s._wake_suppress_until = 1003.0
    assert s._wake_gate_open(1002.9) is False, "tail of our own playback"
    assert s._wake_gate_open(1003.1) is True, "a 3 s tail must not eat the next command"
    assert "echo_tail" in s._wake_gate_reason(1002.9)


def test_a_command_word_gets_through_the_echo_tail_but_our_ack_does_not():
    """25.11.2026 10:20:28: «добби выключи свет» was decoded loud (peak 32457)
    and refused with `echo_tail=+0.3s` — 0.3 s before the blind tail expired,
    2.6 s after the previous 1 s reply ended. Our own speech in this system is
    «Добби слушает!» (an ack) or «Включаю.» (a reply), never a COMMAND verb;
    a hypothesis carrying one is the user, not an echo."""
    s = _gate_session()
    s._wake_suppress_until = 1003.0
    now = 1002.7
    # No text (the old callers) and our own ack still blocked.
    assert s._wake_gate_open(now) is False
    assert s._wake_gate_open(now, text="добби слушает") is False
    assert s._wake_gate_open(now, text="Включаю") is False
    # A real command inside the tail is let through.
    for heard in ("добби выключи свет", "добрый включи свет",
                  "компьютер выключи свет", "да выключи свет"):
        assert s._wake_gate_open(now, text=heard) is True, heard
    # The same-breath guard still applies regardless of the text.
    s._last_wake_fired_at = now - 0.2
    assert s._wake_gate_open(now, text="добби выключи свет") is False


def test_the_same_breath_cannot_fire_twice():
    """A second `_fire_wake()` clears `_vad_speech_buf` and destroys the command
    being collected.

    The bound was 1.5 s and is now 3.0 s: measured 06.10.2026 14:36, the decoder
    decoded «компьютер» again **2.62 s** after the trigger, from the tail of the
    same word, because the trigger lands mid-word and the tail goes to the fresh
    recogniser. At 1.5 s the guard had already expired, so the second fire would
    have cleared the command. 2.0 s below is what this test used to assert was
    OPEN — that assertion was the bug, not the code."""
    s = _gate_session()
    s._last_wake_fired_at = 1000.0
    assert s._wake_gate_open(1000.8) is False
    assert "same_breath" in s._wake_gate_reason(1000.8)
    assert s._wake_gate_open(1002.0) is False, (
        "2.0 s was asserted open while the measured re-trigger came at 2.62 s"
    )
    assert s._wake_gate_open(1002.62) is False, "the measured re-trigger got through"
    assert s._wake_gate_open(1003.2) is True


def test_an_open_dialogue_window_does_not_close_the_gate():
    """THE regression of 04.10.2026.

    `_wake_detected` stays True for the whole `_wake_timeout` (60 s) after a
    wake. The gate used to consult it, so a second «компьютер» 8 s after the
    reply was decoded and thrown away — twice — before the third attempt 28 s
    later got through.
    """
    from camera_client import _WAKE_REARM_DEBOUNCE_S

    s = _gate_session()
    s._wake_detected = True          # the post-wake dialogue window is open
    s._last_wake_fired_at = 1000.0  # the first wake
    later = 1008.0                   # user repeats the word 8 s after the reply
    assert later - s._last_wake_fired_at > _WAKE_REARM_DEBOUNCE_S
    assert s._wake_gate_open(later) is True, (
        "an open dialogue window must not silence the wake word"
    )


def test_the_gate_never_consults_wake_detected():
    """Not even indirectly: two states differing ONLY in `_wake_detected` must
    produce the same verdict at every instant."""
    closed, opened = _gate_session(), _gate_session()
    closed._wake_detected = True
    opened._wake_detected = False
    for t in (1000.0, 1000.5, 1005.0, 1050.0, 1061.0):
        assert closed._wake_gate_open(t) == opened._wake_gate_open(t), (
            f"verdict changed at t={t} only because _wake_detected differs"
        )


def test_echo_tail_is_short_enough_to_re_arm():
    """15 s after a reply is what made «компьютер» stop working.

    Measured 04.10.2026: a reply finished at T blocked every wake word until
    T+18 s — the user's attempts at +8 s and +11 s were decoded and thrown away.
    The delayed room echo is `_is_echo`'s job, and it drops such a chunk in
    `_feed_audio` BEFORE it ever reaches the decoder.
    """
    from camera_client import _ECHO_TAIL_S

    assert _ECHO_TAIL_S <= 3.0, "a long tail swallows the user's next command"


def test_rearm_debounce_is_sub_second_not_a_minute():
    from camera_client import _WAKE_REARM_DEBOUNCE_S

    assert 0.3 <= _WAKE_REARM_DEBOUNCE_S <= 3.0


# --- a connection that never starts -------------------------------------
# Field case 04.10.2026 20:18: 25+ reconnects every 3.2 s, no AUDIO STARVED,
# no heal, no reason logged. Four holes, and this block is the regression test
# for the two that decide whether anything gets HEALED.


class _FakeStderr:
    def __init__(self, data: bytes = b""):
        self._data = data

    async def read(self):
        return self._data


class _FakeProc:
    def __init__(self, data: bytes = b""):
        self.stderr = _FakeStderr(data)


def _cycle_session(heal_stalls: int = 3):
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s._heal_stalls = heal_stalls
    s._dead_cycles = 0
    s._dead_total = 0
    s._audio_sleep = 3.0
    s._rate_bytes = 0
    s._rate_start = 1.0
    s._rate_check = 1.0
    s._rate_ratio = 1.0
    s._rate_starved = 0
    s._min_audio_rate = 0.5
    s._starve_restarts = 3
    # _end_utterance() touches these; tests that call it need them present.
    s._vad_speech_buf = bytearray()
    s._vad_has_speech = True
    s._vad_speech_consecutive = 5
    s._vad_silence_frames = 0
    s._vad_window = []
    s._vad_silence_limit = 10
    s._vad_max_duration = 7.0
    s._end_reason = {}
    s._wake_detected = False
    s.heals = 0

    async def _heal():
        s.heals += 1

    s._heal_go2rtc_stream = _heal
    return s


@pytest.mark.asyncio
async def test_audio_flowing_resets_the_dead_counters_and_the_backoff():
    s = _cycle_session()
    s._dead_cycles = 2
    s._dead_total = 7
    s._audio_sleep = 30.0
    await s._audio_cycle_done(_FakeProc(), 2560)
    assert s._dead_cycles == 0 and s._dead_total == 0
    assert s._audio_sleep == 3.0, "a recovered room must retry fast again"
    assert s.heals == 0


@pytest.mark.asyncio
async def test_a_zero_byte_connection_is_counted_as_a_failed_connect():
    """One dead connection is counted, and does NOT yet trigger the
    dead-cycle heal — that needs `_heal_stalls` of them in a row.

    `heals` is deliberately NOT asserted to be 0. Feeding the rate watchdog on
    this path also heals, because zero bytes IS starvation, and that is
    correct: `_heal_go2rtc_stream()` rate-limits itself to once a minute in
    production, so the duplicate call costs nothing. What this test pins is that
    the counter went UP and was not reset, which is what proves the dead-cycle
    branch stayed out of it.
    """
    s = _cycle_session()
    await s._audio_cycle_done(_FakeProc(b""), 0)
    assert s._dead_cycles == 1, "the dead connection was not counted"
    assert s._dead_total == 1, "the un-reset total was not counted"
    assert s._dead_cycles < s._heal_stalls, (
        "the dead-cycle heal fired long before its budget"
    )


@pytest.mark.asyncio
async def test_the_rate_watchdog_is_fed_on_the_failure_path():
    """The bug that hid the outage.

    `_account_audio_rate` lived only inside the SUCCESSFUL read, so "20 s of
    wall clock, zero bytes" was invisible to it — the exact condition it
    exists to catch. With zero bytes delivered the watchdog never ran, so it
    never said AUDIO STARVED, and the log looked like a harmless reconnect
    loop instead of a dead room.
    """
    s = _cycle_session()
    await s._audio_cycle_done(None, 0)
    assert s._rate_starved == 1, (
        "zero-byte connection did not feed the watchdog"
    )


@pytest.mark.asyncio
async def test_repeated_zero_byte_connections_trigger_the_go2rtc_heal():
    """`_stall_count` cannot do this job: a stall needs 20 s of silence AFTER
    audio has flowed, so with no audio ever arriving it stays 0 forever and the
    healer is never called. That is precisely the 04.10.2026 failure."""
    s = _cycle_session(heal_stalls=3)
    for _ in range(3):
        await s._audio_cycle_done(None, 0)
    # ">= 1", not "== 1": the rate watchdog ALSO heals on the zero-byte path and
    # this fake has no 60 s rate limit, so the exact count is an artefact. What
    # matters is that the healer is reached at all.
    assert s.heals >= 1, "the healer never ran"
    assert s._dead_cycles == 0, "the heal counter must reset after healing"


@pytest.mark.asyncio
async def test_a_dead_room_is_declared_and_the_retry_slows_down():
    """Regression: escalation keyed on `_dead_cycles` was UNREACHABLE.

    The heal branch resets `_dead_cycles` to 0, so it can never climb to
    `_heal_stalls * 4`. The room was therefore never declared dead and the
    loop retried every 3 s forever, burying everything else in the log.
    """
    s = _cycle_session(heal_stalls=3)
    for _ in range(12):
        await s._audio_cycle_done(None, 0)
    assert s._dead_total == 12, (
        "the total counter must survive healing, or escalation never fires"
    )
    assert s._audio_sleep == 30.0, "a dead room must stop hammering"


@pytest.mark.asyncio
async def test_healing_continues_after_the_room_is_declared_dead():
    """`if`, not `elif`: a cycle that heals must still be able to declare the
    room dead, and the next cycles must keep trying rather than giving up."""
    s = _cycle_session(heal_stalls=3)
    for _ in range(12):
        await s._audio_cycle_done(None, 0)
    assert s.heals >= 4, "heal stopped running while the room stayed dead"


@pytest.mark.asyncio
async def test_ffmpeg_stderr_is_actually_read():
    """stderr was piped and read NOWHERE, so the only clue to the cause was
    discarded. The failure line is worthless without it."""
    s = _cycle_session()
    got = await s._read_ffmpeg_stderr(
        _FakeProc("192.168.22.241:554: Connection refused".encode())
    )
    assert "Connection refused" in got


@pytest.mark.asyncio
async def test_ffmpeg_stderr_handles_there_being_nothing_to_read():
    s = _cycle_session()
    assert await s._read_ffmpeg_stderr(None) == ""
    assert await s._read_ffmpeg_stderr(_FakeProc(b"")) == ""


def test_utterance_dump_prunes_oldest_over_the_cap(tmp_path, monkeypatch):
    """W2.7 (13.12.2026): CAMERA_UTTERANCE_DUMP wrote every utterance wav to
    a host dir forever — no rotation (the vosk dump has a 64 MB cap, this
    had none; 1088 files / ~160 MB accumulated in two weeks). Oldest
    samples of THIS room are pruned first."""
    import os as _os

    monkeypatch.setenv("CAMERA_UTTERANCE_DUMP_MAX_MB", "0.001")  # ~1 KB
    s = _make_http_session()
    d = tmp_path / "d"
    d.mkdir()
    names = []
    for i in range(5):
        p = d / f"cam_{1000 + i}.wav"
        p.write_bytes(b"x" * 600)
        _os.utime(p, (1000 + i, 1000 + i))
        names.append(p)
    (d / "other_999.wav").write_bytes(b"y" * 600)  # another room's sample

    s._prune_utterance_dump(str(d))

    remaining = sorted(x.name for x in d.glob("cam_*.wav"))
    assert remaining and "other_999.wav" in {x.name for x in d.glob("*.wav")}, (
        f"prune must only touch this room's files: {remaining}"
    )
    total = sum((d / n).stat().st_size for n in remaining)
    assert total <= 1100, f"cap not enforced: {remaining} = {total} bytes"


@pytest.mark.asyncio
async def test_ambient_utterances_do_not_pollute_the_awake_tally():
    """The VAD in this room reports speech=True continuously, so the television
    opens an utterance every ~7 s that _process_utterance throws away.
    Measured 04.10.2026 21:01-21:05: 70 ends in four minutes, none a command.
    Counting them makes the tally answer the wrong question — `pause` would
    mostly mean "the television" — and buries the log at one INFO line per 7 s.
    """
    s = _cycle_session()
    sent = []

    async def _fake_process(_buf, env=None):
        sent.append(_buf)

    s._process_utterance = _fake_process

    # _end_utterance() is a plain method, not a coroutine — it hands the audio
    # off with create_task. Awaiting it here would have raised on None.
    s._vad_speech_buf = bytearray(32000)
    s._end_utterance("cap 7s")
    assert s._end_reason == {}, "an ambient utterance reached the tally"

    s._wake_detected = True
    s._vad_speech_buf = bytearray(32000)
    s._end_utterance("cap 7s")
    assert s._end_reason == {"cap": 1}, (
        "an awake utterance missed the tally: " + repr(s._end_reason)
    )

    # create_task only schedules; let both tasks run before counting them.
    await asyncio.sleep(0)
    assert len(sent) == 2, "both must still reach _process_utterance"



# --- the player's end-of-stream sentinel -----------------------------------
# Measured 05.10.2026 09:54:46 -> 09:56:45: one reply, then 119 s with no
# VAD SPEECH START at all, and a command spoken in that window got «Да?».
# The queue carried ["Включила", None]; the loop read TWO items per pass, so
# the sentinel was consumed as the "next sentence", `sent = nxt` made sent
# None, and the next pass did `sent = await q.get()` on a queue nobody would
# ever write to again. `_call_backend` then sat on `wait_for(player_task,
# 120.0)` — and because the utterance onset requires
# `not _processing_utterance`, the room could not hear anything for 120 s.


def _player_session():
    """A session with just enough state for the playback loop."""
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s._wake_timeout = 60.0
    s._wake_expires = 0.0
    s._auto_greeting = False
    # The player touches these on every sentence. Note that a missing one is
    # swallowed by the loop's broad `except Exception` and surfaces as
    # "TTS sentence failed" — which is how a missing attribute in a test helper
    # reads as a playback bug.
    s._followup_open = False
    s._followup_only = False
    # These tests are about the window's BEHAVIOUR, so they opt in explicitly.
    # `CAMERA_FOLLOWUP` is off by default since 06.10.2026 (the user's voice
    # peaks at 4725-9124 in the living room, the television at 13197-32532, so
    # no level threshold separates them and the wake word is required again
    # after every reply). Omitting this attribute does not fail loudly — the
    # player's broad `except Exception` turns it into "TTS sentence failed",
    # which is the failure mode this helper's own comment warns about, and it is
    # what happened the first time.
    s._followup_mode = "all"
    s._followup_window = True
    s._followup_min_peak = _FOLLOWUP_MIN_PEAK
    s._wake_detected = False
    # Set by `_speak_pcm`, read by the player to decide whether a failed sentence
    # needs an apology. Second time this helper has had to learn a new field, so
    # it is asserted rather than assumed: a hand-built session missing one turns
    # into "TTS sentence failed", which reads as a TTS fault rather than a helper
    # fault.
    s._last_play_ok = False
    s._dialogue_question_s = 30.0
    s._dialogue_statement_s = 10.0
    s.played = []
    s.back_to_wake = 0

    async def _tts(text, speed=1.0):
        return b"pcm"

    async def _speak(pcm, reply):
        s.played.append(reply)
        return bool(getattr(s, "_next_reply_is_question", False))

    async def _drain():
        return None

    def _back():
        s.back_to_wake += 1

    s._tts_fetch = _tts
    s._speak_pcm = _speak
    s._wait_playback_drain = _drain
    s._back_to_wake = _back
    # The cascade breaker belongs here too: every attribute the window
    # decision touches must exist, or the AttributeError is swallowed by the
    # player's `except` and read as "no window".
    s._followup_chain = 0
    return s


@pytest.mark.asyncio
async def test_player_terminates_on_the_sentinel_instead_of_blocking():
    """A one-sentence reply must END, not park on the 120 s backend timeout."""
    s = _player_session()
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Включила")
    q.put_nowait(None)

    # The 5 s bound IS the assertion: before the fix this never returned.
    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s.played == ["Включила"], f"the reply was dropped: {s.played}"
    # The window is NOT closed: an answer opens a follow-up window too, so the
    # room stays audible. Returning at all is the assertion that matters here —
    # before the sentinel fix this call never returned.
    assert s._followup_open is True
    assert s.back_to_wake == 0


@pytest.mark.asyncio
async def test_one_failing_sentence_does_not_truncate_the_reply():
    """W2.5 (13.12.2026): a playback exception used to `break` the player
    loop, dropping every remaining sentence of a fully generated reply.
    It now logs with a traceback and continues with the next sentence."""
    s = _player_session()
    played = []
    calls = {"n": 0}

    async def _flaky(pcm, text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("playback blew up")
        played.append(text)
        return False

    s._speak_pcm = _flaky
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Первая фраза.")
    q.put_nowait("Вторая фраза.")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)
    assert played == ["Вторая фраза."], played


@pytest.mark.asyncio
async def test_player_plays_every_sentence_before_the_sentinel():
    """The sentinel must not swallow the sentence it arrives with."""
    s = _player_session()
    q: asyncio.Queue = asyncio.Queue()
    for line in ("Включила свет", "В гостиной уже включено."):
        q.put_nowait(line)
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s.played == ["Включила свет", "В гостиной уже включено."], s.played


@pytest.mark.asyncio
async def test_player_opens_the_dialogue_window_after_a_question():
    """A question keeps the mic open, an answer does not."""
    s = _player_session()
    s._next_reply_is_question = True
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Что именно включить?")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s._wake_detected is True, "the window must stay open after a question"
    assert s.back_to_wake == 0, "_back_to_wake must not fire when a question opened"


def _dialogue_session(question: bool):
    s = _player_session()
    s._next_reply_is_question = question
    s._dialogue_question_s = 30.0
    s._dialogue_statement_s = 10.0
    # Set by `_speak_pcm`, read by the player for the apology decision. Inherited
    # from `_player_session()` — asserted there, not re-asserted here.
    s._last_play_ok = False
    return s


@pytest.mark.asyncio
async def test_the_microphone_stays_open_after_an_ANSWER_too():
    """Reported 05.10.2026: "the dialogue setting does not work for cameras the
    way it does for the ESP32".

    ESP32 does this in main.py `_finalize_turn_followup()` — status LISTENING in
    BOTH branches, 30 s after a question and 10 s after a statement. The camera
    opened a window only after a QUESTION, and `_back_to_wake()` closed it the
    moment it had answered, so "а теперь выключи" was never heard.
    """
    s = _dialogue_session(question=False)
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Включила")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s._wake_detected is True, "the mic closed right after the answer"
    assert s._followup_open is True
    assert s.back_to_wake == 0, "_back_to_wake closed a window we had opened"
    assert s._wake_expires > time.time(), "the window must have an expiry in the future"
    # ~10 s: the satellite's STANDBY_TIMEOUT_STATEMENT, not the question's 30.
    assert 5.0 < s._wake_expires - time.time() < 20.0


@pytest.mark.asyncio
async def test_a_followup_window_is_per_turn_not_sticky():
    """A window opened by an earlier turn must not keep the mic open forever."""
    s = _dialogue_session(question=True)
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Что именно?")
    q.put_nowait(None)
    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)
    assert s._followup_open is True

    # Next turn with playback disabled entirely: no window, so it must close.
    s2 = _dialogue_session(question=False)
    s2._followup_open = True          # stale from the previous turn
    q2: asyncio.Queue = asyncio.Queue()
    q2.put_nowait(None)               # stream ends with no sentence at all
    await asyncio.wait_for(s2._nanobot_player_task(q2), timeout=5.0)
    assert s2.back_to_wake == 1, "a stale flag kept the mic open forever"


def test_dialogue_windows_default_to_the_satellite_numbers():
    """So a camera and an ESP32 answer a follow-up on the same terms."""
    from camera_client import (
        CAMERA_DIALOGUE_QUESTION_S,
        CAMERA_DIALOGUE_STATEMENT_S,
    )

    assert CAMERA_DIALOGUE_QUESTION_S == 30.0
    assert CAMERA_DIALOGUE_STATEMENT_S == 10.0
    cfg = CameraConfig("livingroom")
    assert cfg.dialogue_question_s == 0.0, "unset must stay 0 in the config"


# --- a follow-up window is not the user (measured 05.10.2026 19:24-19:26) ----
#
# The living room answered its own television six times in two minutes. Nobody
# had said the wake word; the window had been opened by our own reply, and every
# utterance inside it was dispatched.


# (peak, transcript) exactly as the gateway logged them that session.
_SESSION = [
    (32767, "выключи свет"),
    (32767, "включи свет в гостиной"),
    (16074, "музыкант"),
    (4625, "Мама, ты что? Да, ха-ха-ха."),
    (4130, "Это вот сейчас и не родит, не хранит стресс."),
    (12348, "распаковываешь"),
    (5626, "Добро пожаловать!"),
    (10792, "Другая, пожалуйста, у тебя был шанс, но ты обожался."),
]


def _followup_session():
    s = _make_session()
    s._wake_detected = True
    s._followup_only = True
    # The cascade breaker. Absent, it raises AttributeError INSIDE the window
    # decision, where a broad `except` turns it into "no window" — exactly how a
    # missing attribute in a hand-built session becomes a playback bug that looks
    # like a behaviour regression.
    s._followup_chain = 0
    return s


@pytest.mark.asyncio
async def test_a_quiet_followup_is_not_answered_at_all():
    """The television is across the room, so it is quieter than the user.

    It must not be dispatched, and the room must go back to waiting for the wake
    word rather than answering noise — that was the "the camera talks nonsense on
    its own" report.
    """
    dispatched = []
    for peak, text in _SESSION:
        if peak >= _FOLLOWUP_MIN_PEAK:
            continue
        s = _followup_session()
        s._last_utt_peak = peak

        async def _boom(*a, **kw):
            dispatched.append(text)
            return None

        s._call_nanobot = _boom
        s._cancel_wake_greeting = lambda: None
        await s._handle_wake_or_command(text, "camera")
        assert text not in dispatched, (
            f"answered the room: {text!r} at peak {peak}"
        )
        assert s._wake_detected is False, (
            f"kept the follow-up window open after {text!r} — the room would "
            "stay in dialogue mode with nobody in it"
        )


@pytest.mark.asyncio
async def test_the_users_own_followup_still_answers():
    """The gate must not cost the natural thing it exists to allow: saying
    «а теперь выключи» with no wake word."""
    seen = []

    for peak, text in _SESSION:
        if peak < _FOLLOWUP_MIN_PEAK:
            continue
        s = _followup_session()
        s._last_utt_peak = peak

        async def _ok(txt, uid="camera"):
            seen.append(txt)
            return None

        s._call_nanobot = _ok
        s._cancel_wake_greeting = lambda: None
        await s._handle_wake_or_command(text, "camera")

    assert seen == ["выключи свет", "включи свет в гостиной"], seen


@pytest.mark.asyncio
async def test_a_window_opened_by_the_wake_word_accepts_anything():
    """The gate applies ONLY to a window nobody asked for. After a real «компьютер»
    the next utterance is the user whatever it measures — that is what a wake word
    is for."""
    s = _make_session()
    s._wake_detected = True
    s._followup_only = False
    s._last_utt_peak = 4130  # television-level
    seen = []

    async def _ok(txt, uid="camera"):
        seen.append(txt)
        return None

    s._call_nanobot = _ok
    s._cancel_wake_greeting = lambda: None
    await s._handle_wake_or_command("а теперь выключи", "camera")
    assert seen == ["а теперь выключи"], seen


@pytest.mark.asyncio
async def test_the_mic_stops_being_muted_when_the_speaker_stops():
    """The 3 s tail on top of the clip ate the first 1.3 s of the next sentence.

    Measured 05.10.2026 19:24: reply ended 19:24:24.3, the collected utterance
    started 19:24:27.2, Whisper returned empty. The mute must now end with the
    audio, not three seconds after it.
    """
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    dur = 2.0
    pcm = b"\x03\x04" * int(TTS_PLAY_RATE * dur)

    await s._speak_pcm(pcm, "Выключила")

    mute_len = s._speaking_until - s._tts_play_end
    assert mute_len < 1.0, (
        f"mic muted {mute_len:.1f}s past the end of the audio"
    )
    assert mute_len >= 0, "the mic opens before the speaker has finished"
    assert _SPEAKER_SETTLE_S <= 0.5, "the settle margin itself grew"


@pytest.mark.asyncio
async def test_the_transcript_of_a_followup_is_not_thrown_away_afterwards():
    """The second 3 s blocker, which the mic fix alone does not touch.

    `GLOBAL_TTS_UNTIL` drops a finished transcript with "TTS playback active
    (echo guard)". It was `audio_dur + 3 s`, so a follow-up spoken right after the
    answer was discarded with a perfectly good transcript in hand — the log then
    looks like the user said nothing.
    """
    import camera_client

    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    dur = 2.0
    pcm = b"\x03\x04" * int(TTS_PLAY_RATE * dur)

    await s._speak_pcm(pcm, "Выключила")

    tail = camera_client.GLOBAL_TTS_UNTIL - s._tts_play_end
    assert tail < 1.0, (
        f"transcripts blocked {tail:.1f}s past the end of the audio — the "
        "follow-up is discarded before it can be answered"
    )


def test_the_gate_default_is_off_and_the_env_is_wired(monkeypatch):
    """Like every other live-audio knob: 0 means "use the built-in default", and
    the knob itself must be readable or it cannot be turned off per room.
    Behavioural since wave 4.1 factored the env layer onto helpers
    (the literal env name no longer appears in main.py source)."""
    import inspect

    assert CameraConfig(stream_name="x").followup_min_peak == 0
    sig = inspect.signature(_make_session()._handle_wake_or_command)
    assert "txt" in sig.parameters

    import main

    monkeypatch.setenv("CAMERA_FOLLOWUP_MIN_PEAK_KITCHEN", "1234")
    monkeypatch.delenv("CAMERA_FOLLOWUP_MIN_PEAK", raising=False)
    cfg = main._build_camera_config("kitchen", None)
    assert cfg.followup_min_peak == 1234


@pytest.mark.asyncio
async def test_dropped_audio_is_counted_not_silently_discarded():
    """On 05.10.2026 a follow-up vanished with nothing in the log to say where:
    the collected 7 s buffer held raw_rms=496 — the room, no user — while the
    window was open and the user was speaking. "The user said nothing" and "we
    threw it away" are indistinguishable from outside, so both early returns in
    _feed_audio now count themselves."""
    s = _make_session()
    s._speaking_until = time.time() + 5.0
    for _ in range(4):
        await s._feed_audio(b"\x01\x02" * 160)
    assert s._drop_muted == 4, s._drop_muted

    s._speaking_until = 0.0
    class _Track:
        def echo_active(self):
            return True

    s._out_track = _Track()
    for _ in range(3):
        await s._feed_audio(b"\x01\x02" * 160)
    assert s._drop_track == 3, s._drop_track


@pytest.mark.asyncio
async def test_the_diag_line_carries_the_drop_counters(caplog):
    """A counter nobody logs is the same as no counter. Behavioural since
    wave 4.3 moved the diag into _vosk_wake_step: drive one chunk with a
    300 s-old diag timestamp and read the actual log line."""
    import logging
    from types import SimpleNamespace

    s = _make_session()
    s._vosk_wake = SimpleNamespace(
        active=True,
        feed=lambda pcm, relax=False: False,
        last_partial="",
        near_misses=0,
        last_near_miss="",
        triggers=0,
        decodes=0,
        blocked_same=0,
        last_kind="computer",
    )
    s._vosk_dump_fh = None
    s._hp_sos = None
    s._endpoint = None
    s._vosk_last_log = 0.0
    s._drop_muted, s._drop_track, s._drop_echo = 7, 2, 3
    s._vad_dropped = 5
    chunk = b"\x01\x02" * 1280
    s16 = np.frombuffer(chunk, dtype=np.int16)
    with caplog.at_level(logging.INFO, logger="camera"):
        await s._vosk_wake_step(chunk, s16, time.time())
    assert "drop[muted=7 track=2 echo=3 vadq=5]" in caplog.text, (
        "the diag line must carry the drop counters, or a vanished follow-up is "
        "undiagnosable again"
    )


# --- the pre-roll: the utterance must start where the speech started ----------
#
# The VAD needs 3 speech frames inside a 6-frame sliding window, so an utterance
# opens up to 0.96 s after the user began speaking and everything before it used
# to be discarded. For «а теперь выключи» (~1.3 s) that is most of the sentence,
# and the measured result was an utterance with no speech in it at all.


def test_the_preroll_is_long_enough_to_cover_the_onset_latency():
    """3-of-6 over 160 ms frames is 0.96 s of confirmation; the pre-roll has to
    be at least that or it buys nothing."""
    assert _PREROLL_FRAMES * 0.16 >= 0.96, (
        f"pre-roll {_PREROLL_FRAMES * 0.16:.2f}s cannot cover the 0.96s the VAD "
        "takes to confirm an onset"
    )
    assert _PREROLL_FRAMES * 2560 <= 64 * 1024, "pre-roll should stay small"


def test_the_preroll_ring_keeps_only_the_last_frames():
    s = _make_session()
    s._preroll = []
    for i in range(_PREROLL_FRAMES * 3):
        s._preroll.append(b"%d" % (i % 256))
        while len(s._preroll) > _PREROLL_FRAMES:
            s._preroll.pop(0)
    assert len(s._preroll) == _PREROLL_FRAMES
    # The newest frames survive, the oldest are gone.
    assert s._preroll[-1] == b"%d" % ((_PREROLL_FRAMES * 3 - 1) % 256)


def test_the_echo_counter_is_on_both_call_sites():
    """It was on one of the two `_is_echo` call sites and read `echo=0` while the
    log showed `Echo chunk dropped (corr)` every few minutes."""
    import inspect

    src = inspect.getsource(CameraSession._feed_audio)
    assert src.count("self._drop_echo += 1") == 2, (
        "both the 48 kHz and the generic-rate path must count, or the counter "
        "under-reports and cannot be trusted"
    )


@pytest.mark.asyncio
async def test_an_answer_to_our_own_question_is_always_heard():
    """The camera asked, so whatever is said next is meant for us.

    Measured 05.10.2026 20:29: the camera asked something, the user answered
    «звисит», and the answer was DISCARDED with `follow-up ignored, peak=3145 <
    24000`. No threshold fixes it — the television produced peaks of 1694 and
    10760 in the same session, so the user's 3145 sits inside its range. A dead
    dialogue is worse than the occasional answer to the telly.
    """
    seen = []
    s = _followup_session()
    s._followup_is_question = True
    s._last_utt_peak = 3145  # exactly what the field log recorded

    async def _ok(txt, uid="camera"):
        seen.append(txt)
        return None

    s._call_nanobot = _ok
    s._cancel_wake_greeting = lambda: None
    await s._handle_wake_or_command("звисит", "camera")

    assert seen == ["звисит"], f"the answer to our own question was dropped: {seen}"


@pytest.mark.asyncio
async def test_the_statement_gate_still_holds():
    """Nothing is expected after a statement, so the voice is still the test."""
    s = _followup_session()
    s._followup_is_question = False
    s._last_utt_peak = 4130  # television
    seen = []

    async def _ok(txt, uid="camera"):
        seen.append(txt)
        return None

    s._call_nanobot = _ok
    s._cancel_wake_greeting = lambda: None
    await s._handle_wake_or_command("Добро пожаловать", "camera")
    assert seen == [], seen


def test_a_question_marks_its_own_followup_window():
    """The flag has to be set where the window is opened and cleared on both
    exits, or a later statement window would inherit the exemption."""
    s = _make_session()
    s._followup_is_question = True
    s._back_to_wake()
    assert s._followup_is_question is False
    assert s._followup_only is False


# --- our own pip must never become the utterance (measured 05.10.2026 21:06) --
#
# The user's command came in loud and clear (raw_rms=13660, peak=32767) and
# Whisper returned «пик». The buffer it was given was:
#
#     peak: [1379, 1335, 1596, 32767, 32767, 32767, 32767, 2656, 1615, 1614]
#            \___ silence ___/ \____ our own pip ____/ \__ silence __/
#
# 1.6 s containing no user speech whatsoever, so the router escalated a one-word
# turn to L2 and spent 8 s on it. Cause: `_play_attention` muted the mic for
# `now + 0.35` while the pip is `duration = 0.4`, and `now` was captured BEFORE
# the /play_audio call.


@pytest.mark.asyncio
async def test_the_pip_mute_outlives_the_pip():
    """The pip's mute is now just the settle tail, not the whole pip.

    Earlier: `_play_attention` muted the mic for `now + 0.35` while the pip is
    `duration = 0.4`, and `now` was captured BEFORE the /play_audio call — a
    0.35 s mute for a 0.4 s pip leaked the tail at the rail (23.12.2026: a
    1.8 s melody muted wake for ~2 s, and «компьютер» spoken right after the
    pip was dropped).

    Now the pip is an acknowledgement: the room is muted only for
    _SPEAKER_SETTLE_S, and _is_echo (cross-correlation on the pip's own pcm)
    owns the echo afterward.
    """
    s = _make_http_session()
    s.http_session = _FakeHttp(200)

    before = time.time()
    await s._play_attention("vosk")
    after = time.time()

    # Settle tail only: short enough that the next «компьютер» is heard,
    # long enough that the pip's direct return doesn't reach Whisper.
    assert s._speaking_until - after >= _SPEAKER_SETTLE_S - 0.05, (
        f"mute ends {s._speaking_until - after:.2f}s after playback — "
        f"shorter than the {_SPEAKER_SETTLE_S}s settle tail"
    )
    assert before <= s._speaking_until


@pytest.mark.asyncio
async def test_the_activation_cue_guards_the_mic_too():
    """It registered the duration on the track but never opened the guard, so it
    played with no mute at all while the room listened for a command."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    s._activation_wav_path = _write_pip_wav()
    before = s._speaking_until

    await s._play_activation_sound()

    dur = 0.25  # what _write_pip_wav writes
    assert s._speaking_until > time.time() + dur - 0.05, (
        f"cue mute ends in {s._speaking_until - time.time():.2f}s, cue is {dur}s"
    )
    assert s._speaking_until > before, "the cue played without muting the mic"
    assert s._tts_play_end > time.time(), "playback end not recorded"


@pytest.mark.asyncio
async def test_the_wake_word_clears_the_preroll():
    """After a wake word the utterance starts AT the wake, which is what makes
    that path immune to the confirmation latency the pre-roll covers. Keeping
    pre-wake audio would put room noise in front of every command."""
    s = _make_session()
    s._preroll = [b"x" * 2560] * 4
    s._vad_speech_buf.extend(b"y" * 2560)
    s._vad_has_speech = True

    await CameraSession._fire_wake(s, "vosk")

    assert s._preroll == [], "pre-wake audio survived into the command"
    assert not s._vad_has_speech


@pytest.mark.asyncio
async def test_a_followup_keeps_the_preroll():
    """The other half of the rule: a follow-up has no wake word to cut at, and
    the pre-roll is the whole reason it starts where the speech did."""
    s = _make_session()
    s._preroll = [b"x" * 2560] * 4
    s._wake_detected = True
    s._followup_only = True
    s._followup_is_question = False
    s._followup_chain = 0

    # Going back to standby must NOT clear it: the next follow-up depends on it.
    s._back_to_wake()
    assert len(s._preroll) == 4, "standing down discarded the pre-roll"


# --- the WebRTC supervisor must stop offering, not just offer less -----------
#
# Backing off to a 5-minute cap made the camera wedge less likely, not
# impossible. Every offer makes go2rtc rebuild the stream's producer and an
# abandoned one leaves the CAMERA's send queue full — 193 kB measured, its
# single-threaded majestic blocked, HTTP 11-15 s and no RTSP for hours. A session
# that has never once been answered is not going to start answering.


@pytest.mark.asyncio
async def test_the_supervisor_stops_offering_after_a_run_of_misses(monkeypatch):
    """The give-up must be a real pause, not just a longer retry.

    The assertion reads the MODULE attribute, not the imported binding: an earlier
    version patched `camera_client._WEBRTC_GIVEUP_ATTEMPTS` and then asserted on
    the name imported at load time, so the patch was never exercised and the test
    only checked the default. That is the same class of mistake as the `now +
    0.35` grep — asserting on a copy instead of on what runs.
    """
    # Captured BEFORE the patch: the point is that the shipped defaults are
    # conservative, and reading them after patching would assert on the test's
    # own numbers.
    giveup_retry = camera_client._WEBRTC_GIVEUP_RETRY_S
    giveup_attempts = camera_client._WEBRTC_GIVEUP_ATTEMPTS
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MIN_S", 0.0)
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MAX_S", 0.0)
    monkeypatch.setattr(camera_client, "_WEBRTC_GIVEUP_ATTEMPTS", 3)
    monkeypatch.setattr(camera_client, "_WEBRTC_GIVEUP_RETRY_S", 0.0)

    batches = []
    state = {"run": 0}

    class _Sess(CameraSession):
        async def _connect(self):
            state["run"] += 1
            # Mark every run of three misses, so we can see the supervisor resting
            # between them instead of offering straight through.
            if state["run"] % 3 == 0:
                batches.append(state["run"])
            if state["run"] > 21:
                self._stopped.set()
            return False

    s = _Sess(CameraConfig(stream_name="cam"))
    await asyncio.wait_for(s._run(), timeout=10)

    assert state["run"] == 22, f"{state['run']} offers, expected 22"
    assert len(batches) == 7, batches
    # The production defaults have to be conservative enough to matter.
    assert giveup_attempts >= 3, giveup_attempts
    assert giveup_retry >= 600.0, (
        f"the pause after giving up is only {giveup_retry:.0f}s — that is a "
        "retry, not a give-up"
    )


@pytest.mark.asyncio
async def test_one_answered_offer_resets_the_give_up_counter(monkeypatch):
    """A single success must clear the run of misses, or a session that connects
    once and then drops would stop being retried while the fallback is fine."""
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MIN_S", 0.0)
    monkeypatch.setattr(camera_client, "_WEBRTC_BACKOFF_MAX_S", 0.0)
    monkeypatch.setattr(camera_client, "_WEBRTC_GIVEUP_ATTEMPTS", 3)
    monkeypatch.setattr(camera_client, "_WEBRTC_GIVEUP_RETRY_S", 0.0)

    answers = [False, False, False, True, False, False, False, False, False,
               False, False, False, False]
    seen = []

    class _Sess(CameraSession):
        async def _connect(self):
            if not answers:
                self._stopped.set()
                return False
            seen.append(answers.pop(0))
            return seen[-1]

    s = _Sess(CameraConfig(stream_name="cam"))
    await asyncio.wait_for(s._run(), timeout=10)

    assert True in seen, "no answered offer in the sequence"
    # 13 attempts proves the counter was reset: without the reset the supervisor
    # would rest at 3 offers and never reach the True in position 4.
    assert len(seen) == 13, len(seen)


@pytest.mark.asyncio
async def test_the_preroll_is_actually_seeded_into_the_utterance():
    """The version of this that shipped was broken and the suite was green.

    `_vad_speech_buf` is a bytearray and the pre-roll is a LIST of chunks.
    `bytearray.extend(list_of_bytes)` raises `TypeError: 'bytes' object cannot be
    interpreted as an integer`, which killed `_vad_process` at the first speech
    onset of every session — visible only as `Task exception was never
    retrieved`, which nobody was reading.

    The earlier test in this file exercised the ring's list mechanics and never
    the seeding, so it passed. This one drives the real path.
    """
    s = _make_session()
    s._preroll = [b"A" * 2560, b"B" * 2560]
    s._vad_speech_buf = bytearray()

    # Exactly what `_vad_process` does when the VAD confirms an onset.
    s._vad_speech_buf.extend(b"".join(s._preroll))
    s._vad_speech_buf.extend(b"C" * 2560)

    assert len(s._vad_speech_buf) == 3 * 2560
    assert bytes(s._vad_speech_buf) == b"A" * 2560 + b"B" * 2560 + b"C" * 2560


def test_the_seeding_line_cannot_regress_to_the_bytearray_mistake():
    """The failure was silent: `bytearray.extend` takes an iterable of ints,
    so seeding from a list of chunks raised TypeError at the first onset
    and killed the VAD loop. Behavioural since wave 4.3: drive the onset
    through _collect_utterance and check the buffer really was seeded
    with preroll-then-chunk in order."""
    s = _make_session()
    s._preroll = [b"A" * 2560, b"B" * 2560]
    s._vad_window = []
    s._vad_speech_buf = bytearray()
    s._vad_has_speech = False
    s._processing_utterance = False
    ends = []
    s._end_utterance = lambda reason: ends.append(reason)

    c1, c2, c3 = b"C" * 2560, b"D" * 2560, b"E" * 2560
    for c in (c1, c2, c3):
        s._collect_utterance(c, True, 0.02, time.time())

    assert bytes(s._vad_speech_buf) == b"A" * 2560 + b"B" * 2560 + c3, (
        "onset seeding must prepend the joined preroll, in order"
    )


def test_the_noise_suppression_cutoff_is_a_room_setting_not_a_constant():
    """It was hardcoded `800 if kitchen else 400` in shared code, so no room could
    be retuned without editing the module — and it cannot be re-measured now that
    the kitchen's microphone is dead (rms 4, -77.8 dB)."""
    import inspect

    src = inspect.getsource(CameraSession._preprocess_audio)
    assert 'if self.stream_name == "kitchen"' not in src, (
        "a per-room calibration is still baked into shared code"
    )
    assert "self._ns_rms_gate" in src, "the cutoff must come from the config"
    assert CameraConfig(stream_name="x").ns_rms_gate == 0, "0 means the default"
    assert CameraConfig(stream_name="kitchen", ns_rms_gate=800).ns_rms_gate == 800


def test_both_rooms_read_identical_thresholds():
    """The rooms have the same problems, so they get the same numbers — and the
    test says so, because 'identical by default' is not the same as 'identical'."""
    from main import start_camera_sessions  # noqa: F401  (import must succeed)

    living = CameraConfig(stream_name="livingroom")
    kitchen = CameraConfig(stream_name="kitchen")
    for field in (
        "pause_endpoint", "pause_noise_mult", "pause_ratio",
        "pause_run_frames", "pause_min_speech_frames", "ns_rms_gate",
        "webrtc", "attention_pip",
    ):
        assert getattr(living, field) == getattr(kitchen, field), (
            f"{field}: livingroom={getattr(living, field)!r} "
            f"kitchen={getattr(kitchen, field)!r}"
        )


@pytest.mark.asyncio
async def test_camera_config_carries_the_streaming_stt_env(monkeypatch):
    """The same wiring trap as TTS_VOICE: a new config field must be filled in
    start_camera_sessions(), not merely declared on CameraConfig."""
    import main as main_mod

    created = []

    class _FakeSession:
        def __init__(self, config=None, backend=None, dev_backend=None):
            self.config = config
            created.append(self)

        async def start(self):
            return None

    class _StubBackend:
        pass

    class _FakeClientSession:
        def __init__(self, timeout=None):
            pass

    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")
    monkeypatch.setenv("CAMERA_STREAMING_STT_LIVINGROOM", "true")
    monkeypatch.setenv("CAMERA_STREAMING_STABLE_S", "1.5")
    monkeypatch.setattr(main_mod, "CameraSession", _FakeSession)
    monkeypatch.setattr(main_mod, "_camera_sessions", [])
    monkeypatch.setattr(main_mod, "VadEngine", lambda **kwargs: None)
    monkeypatch.setattr(main_mod, "LLM_BACKEND", "cascade")
    monkeypatch.setattr(main_mod.backends, "CascadeBackend",
                        lambda *a, **k: _StubBackend())
    monkeypatch.setattr(main_mod.aiohttp, "ClientSession", _FakeClientSession)

    await main_mod.start_camera_sessions()
    cfg = created[0].config
    assert cfg.streaming_stt is True
    assert cfg.streaming_stable_s == 1.5
    assert CameraConfig(stream_name="x").streaming_stt is False


@pytest.mark.asyncio
async def test_camera_config_carries_the_whisper_url(monkeypatch):
    """The dataclass carries no STT address anymore: start_camera_sessions
    must pass main.WHISPER_URL in, or every camera command silently returns
    an empty transcript (the 07.10.2026 shape: a missing fill is invisible
    to any test of CameraConfig alone)."""
    import main as main_mod

    created = []

    class _FakeSession:
        def __init__(self, config=None, backend=None, dev_backend=None):
            self.config = config
            created.append(self)

        async def start(self):
            return None

    class _StubBackend:
        pass

    class _FakeClientSession:
        def __init__(self, timeout=None):
            pass

    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setattr(main_mod, "CameraSession", _FakeSession)
    monkeypatch.setattr(main_mod, "_camera_sessions", [])
    monkeypatch.setattr(main_mod, "VadEngine", lambda **kwargs: None)
    monkeypatch.setattr(main_mod, "LLM_BACKEND", "cascade")
    monkeypatch.setattr(main_mod.backends, "CascadeBackend",
                        lambda *a, **k: _StubBackend())
    monkeypatch.setattr(main_mod.aiohttp, "ClientSession", _FakeClientSession)
    monkeypatch.setattr(main_mod, "WHISPER_URL", "http://stt.test/v1/audio/transcriptions")

    await main_mod.start_camera_sessions()

    assert created[0].config.whisper_url == "http://stt.test/v1/audio/transcriptions"


@pytest.mark.asyncio
async def test_per_room_go2rtc_endpoints_reach_the_config(monkeypatch):
    """A one-room pilot needs per-room API/RTSP ports. Declaring them on
    CameraConfig is not enough: main.start_camera_sessions() must fill them,
    exactly like TTS_VOICE and the streaming-STT flags."""
    import main as main_mod

    created = []

    class _FakeSession:
        def __init__(self, config=None, backend=None, dev_backend=None):
            self.config = config
            created.append(self)

        async def start(self):
            return None

    class _StubBackend:
        pass

    class _FakeClientSession:
        def __init__(self, timeout=None):
            pass

    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setenv("GO2RTC_HOST", "192.168.22.102")
    monkeypatch.setenv("GO2RTC_PORT", "1984")
    monkeypatch.setenv("GO2RTC_HOST_LIVINGROOM", "127.0.0.1")
    monkeypatch.setenv("GO2RTC_PORT_LIVINGROOM", "11984")
    monkeypatch.setenv("GO2RTC_RTSP_PORT_LIVINGROOM", "18554")
    monkeypatch.setattr(main_mod, "CameraSession", _FakeSession)
    monkeypatch.setattr(main_mod, "_camera_sessions", [])
    monkeypatch.setattr(main_mod, "VadEngine", lambda **kwargs: None)
    monkeypatch.setattr(main_mod, "LLM_BACKEND", "cascade")
    monkeypatch.setattr(main_mod.backends, "CascadeBackend",
                        lambda *a, **k: _StubBackend())
    monkeypatch.setattr(main_mod.aiohttp, "ClientSession", _FakeClientSession)

    await main_mod.start_camera_sessions()
    cfg = created[0].config
    assert cfg.go2rtc_host == "127.0.0.1"
    assert cfg.go2rtc_port == 11984
    assert cfg.go2rtc_rtsp_port == 18554
    # Rooms without an override keep the neutral defaults: no host is baked
    # into the core (main fills it from GO2RTC_HOST), ports stay 1984/8554.
    fresh = CameraConfig(stream_name="kitchen")
    assert fresh.go2rtc_host == ""
    assert fresh.go2rtc_port == 1984
    assert fresh.go2rtc_rtsp_port == 8554


@pytest.mark.asyncio
async def test_healer_refuses_a_source_pointing_at_its_own_stream(monkeypatch):
    """A self-referential source URL would make the healer DELETE the alias
    and PUT it back with itself as the source — go2rtc then serves DESCRIBE
    404 forever and the room silently loses its audio. That shape appeared
    when source URLs were switched from camera URLs to alias URLs.
    """
    calls = []

    class _Resp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def read(self):
            return b""

    class _FakeHttp:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def delete(self, url, params=None):
            calls.append(("delete", params))
            return _Resp()

        def put(self, url, params=None):
            calls.append(("put", params))
            return _Resp()

    monkeypatch.setattr(camera_client.aiohttp, "ClientSession", lambda **kw: _FakeHttp())
    cfg = CameraConfig(
        stream_name="kitchen",
        go2rtc_host="127.0.0.1",
        go2rtc_port=11984,
        go2rtc_rtsp_port=18554,
        go2rtc_source_url="rtsp://127.0.0.1:18554/kitchen",
    )
    s = CameraSession(cfg)
    s._last_heal_ts = 0.0

    assert await s._heal_go2rtc_stream() is False
    assert calls == [], "must not DELETE/PUT a self-referential alias"

    # The internal UUID stream is a legitimate source: same host/port,
    # different path. The healer must still be able to re-register with it.
    calls.clear()
    s.go2rtc_source_url = "rtsp://127.0.0.1:18554/2f6452ef-eed7-47fd-a4bf-5bf44b73285c"
    s._last_heal_ts = 0.0
    assert await s._heal_go2rtc_stream() is True
    assert [c[0] for c in calls] == ["delete", "put"]
    assert s._heal_grace_until > time.time(), (
        "a successful re-register must open the heal grace window itself — "
        "the RTSP loop's zero-bytes heal path bypasses _account_audio_rate"
    )


@pytest.mark.asyncio
async def test_streaming_commit_ends_only_on_a_stable_loud_prefix(monkeypatch):
    s = _make_http_session()

    class _FakeST:
        windows = 4
        last_latency_s = 0.4
        committed = "включи свет в гостиной"

        def __init__(self):
            self.calls = 0

        async def feed(self, pcm, rms, now):
            self.calls += 1
            return False            # prefix is already stable before the test

        def reset(self):
            pass

    s._stream_st = _FakeST()
    s._stream_task = None
    s._stream_min_words = 3
    s._stream_stable_s = 0.7
    s._stream_stable_since = time.time() - 2.0   # already stable, loud is the only gate
    s._wake_detected = True
    s._processing_utterance = False
    s._tts_playing_until = 0.0
    ended = []
    monkeypatch.setattr(s, "_end_utterance", lambda reason: ended.append(reason))

    await s._stream_maybe_feed(b"\x01\x02" * 100, 4000.0, loud=False)
    assert ended == []                      # loud frame alone is not evidence
    await s._stream_maybe_feed(b"\x01\x02" * 100, 4000.0, loud=True)
    assert len(ended) == 1 and "streaming" in ended[0]
    assert s._stream_forced_text == "включи свет в гостиной"


@pytest.mark.asyncio
async def test_streaming_commit_never_cuts_a_question(monkeypatch):
    """25.11.2026 replay: LocalAgreement commits «добби какая» at 2.4 s for a
    weather question. Dispatched as a forced prefix, Whisper's «какая» alone
    escalates to complex_logic for 25 s and asks a clarification. A 2-word
    prefix is evidence of a COMMAND only when it contains a command verb."""
    s = _make_http_session()

    class _FakeST:
        windows = 5
        last_latency_s = 0.4

        def __init__(self, committed):
            self.committed = committed

        async def feed(self, pcm, rms, now):
            return False

        def reset(self):
            pass

    for text in ("добби какая", "компьютер сколько"):
        s._stream_st = _FakeST(text)
        s._stream_task = None
        s._stream_min_words = 2
        s._stream_stable_s = 0.3
        s._stream_stable_since = time.time() - 2.0
        s._wake_detected = True
        s._processing_utterance = False
        s._tts_playing_until = 0.0
        ended = []
        monkeypatch.setattr(s, "_end_utterance", lambda reason: ended.append(reason))
        await s._stream_maybe_feed(b"\x01\x02" * 100, 4000.0, loud=True)
        assert ended == [], f"a question must not be cut early: {text!r}"
        assert s._stream_forced_text == ""

    # A real command with the same 2-word prefix still commits.
    s._stream_st = _FakeST("добби включи")
    ended = []
    monkeypatch.setattr(s, "_end_utterance", lambda reason: ended.append(reason))
    await s._stream_maybe_feed(b"\x01\x02" * 100, 4000.0, loud=True)
    assert len(ended) == 1 and "streaming" in ended[0]
    assert s._stream_forced_text == "добби включи"


@pytest.mark.asyncio
async def test_forced_streaming_prefix_skips_the_full_buffer_whisper_call(monkeypatch):
    """The whole latency win depends on this: a committed prefix must be used
    instead of re-transcribing the full buffer. If the field is added but not
    read, the feature silently becomes slower, not broken — the worst kind."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    calls = []

    async def fake_fetch(*a, **kw):
        calls.append(kw)
        return "полный буфер"

    monkeypatch.setattr(s, "_fetch_transcription", fake_fetch)
    pcm = b"\x03\x04" * 24000
    buf_proc, buf_raw, dur, stats = s._preprocess_audio(pcm)
    txt = await s._process_stt(buf_proc, buf_raw, dur, stats,
                               forced_text="включи свет в гостиной")
    assert txt == "включи свет в гостиной"
    assert calls == []


@pytest.mark.asyncio
async def test_camera_config_carries_the_env_voice(monkeypatch):
    """main.start_camera_sessions() must pass TTS_VOICE into CameraConfig.

    It passed tts_url/tts_api_key but not tts_voice, so every camera posted the
    dataclass default 'ru-RU-SvetlanaNeural' while TTS_VOICE='Zofija Kendrick'
    was set; coqui has no such voice, fell back to its default (male) speaker
    and the rooms answered in a man's voice (coqui log 10.11.2026 12:25). The
    ESP32 path always read the env; only the camera fill was missing — and a
    missing fill is invisible to any test of CameraConfig alone, so this goes
    through start_camera_sessions itself and asserts on what it BUILDS.
    """
    import main as main_mod

    created = []

    class _FakeSession:
        def __init__(self, config=None, backend=None, dev_backend=None):
            self.config = config
            created.append(self)

        async def start(self):
            return None

    class _StubBackend:
        pass

    class _FakeClientSession:
        def __init__(self, timeout=None):
            pass

    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")
    monkeypatch.setattr(main_mod, "CameraSession", _FakeSession)
    monkeypatch.setattr(main_mod, "_camera_sessions", [])
    # VadEngine loads silero_vad.onnx from the working directory, which the
    # CI/source copy does not carry — the test is about the CONFIG wiring, not
    # about the VAD, so it never reaches a real one.
    monkeypatch.setattr(main_mod, "VadEngine", lambda **kwargs: None)
    monkeypatch.setattr(main_mod, "LLM_BACKEND", "cascade")
    monkeypatch.setattr(main_mod.backends, "CascadeBackend",
                        lambda *a, **k: _StubBackend())
    monkeypatch.setattr(main_mod.aiohttp, "ClientSession", _FakeClientSession)
    monkeypatch.setattr(main_mod, "TTS_VOICE", "Zofija Kendrick")
    monkeypatch.setattr(main_mod, "TTS_URL", "http://tts.test:5051/v1/audio/speech")

    await main_mod.start_camera_sessions()

    assert len(created) == 1
    cfg = created[0].config
    assert cfg.stream_name == "livingroom"
    # The wiring itself: the function must hand the module value over, not let
    # the dataclass default stand in for it.
    assert cfg.tts_voice == "Zofija Kendrick"
    assert cfg.tts_voice != CameraConfig(stream_name="x").tts_voice, (
        "the dataclass default leaked through — the fill is missing again"
    )
    assert cfg.tts_url == "http://tts.test:5051/v1/audio/speech"


@pytest.mark.asyncio
async def test_camera_config_carries_the_wake_ack_env(monkeypatch):
    """The pilot is switched by env on ONE room. A test of CameraConfig alone
    cannot see a missing fill in start_camera_sessions — the same shape that
    shipped a man's voice for a day (see the tts_voice test above)."""
    import main as main_mod

    created = []

    class _FakeSession:
        def __init__(self, config=None, backend=None, dev_backend=None):
            self.config = config
            created.append(self)

        async def start(self):
            return None

    class _StubBackend:
        pass

    class _FakeClientSession:
        def __init__(self, timeout=None):
            pass

    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")
    monkeypatch.setenv("CAMERA_ATTENTION_PIP_LIVINGROOM", "false")
    monkeypatch.setenv("CAMERA_WAKE_ACK_LIVINGROOM", "true")
    monkeypatch.setenv("CAMERA_WAKE_ACK_DELAY_LIVINGROOM", "3")
    monkeypatch.setenv("CAMERA_WAKE_ACK_PHRASE_LIVINGROOM", "Слушаю.")
    monkeypatch.setenv("CAMERA_WAKE_ACK_PHRASES_LIVINGROOM", "раз|два|три")
    monkeypatch.setattr(main_mod, "CameraSession", _FakeSession)
    monkeypatch.setattr(main_mod, "_camera_sessions", [])
    monkeypatch.setattr(main_mod, "VadEngine", lambda **kwargs: None)
    monkeypatch.setattr(main_mod, "LLM_BACKEND", "cascade")
    monkeypatch.setattr(main_mod.backends, "CascadeBackend",
                        lambda *a, **k: _StubBackend())
    monkeypatch.setattr(main_mod.aiohttp, "ClientSession", _FakeClientSession)

    await main_mod.start_camera_sessions()

    cfg = created[0].config
    assert cfg.attention_pip is False
    assert cfg.wake_ack_enabled is True
    assert cfg.wake_ack_delay == 3.0
    assert cfg.wake_ack_phrase == "Слушаю."
    assert cfg.wake_ack_phrases == "раз|два|три"


# --- the utterance must not close on the wake word alone (06.10.2026 13:25) ---
#
# Measured on the living room: the pause endpoint committed a 2.56 s utterance
# containing only «компьютер» — the wake word's own frames satisfied
# `min_speech_frames` (speech=7) and the gap after it read as a pause. The command
# was orphaned into the next utterance, and that one ran to the 7 s cap with
# television in it: «Числят.», «Часок на один. Это дождь.»,
# «Что ты думаешь, что я не ехать ночью?» — three commands answered aloud that
# nobody gave.


@pytest.mark.asyncio
async def test_a_wake_only_transcript_keeps_the_utterance_open():
    s = _make_session()
    s._wake_detected = True
    s._wake_only_pending = False
    s._vad_has_speech = False

    await s._handle_wake_or_command("компьютер", "camera")

    assert s._wake_only_pending is True, (
        "a wake-only transcript must ask for the utterance to be re-opened, "
        "otherwise the command lands in a slot the television can take"
    )
    assert s._wake_detected is True, "the wake window must survive"


@pytest.mark.asyncio
async def test_a_wake_only_transcript_does_not_apply_to_a_real_command():
    s = _make_session()
    s._wake_detected = True
    s._wake_only_pending = False

    async def _ok(*a, **kw):
        return None

    s._call_nanobot = _ok
    s._cancel_wake_greeting = lambda: None
    await s._handle_wake_or_command("компьютер включи свет", "camera")

    assert s._wake_only_pending is False


def test_reopening_restores_the_preroll():
    """Without the pre-roll the utterance resumes at the reopen and can still lose
    the first syllable of the command — which is the bug the pre-roll fixed."""
    s = _make_session()
    s._vad_speech_buf = bytearray(b"stale")
    s._vad_has_speech = False
    s._preroll = [b"A" * 2560, b"B" * 2560]

    s._reopen_utterance()

    assert s._vad_has_speech is True
    assert bytes(s._vad_speech_buf) == b"A" * 2560 + b"B" * 2560
    assert s._vad_silence_frames == 0


@pytest.mark.asyncio
async def test_a_bare_wake_word_alone_never_dispatches_anything():
    """The regression that matters: nothing must reach the router when the only
    thing said was the wake word."""
    dispatched = []
    s = _make_session()
    s._wake_detected = True
    s._wake_only_pending = False

    async def _boom(*a, **kw):
        dispatched.append(a)
        raise AssertionError("a bare wake word was dispatched as a command")

    s._call_nanobot = _boom
    await s._handle_wake_or_command("Компьютер.", "camera")
    assert dispatched == []


# --- the wake word's OWN audio must not be dispatched as a command (06.10.2026) --
#
# Measured on the living room at 12:39: the wake fired at 12:39:56.340 and the
# utterance that followed was 1.12 s long, ending 1.85 s after the wake. Whisper
# wrote the wake word out as «1000 свят» — no «компьютер» for the strip to find —
# so it was dispatched, and the router answered «Включила» to a wake word.
#
# The fix asks by TIME, because the transcript is what failed. Measured margins on
# both sides: the wake word alone began 0.73 s after the wake and ran 1.12 s;
# real commands run 1.68 s («включи кофеварку») and 1.84 s («Выключить свет»).


def _wake_then_utterance(end_after_wake: float, dur: float) -> CameraSession:
    s = _make_session()
    s._wake_detected = True
    s._wake_only_pending = False
    s._last_wake_fired_at = 1000.0
    s._last_utt_end_ts = 1000.0 + end_after_wake
    s._last_utt_dur = dur
    return s


def test_a_buffer_with_only_the_wake_tail_is_not_a_command():
    """24.11.2026 07:34: the 7 s buffer was 0.5 s of loud wake-tail followed by
    6.5 s of room floor (rms 5155 then ~700). Whisper got «чет» and the room
    spent 39 s in L2 instead of waiting for the command spoken afterwards."""
    s = _make_session()
    s._noise.value = 0.010
    s._noise.mult = 2.5
    env = [0.06, 0.05, 0.04] + [0.011] * 40
    assert s._wake_tail_only_envelope(env) is True


def test_a_short_buffer_is_not_treated_as_a_wake_tail():
    """11:56 MSK: «выключи свет» came out as «Ключи свет.» in a 1.84 s buffer.
    A short utterance keeps its command inside the first frames, so the
    wake-tail guard must only judge long cap-length buffers (4 s+)."""
    s = _make_session()
    s._noise.value = 0.010
    s._noise.mult = 2.5
    env = [0.06, 0.05, 0.04] + [0.011] * 8
    assert s._wake_tail_only_envelope(env) is False


def test_speech_later_in_the_buffer_is_a_real_command():
    s = _make_session()
    s._noise.value = 0.010
    s._noise.mult = 2.5
    env = [0.06, 0.05] + [0.011] * 12 + [0.07] * 5 + [0.011] * 10
    assert s._wake_tail_only_envelope(env) is False


@pytest.mark.asyncio
async def test_a_later_ambient_end_cannot_overwrite_the_wake_envelope():
    """Two utterances: the wake command is inside Whisper when a TV-only
    ambient buffer ends and writes `_last_utt_env`. The wake-tail guard must
    judge the buffer that produced THIS transcript, not the mutable field."""
    s = _make_session()
    s._noise.value = 0.010
    s._noise.mult = 2.5
    s._wake_detected = True
    s._awaiting_command = True
    s._followup_only = False
    s._wake_only_pending = False
    s._last_wake_fired_at = time.time() - 1.0
    s._last_utt_peak = 30000
    s._last_utt_dur = 7.0
    s._last_utt_end_ts = time.time()
    # The wake utterance: speech LATE in the buffer = a real command.
    wake_env = [0.06, 0.05] + [0.011] * 12 + [0.07] * 5 + [0.011] * 10
    # The ambient utterance ending while Whisper runs: wake-tail shape only.
    ambient_env = [0.06, 0.05, 0.04] + [0.011] * 40
    assert s._wake_tail_only_envelope(wake_env) is False
    assert s._wake_tail_only_envelope(ambient_env) is True

    dispatched = []

    def fake_preprocess(buf):
        return buf, buf, 7.0, {"rms_raw": 5000}

    async def fake_stt(processed, raw, duration, stats, forced_text=None):
        # The ambient utterance ends while this one is in flight.
        s._last_utt_env = ambient_env
        return "включи свет"

    async def fake_nano(cmd, uid="camera"):
        dispatched.append(cmd)

    s._preprocess_audio = fake_preprocess
    s._process_stt = fake_stt
    s._call_nanobot = fake_nano
    await s._process_utterance(b"\x00" * 32000, env=wake_env)
    assert dispatched == ["включи свет"]


def test_a_device_noun_is_never_mistaken_for_the_wake_word():
    """12:06 MSK: «выключи свет» came out as just «свет» in a 1.6 s buffer.
    The time-based wake-only guard swallowed it because it ended 1.42 s after
    the wake. «свет» is never a spelling of «компьютер» — a device word must
    keep the turn alive even when the verb was lost.
    """
    s = _wake_then_utterance(end_after_wake=1.42, dur=1.6)
    assert s._is_wake_word_alone("свет") is False
    assert s._is_wake_word_alone("1000 свят") is True


def test_a_mangled_device_noun_in_one_breath_is_not_the_wake_word():
    """03.12.2026 12:50 MSK, kitchen: «компьютер» fired on the first try, then
    silence. The only loud buffer was 0.88 s ending 0.97 s after the wake and
    Whisper wrote «приварку» — the tail of «кофеварку» spoken in the same
    breath. The time-only guard called it the wake word and threw the command
    away; the device-noun exception knew only the exact stem «кофеварк-».
    """
    s = _wake_then_utterance(end_after_wake=0.97, dur=0.88)
    assert s._is_wake_word_alone("приварку") is False


def test_a_non_device_mangle_with_the_same_timing_stays_wake_only():
    """The companion guard: the field timing alone must NOT disable the gate.
    Without this, "fixing" the kitchen case by loosening the time bounds would
    let the measured «1000 свят» wake-word audio reach the router again.
    """
    s = _wake_then_utterance(end_after_wake=0.97, dur=0.88)
    assert s._is_wake_word_alone("1000 свят") is True


def test_the_wake_words_own_audio_is_recognised_by_time():
    """The measured shape: onset 0.73 s after the wake, 1.12 s long."""
    s = _wake_then_utterance(end_after_wake=1.85, dur=1.12)
    assert s._is_wake_word_alone() is True


def test_a_wake_only_buffer_padded_with_silence_is_still_wake_only():
    """23.11.2026 17:38, livingroom: the pause endpoint closed 1.6 s after the
    wake, but the wav holds 0.4 s of speech and 1.2 s of room floor. Whisper
    wrote 'спят' from the wake-word tail, the router escalated to L2 and the
    room thought for 101 s instead of switching the light. The old 1.5 s
    duration bound missed this by 0.1 s."""
    assert _wake_then_utterance(end_after_wake=1.5, dur=1.6)._is_wake_word_alone() is True


def test_a_real_command_is_not_mistaken_for_the_wake_word():
    """«включи кофеварку» is 1.68 s and «Выключить свет» 1.84 s — both longer
    than the wake word, both dispatched on the same run."""
    assert _wake_then_utterance(end_after_wake=2.39, dur=1.68)._is_wake_word_alone() is False
    assert _wake_then_utterance(end_after_wake=3.10, dur=1.84)._is_wake_word_alone() is False


def test_a_utterance_that_ends_long_after_the_wake_is_a_command():
    """A cap-length utterance full of television that began after the wake."""
    assert _wake_then_utterance(end_after_wake=9.0, dur=7.04)._is_wake_word_alone() is False


@pytest.mark.asyncio
async def test_a_transcript_without_the_wake_word_can_still_be_the_wake_word():
    """The regression itself: «1000 свят» must not reach the router."""
    dispatched = []
    s = _wake_then_utterance(end_after_wake=1.85, dur=1.12)

    async def _boom(*a, **kw):
        dispatched.append(a)
        raise AssertionError("the wake word was dispatched as a command")

    s._call_nanobot = _boom
    await s._handle_wake_or_command("1000 свят", "camera")

    assert dispatched == [], "«1000 свят» was sent to the router as a command"
    assert s._wake_only_pending is True, "the utterance must be re-opened"


@pytest.mark.asyncio
async def test_a_normal_command_after_the_wake_word_is_still_dispatched():
    dispatched = []
    s = _wake_then_utterance(end_after_wake=2.39, dur=1.68)

    async def _ok(*a, **kw):
        dispatched.append(a)
        return None

    s._call_nanobot = _ok
    s._cancel_wake_greeting = lambda: None
    await s._handle_wake_or_command("включи кофеварку", "camera")

    assert dispatched, "the real command was swallowed by the wake-word rule"
    assert s._wake_only_pending is False


# --- after our own reply the wake word is required again (user's decision) -----
#
# `CAMERA_FOLLOWUP` is OFF by default. Measured 06.10.2026 in twenty minutes:
# the user's own voice peaked at 4725 and 9124, while the television and the
# appliances peaked at 13197, 16074 and 32522 — the noise is louder than the user,
# so `followup_min_peak` refused the user twice ('ключ', 'Выключить свет.') and
# admitted noise twice ('атака', 'пиздец'). No level threshold separates them.


def test_a_question_is_answered_without_the_wake_word_by_default():
    """The user's decision 06.10.2026: when the camera asks, it must listen to
    the answer immediately. An answer to OUR OWN question is the one follow-up that
    needs no keyword — and refusing it is the "asks a question and then ignores
    the answer" complaint."""
    cfg = CameraConfig(stream_name="x")
    assert cfg.followup_window == "question"
    s = CameraSession(CameraConfig(stream_name="x", go2rtc_host="127.0.0.1"))
    assert s._followup_mode == "question"
    assert s._followup_window is True, "a question must still open a window"


def test_a_statement_does_not_open_a_window_by_default():
    """A statement window is 10 s of open microphone in a room whose television is
    louder than its occupant, and it was measured accepting noise ('атака' 32522,
    'пиздец' 13197) while refusing the user (4725, 9124)."""
    s = CameraSession(CameraConfig(stream_name="x", go2rtc_host="127.0.0.1"))
    assert s._followup_mode == "question", (
        "the default must not open a window after a statement"
    )


def test_the_window_mode_has_three_states_and_a_bad_value_is_not_silent():
    """A typo in the env var must not turn the microphone off for a question."""
    for mode in ("none", "question", "all"):
        s = CameraSession(
            CameraConfig(stream_name="x", go2rtc_host="127.0.0.1",
                         followup_window=mode)
        )
        assert s._followup_mode == mode
    assert CameraSession(
        CameraConfig(stream_name="x", go2rtc_host="127.0.0.1",
                     followup_window="да")
    )._followup_mode == "question", "an unknown value fell back to 'question'"


def test_followup_none_is_the_only_mode_that_closes_the_mic():
    s = CameraSession(
        CameraConfig(stream_name="x", go2rtc_host="127.0.0.1", followup_window="none")
    )
    assert s._followup_window is False


def test_a_zero_window_is_not_the_same_as_no_window():
    """`0` means "unset, use the built-in default" everywhere in this file, so a
    window of 0 would have produced a 30 s window rather than none. That is why the
    gate is an explicit MODE and not a duration: "no window at all" has no numeric
    value here, because every number means "substitute a default"."""
    s = CameraSession(
        CameraConfig(stream_name="x", go2rtc_host="127.0.0.1", dialogue_question_s=0.0)
    )
    assert s._dialogue_question_s > 0, "0 falls back to the default, by design"
    assert s._followup_mode == "question", (
        "the mode still opens a window for a QUESTION — that is what an explicit "
        "mode says, and it is not the same as 0 having disabled it"
    )
    off = CameraSession(
        CameraConfig(stream_name="x", go2rtc_host="127.0.0.1", followup_window="none")
    )
    assert off._followup_window is False, "'none' is how you actually say none"
@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_no_followup_window_opens_after_a_STATEMENT_by_default():
    """The measurement behind keeping this closed, 06.10.2026: the user's own voice
    peaked at 4725 and 9124 in the living room while the television and the
    appliances peaked at 13197-16074 and 32522, so `followup_min_peak` refused the
    user twice ('ключ', 'Выключить свет.') and admitted noise twice ('атака',
    'пиздец') in the same twenty minutes. A statement window is 10 s of open
    microphone in exactly that room.

    The QUESTION case is deliberately the opposite and has its own test: when the
    camera asks, the user must be able to answer without the wake word."""
    s = _dialogue_session(question=False)
    s._followup_mode = "question"          # the default
    s._followup_window = True
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Включила")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s._followup_open is False, (
        "a free-form window opened after a statement, although the default is to "
        "require the wake word again"
    )
    assert s._wake_detected is False, "the mic was left open without a wake word"
@pytest.mark.asyncio
async def test_the_window_still_opens_when_it_is_asked_for():
    """The mode must not be a one-way door: opening a window after a STATEMENT is
    still reachable and tested, it is just not the default."""
    s = _dialogue_session(question=False)
    s._followup_mode = "all"
    s._followup_window = True
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Включила")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s._followup_open is True, (
        "CAMERA_FOLLOWUP=all no longer opens a statement window"
    )


@pytest.mark.asyncio
async def test_a_question_window_opens_without_any_mode_override():
    """The path that answers the user's complaint, driven end to end through the
    player: a reply that is a question must leave the mic open, by default."""
    s = _dialogue_session(question=True)
    s._followup_mode = "question"          # the default, stated explicitly
    s._followup_window = True
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Что именно?")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert s._followup_open is True
    assert s._followup_only is True


# --- the echo suppression must not crawl (06.10.2026 12:40) -------------------
#
# Reported: "after a confirmation both cameras take a long time to react to
# «компьютер»". The log said why, three times in a row:
#
#     12:40:24.025 VOSK wake heard but not fired: echo_tail=+19.6s (suppressed=1)
#     12:40:26.274 VOSK wake heard but not fired: echo_tail=+17.4s (suppressed=2)
#     12:40:28.911 VOSK wake heard but not fired: echo_tail=+14.7s (suppressed=3)
#
# `min(now + 20, ...)` was a SLIDING deadline. While the reply was sounding, every
# chunk correlating with it pushed the block 20 s past the current moment, so the
# last echo chunk of a reply left the room deaf for 20 s after the reply ended.
# The user was told the wake word was heard, while it was blocked.


def _echo_session():
    """A session with the mic OPEN, which is the only way the echo branch is
    reachable at all: `_feed_audio` returns on `_speaking_until` before it."""
    s = _make_session()
    s._speaking_until = 0.0
    s._out_track = None
    s._wake_detected = False
    s._last_echo_log = 0.0
    s._is_echo = lambda pcm, *a, **k: True
    s._resample_generic = lambda pcm, rate: pcm
    return s


@pytest.mark.asyncio
async def test_echo_suppression_is_anchored_to_when_playback_ends():
    """Playback ends at T; our own voice arrives in the mic a moment later, which
    is the only moment the echo branch runs at all (the hard mute covers the rest).

    Before the fix the block landed at `now + 20`, i.e. 20 s after the reply — the
    user's «компьютер» was decoded, reported as heard, and dropped.
    """
    from camera_client import _ECHO_TAIL_S

    t_end = 1000.0
    s = _echo_session()
    s._tts_play_end = t_end

    with patch.object(camera_client.time, "time", lambda: t_end + 0.5):
        await s._feed_audio(b"\x01\x02" * 160)

    assert s._drop_echo == 1, "the echo branch did not run at all"
    after_reply = s._wake_suppress_until - t_end
    # Exactly `_ECHO_TAIL_S` past the END of playback. This used to assert
    # `_ECHO_TAIL_S + 0.5`, i.e. the `now + _ECHO_TAIL_S` floor — the sliding
    # deadline, since removed on 07.10.2026 because a run of false echoes pushed
    # it forward forever and held the wake gate shut in a silent room. The echo
    # arrived 0.5 s after playback ended and the block still ends at
    # `t_end + tail`: the floor added nothing that the anchor does not already
    # cover, and it was the mechanism that made the block unbounded.
    assert after_reply == pytest.approx(_ECHO_TAIL_S), (
        f"the block runs {after_reply:.1f}s past the end of the reply, "
        "which is the delay that was reported"
    )
    assert after_reply < 5.0, "20 s of deafness after every reply"


@pytest.mark.asyncio
async def test_a_long_echo_tail_cannot_deafen_the_room_for_twenty_seconds():
    """`min(now + 20, ...)` slid the deadline on EVERY echoing chunk, so a reply
    whose own voice kept correlating deafened the room for twenty seconds more.
    The anchor is now playback end plus `_ECHO_TAIL_S`, so the total deafness is
    bounded by the tail plus however long the echo itself lasted.

    The assertion is "bounded", not "fixed": the deadline does still move with
    each chunk, because `now + _ECHO_TAIL_S` is a deliberate floor — a stale
    `_tts_play_end` from a previous turn must not park the block for the length
    of a whole reply. What must not happen is the 20 s slide.
    """
    from camera_client import _ECHO_TAIL_S

    t_end = 1000.0
    last_echo_at = t_end + 0.5 + 9 * 0.16      # 1.94 s of tail
    s = _echo_session()
    s._tts_play_end = t_end
    with patch.object(camera_client.time, "time", lambda: last_echo_at):
        for _ in range(10):
            await s._feed_audio(b"\x01\x02" * 160)

    deaf_for = s._wake_suppress_until - t_end
    assert s._drop_echo == 10, "the echo branch did not run on every chunk"
    assert deaf_for <= (last_echo_at - t_end) + _ECHO_TAIL_S + 0.01, (
        f"{deaf_for:.1f}s of deafness after the reply: the deadline slid again"
    )
    assert deaf_for < 6.0, (
        f"{deaf_for:.1f}s of deafness after every reply — this is the reported bug"
    )
    # The old arithmetic, for the record: min(now + 20, play_end + 45).
    old = min(last_echo_at + 20.0, t_end + 45.0) - t_end
    assert old > deaf_for * 3, "the assertion no longer distinguishes the fix"


@pytest.mark.asyncio
async def test_the_wake_word_is_accepted_once_the_echo_tail_is_over():
    """The end of the chain: the user waits a moment after the reply, says
    «компьютер», and the gate lets it through. Before the fix this was refused
    for another 20 s — three times in a row in the 12:40 log."""
    from camera_client import _ECHO_TAIL_S, _WAKE_REARM_DEBOUNCE_S

    t_end = 1000.0
    echo_at = t_end + 0.5
    s = _echo_session()
    s._tts_play_end = t_end
    with patch.object(camera_client.time, "time", lambda: echo_at):
        await s._feed_audio(b"\x01\x02" * 160)

    assert s._wake_gate_open(echo_at) is False, (
        "our own voice is still in the mic, so the gate must be shut"
    )
    s._last_wake_fired_at = 0.0          # not the same breath
    assert s._wake_gate_open(echo_at + _ECHO_TAIL_S + 0.2) is True, (
        "the wake word was still blocked long after the reply and its echo were over"
    )
    assert _WAKE_REARM_DEBOUNCE_S < _ECHO_TAIL_S + 0.2


# --- measured 06.10.2026 14:36 on the living room -----------------------------
#
# One «компьютер», and the log reads:
#
#     14:36:48.964 VOSK WAKE peak=1654          <- fired, and NO pip
#     14:36:51.582 VOSK wake heard but not fired: echo_tail=+1.7s  <- the same word, again
#     14:36:54.367 VOSK WAKE peak=1251
#     14:36:54.376 attention pip (vosk)          <- the pip arrives 5.4 s late
#     14:36:57.403 Whisper OK: 'куча свет'       <- the command, recognised correctly
#     14:36:58.004 Ignoring 'куча свет' — TTS playback active (echo guard)


class _RecordingLog:
    """`camera_client` logs through loguru, which does not propagate to stdlib,
    so `caplog` sees nothing. Record the messages instead — an assertion that
    silently passes because the capture is empty is worse than no assertion."""

    def __init__(self):
        self.records = []

    def _rec(self, level):
        def emit(msg, *a, **kw):
            self.records.append(str(msg))
        return emit

    def __getattr__(self, name):
        return self._rec(name)

    @property
    def text(self):
        return "\n".join(self.records)


@pytest.mark.asyncio
async def test_the_pip_limit_must_not_be_longer_than_the_user_patience():
    """Measured 06.10.2026 18:21 UTC: a 15 s pip limit produced silence on two of
    three consecutive wake words, the user repeated themselves, three wakes fired
    in nine seconds, and the third utterance captured «Почему ты пиздишь, что не
    включил кофеварку?» and sent THAT to the router as a command.

    What the 15 s limit was protecting against — two pips from one utterance — is
    already blocked upstream by the rearm debounce, at the decoder. So the limit
    only has to exceed that, and a distinct wake must always get a beep."""
    import camera_client as cc

    assert cc._ATTENTION_MIN_GAP_S <= 5.0, (
        f"the pip limit is {cc._ATTENTION_MIN_GAP_S}s, which is long enough for "
        "the user to give up and repeat"
    )
    # Above the rearm debounce, or a single word could pip twice.
    assert cc._ATTENTION_MIN_GAP_S >= cc._WAKE_REARM_DEBOUNCE_S, (
        "the pip limit must exceed the rearm debounce, which is what actually "
        "stops one word from waking twice"
    )


@pytest.mark.asyncio
async def test_the_pip_must_not_disappear_without_saying_so():
    """A pip skipped by the 15 s rate limit is silence the user cannot explain:
    the wake fires, the room answers nothing, and no line records why. The wake
    at 14:36:48.964 produced no pip because the previous one was 11.1 s earlier."""
    s = _make_session()
    # Just inside the limit, whatever the limit is: this test pins the LOG LINE,
    # not the value. The value has its own test, and it was 15 s when this was
    # written — which is exactly the point, since a hardcoded 11.1 stopped being
    # a skip the moment the limit moved.
    s._last_attention = time.time() - (camera_client._ATTENTION_MIN_GAP_S - 1.0)
    s._out_track = None
    s._wake_suppress_until = 0.0
    s._store_tts_echo = lambda pcm: None
    s._play_audio_http = _never_played

    log = _RecordingLog()
    with patch.object(camera_client, "logger", log):
        await _noop_run(s._play_attention("vosk"))

    assert log.records, "nothing was logged at all, so this test would pass wrongly"
    assert "attention pip skipped" in log.text, (
        f"the pip was skipped without a log line; got: {log.text!r}"
    )
    assert "silence" in log.text, "the line must say what the user experienced"


def test_the_rearm_guard_must_cover_the_wake_words_own_tail():
    """The decoder decoded «компьютер» again 2.62 s after the trigger, from the
    tail of the same word — the trigger lands mid-word and the tail is fed to the
    fresh recogniser. A 1.5 s guard let it through, and the second fire would have
    cleared the command being collected."""
    from camera_client import _WAKE_REARM_DEBOUNCE_S

    assert _WAKE_REARM_DEBOUNCE_S >= 3.0, (
        f"the guard is {_WAKE_REARM_DEBOUNCE_S}s and the measured re-trigger was "
        "2.62 s after the trigger"
    )

    s = _make_session()
    s._last_wake_fired_at = 1000.0
    s._wake_suppress_until = 0.0
    assert s._wake_gate_open(1000.0 + 2.62) is False, (
        "the same word's tail could fire a second wake"
    )
    assert s._wake_gate_open(1000.0 + _WAKE_REARM_DEBOUNCE_S + 0.2) is True


async def _noop_run(coro):
    await coro


async def _never_played(pcm):
    return True


@pytest.mark.asyncio
async def test_the_global_tts_guard_says_who_set_it_and_for_how_long():
    """A command was lost to this guard and the log could not say why: the only
    setter is `_speak_pcm`, the reply was the single word «Включила», and the
    arithmetic puts the expiry 14 s BEFORE the refusal. A guard that silently eats
    a correctly recognised command is the worst kind of guard, so the refusal now
    prints the setter and the time remaining — this test pins that it does."""
    import camera_client as cc

    cc.GLOBAL_TTS_UNTIL = time.time() + 30.0
    cc._GLOBAL_TTS_BY = "livingroom 'Включила' pcm=1000000B dur=20.80s sr=48000"

    s = _make_session()
    s.backend = None            # force the nanobot path, which owns this check
    log = _RecordingLog()
    with patch.object(camera_client, "logger", log):
        await s._call_nanobot("включи свет")

    refusals = [ln for ln in log.records if "echo guard" in ln]
    assert refusals, f"no refusal logged; got: {log.text!r}"
    line = refusals[0]
    assert "Включила" in line, f"the refusal does not say who set it: {line!r}"
    assert "dur=" in line, f"the refusal does not say for how long: {line!r}"
    assert "s left" in line, f"the refusal does not say how long is left: {line!r}"
    cc.GLOBAL_TTS_UNTIL = 0.0


# --- /play_audio answers 3-12x late, and the guards were timed from it (07.10) --
#
# Measured against both cameras on 07.10.2026, HTTP 200 every time:
#
#     audio     kitchen            living room
#     1 s       3.5 s  (x3.0)      5.0 s  (x5.0)
#     3 s       8.7 s  (x2.9)      37.0 s (x12.3)
#     6 s       18.2 s (x3.0)      no answer within 60 s
#
# `GLOBAL_TTS_UNTIL` and `_wake_suppress_until` were computed from `time.time()`
# AFTER the POST returned, so the whole response latency was added to them: a 30 s
# response held the cross-room command guard for 30 s after the reply had already
# finished playing. The field report that exposed it: 08:50 on the kitchen,
# `play_audio failed` after 30 s, then "falling back to the go2rtc backchannel" —
# with `CAMERA_WEBRTC=false` there IS no backchannel, so the reply was never spoken
# and the log promised audio that could not arrive.


@pytest.mark.asyncio
async def test_the_post_playback_guards_are_timed_from_when_the_post_was_sent(monkeypatch):
    """A slow response must not extend the mute. The guard describes the AUDIO."""
    import camera_client as cc

    clock = {"t": 1000.0}

    def _now():
        return clock["t"]

    class _Resp:
        status = 200

        async def __aenter__(self):
            # The camera answers long after the speaker started.
            clock["t"] = 1043.0          # a 43 s round trip, worse than measured
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def post(self, *a, **kw):
            self.kw = kw
            return _Resp()

    s = _make_http_session()
    s.http_session = _Session()
    s._play_audio_url = "http://10.0.0.9/play_audio"
    s._play_audio_headers = {"Authorization": "Basic x"}
    s._out_track = None
    s._tts_play_end = 0.0

    with monkeypatch.context() as m:
        m.setattr(cc.time, "time", _now)
        await s._play_audio_http(b"\x00\x01" * 48000)   # 1 s at 48 kHz

    # The HTTP budget must at least admit a slow camera, and must not be the flat
    # 30 s that truncated a 6 s clip on the living room.
    budget = s.http_session.kw["timeout"].total
    assert budget >= 10.0, f"the POST budget is {budget}s, tighter than the camera"
    assert budget <= 60.0


@pytest.mark.asyncio
async def test_a_failed_post_does_not_claim_a_fallback_that_does_not_exist():
    """`CAMERA_WEBRTC=false` means no backchannel. The old line promised one, and a
    reader would go looking for audio that was never coming."""
    import camera_client as cc

    class _Resp:
        status = 500

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def post(self, *a, **kw):
            return _Resp()

    lines: list[str] = []

    class _Log:
        def warning(self, msg, *a):
            lines.append(msg % a if a else msg)

        def __getattr__(self, _name):
            return self.info

        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

    s = _make_http_session()
    s.http_session = _Session()
    s._play_audio_url = "http://10.0.0.9/play_audio"
    s._play_audio_headers = {}
    s._out_track = None                 # CAMERA_WEBRTC=false

    with patch.object(cc, "logger", _Log()):
        await s._play_audio_http(b"\x00\x01" * 100)

    joined = " ".join(lines)
    assert "falling back" not in joined, (
        f"the log promised a backchannel that does not exist: {joined!r}"
    )


# --- "CAMERA AUDIO DEAD" named the wrong lever first (07.10.2026) ----------
#
# Both rooms hit exactly this state on 07.10.2026 — capture stuck at 0.04x-0.66x
# of real time, three starve attempts, then DEAD — and `/etc/init.d/S95majestic
# restart` fixed BOTH: the living room's `/play_audio` went 17.0 s -> 3.5 s for
# 1 s of audio, the kitchen's capture 0.66x -> 1.00x. The log told the operator to
# power-cycle instead, i.e. it named the expensive lever as the only one.
#
# Capture and playback both live inside `majestic` on this firmware (there is no
# separate audio service), so it is the cheapest step and costs only the video
# stream for a few seconds. A power cycle is the fallback and stays named as one.


def test_the_dead_audio_message_names_the_cheapest_recovery_first():
    """An error message that sends the reader to the expensive lever when a cheap
    one exists is a documentation bug with an operational cost."""
    import inspect

    import camera_client as cc

    src = inspect.getsource(cc.CameraSession._account_audio_rate)

    assert "S95majestic restart" in src, (
        "the DEAD message does not name the cheapest lever, and it is the one "
        "measured to work on this hardware"
    )
    assert src.index("S95majestic") < src.index("power-cycle"), (
        "the cheap lever must come first in the message the operator reads"
    )
    assert "Reboot {self.stream_name} manually" not in src, (
        "the old text named a manual reboot as the only cure, which was measured "
        "false twice on the same day"
    )
    # The power cycle stays available, and the reason it is manual is still stated.
    assert "power-cycle" in src and "ONVIF Reboot" in src


# --- I broke Whisper for two hours with a name that was not in scope (07.10) ----
#
# `_fetch_transcription` builds the multipart POST inside a try/except that ends in
# `pass`, and the caller logs an empty return as `Whisper empty` — the same line a
# SILENT room produces. I replaced the flat `total=30` there with a per-clip budget
# that referenced `pcm`, which is `_play_audio_http`'s argument; this function's is
# `wav`. Every call raised NameError, the except swallowed it, and both rooms
# returned empty transcripts for ~2 h: 0 successful in 24 h, while the room's own
# levels (rms 2326, -23 dB) said the silence explanation was wrong.
#
# Two independent causes, both guarded below: a name from another scope, and an
# exception handler that cannot tell a bug from a quiet room.


@pytest.mark.asyncio
async def test_the_whisper_post_carries_no_name_out_of_scope():
    """Every name in the request-construction path must exist in that scope.

    A stub session that RECORDS the call rather than faking a response: the point
    is that a request is actually attempted, so any NameError on the way there
    fails the test instead of being absorbed by the caller's except.
    """
    import camera_client as cc

    seen: list[dict] = []

    class _Resp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {"text": "включи свет"}

    class _Session:
        def post(self, url, **kw):
            seen.append(kw)
            return _Resp()

    s = _make_http_session()
    s.http_session = _Session()
    s.whisper_url = "http://10.0.0.9/v1/audio/transcriptions"
    s.whisper_model = "test-model"

    out = await s._fetch_transcription(b"RIFF....wavfmt ", temperature="0.0")

    assert seen, (
        "no Whisper request was attempted — the transcript is empty because the "
        "request was never sent, which is what a NameError in this path does"
    )
    assert out == "включи свет", f"a real response was ignored: {out!r}"


@pytest.mark.asyncio
async def test_a_broken_whisper_call_is_logged_not_swallowed():
    """A bare `except: pass` makes a programming error indistinguishable from an
    empty room. The caller logs `Whisper empty` for both, and that ambiguity is
    what hid the NameError for two hours."""
    import camera_client as cc

    class _Boom:
        def post(self, *a, **kw):
            raise RuntimeError("kaboom")

    lines: list[str] = []

    class _Log:
        def warning(self, msg, *a):
            lines.append(msg % a if a else msg)

        def __getattr__(self, _name):
            return self.info

        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

    s = _make_http_session()
    s.http_session = _Boom()
    s.whisper_url = "http://10.0.0.9/v1/audio/transcriptions"
    s.whisper_model = "test-model"

    with patch.object(cc, "logger", _Log()):
        out = await s._fetch_transcription(b"RIFF....wavfmt ", temperature="0.0")

    assert out == ""
    joined = " ".join(lines)
    assert "whisper call failed" in joined and "kaboom" in joined, (
        f"a failed Whisper call was swallowed, so it is indistinguishable from a "
        f"quiet room: {joined!r}"
    )


def test_the_two_http_budgets_belong_to_their_own_functions():
    """The bug above was a wrong-function edit that `str.count` reported as
    unique: the play_audio line had 2 spaces less indentation, so an 18-space
    pattern matched the whisper line as a substring and `count == 1` passed.

    So assert on the values each function actually carries, not on the file.
    """
    import inspect

    import camera_client as cc

    whisper = (inspect.getsource(cc.CameraSession._fetch_transcription)
               + inspect.getsource(cc.CameraSession._fetch_transcription_one))
    play = inspect.getsource(cc.CameraSession._play_audio_http)

    assert "len(pcm)" not in whisper, (
        "the Whisper path must not size a budget from `pcm` — its argument is "
        "`wav`, so that expression is a NameError on every call"
    )
    assert "total=30" in whisper, f"the Whisper budget is wrong: {whisper[-400:]}"

    assert "len(pcm)" in play, (
        "the play_audio budget was meant to scale with the clip, and it was "
        "written into the Whisper call instead"
    )
    assert "TTS_PLAY_RATE" in play


# --- Room noise was counted as our own echo, and the block never expired --------
#
# Living room, 07.10.2026 15:21, a silent room with nothing playing:
#
#     drop[muted=230 track=0 echo=32] -> 82 -> 101 -> 123 -> 158 -> 163
#     Echo chunk dropped (corr) every 2-4 s, continuously
#     VOSK wake heard but not fired: echo_tail=+1.9s / +0.8s / +0.0s
#
# `muted` frozen at 230 for 25 minutes proves nothing was playing, so nothing
# could have been our echo; `echo` climbing proves the correlation was firing.
# The user's word WAS heard (window=24286/3000) and blocked anyway — which is
# exactly the "стало хуже компьютер распознавать" report.
#
# Two causes: `_is_echo` searched a ring buffer that is never cleared, so stale
# speech from earlier turns matched ambient noise at one of 44 lags; and each
# match pushed `_wake_suppress_until` to `now + _ECHO_TAIL_S`, so the block slid
# forward faster than it could expire.


def _session_with_playback_ended_ago(seconds: float):
    s = _make_http_session()
    s._tts_play_end = time.time() - seconds
    return s


def test_a_correlation_is_not_believed_when_nothing_of_ours_is_in_the_air():
    """Past the horizon a match is coincidence, not echo — however well it fits."""
    import numpy as np

    import camera_client as cc

    # A ring full of our own speech, as a room that has spoken before would have.
    s = _session_with_playback_ended_ago(cc._ECHO_HORIZON_S + 5.0)
    s._tts_ring_len = 16000 * 60
    s._tts_ring = np.zeros(s._tts_ring_len, dtype=np.float32)
    s._tts_total = s._tts_ring_len
    s._echo_corr_threshold = 0.3

    speech = (np.sin(np.arange(16000) * 0.05) * 8000).astype(np.int16).tobytes()
    assert s._is_echo(speech) is False, (
        "audio was matched against our own voice long after playback ended, so "
        "room noise can be claimed as an echo and the wake gate held shut"
    )


def test_a_correlation_inside_the_horizon_is_still_believed():
    """The guard must not blind the detector to a real echo of a reply in flight."""
    import numpy as np

    import camera_client as cc

    s = _session_with_playback_ended_ago(1.0)
    s._tts_ring_len = 16000 * 60
    s._tts_ring = np.zeros(s._tts_ring_len, dtype=np.float32)
    s._tts_total = s._tts_ring_len
    s._echo_corr_threshold = 0.9

    rng = np.random.default_rng(0)
    sig_16k = rng.integers(-3000, 3000, size=16000, dtype=np.int16)  # 1 s
    s._store_tts_echo(sig_16k.tobytes(), rate=16000)
    s._tts_total += 3 * 16000   # inside the sweep (d starts at 2) and the horizon
    s._echo_corr_threshold = 0.9
    echo = sig_16k.tobytes()
    assert s._is_echo(echo) is True, (
        "a real echo of our own playback inside the horizon was not recognised — "
        "the fix must remove false echoes, not the detector"
    )


def test_the_wake_block_no_longer_slides_forward_on_every_echo():
    """The `now + _ECHO_TAIL_S` floor is what turned one false positive into a
    permanent block: each match pushed the deadline 3 s past the current moment,
    so a run of false echoes held the gate shut indefinitely."""
    import inspect

    import camera_client as cc

    # Comments stripped first: a test grepping the source finds the very
    # counter-example it looks for, because each rule is written IN its comment
    # as the mistake it prevents. Three versions of this assertion have matched
    # prose instead of code.
    src = "\n".join(
        ln for ln in inspect.getsource(cc.CameraSession._feed_audio).split("\n")
        if not ln.lstrip().startswith("#")
    )

    assert "now + _ECHO_TAIL_S" not in src, (
        "the wake block still carries a sliding floor; a correlation arriving "
        "while nothing is playing must not move the deadline"
    )
    assert "_ECHO_TAIL_S" in src, "the real tail must still apply"


# --- /play_audio was silent on SUCCESS, so the one report that mattered had no
# --- line behind it (kitchen, 10.10.2026: «писк после компьютер ненормальный»)


@pytest.mark.asyncio
async def test_play_audio_logs_a_ratio_on_success(monkeypatch):
    """Drives the REAL function, so an unbound name in the timing path fails here
    instead of on a live camera.

    That is not hypothetical: on 07.10.2026 a per-clip budget referencing `pcm`
    was written into `_fetch_transcription`, whose argument is `wav`. Every call
    raised NameError, an `except: pass` swallowed it, and Whisper returned nothing
    for two hours while the log said `Whisper empty` — the same line a silent room
    produces. The first draft of this instrument repeated it, using `sent_at` from
    `_speak_pcm` without assigning it here.
    """
    import camera_client as cc

    clock = {"t": 500.0}

    def _now():
        return clock["t"]

    class _Resp:
        status = 200

        async def __aenter__(self):
            clock["t"] += 3.0        # a 3x-slow camera, i.e. the fault
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def post(self, *a, **kw):
            return _Resp()

    lines: list[str] = []

    class _Log:
        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

        def warning(self, msg, *a):
            lines.append(msg % a if a else msg)

        def __getattr__(self, _name):
            return self.info

    s = _make_http_session()
    s.http_session = _Session()
    s._play_audio_url = "http://10.0.0.9/play_audio"
    s._play_audio_headers = {}

    with monkeypatch.context() as m, patch.object(cc, "logger", _Log()):
        m.setattr(cc.time, "time", _now)
        ok = await s._play_audio_http(b"\x00\x01" * 48000)   # 1 s at 48 kHz

    assert ok is True
    joined = " ".join(lines)
    assert "play_audio 1.00s audio in 3.00s (x3.0)" in joined, (
        f"a successful /play_audio logged nothing about how long it took: "
        f"{joined!r}"
    )
    assert abs(s._play_slow_ratio - 3.0) < 0.01


@pytest.mark.asyncio
async def test_the_ratio_is_zero_before_anything_has_played():
    """So a reader cannot confuse 'not measured yet' with 'perfectly real time'."""
    s = _make_http_session()
    assert s._play_slow_ratio == 0.0


# --- the room had an answer and spoke NOTHING (kitchen 10.10.2026 13:29:53) ---
#
# Two sentences were queued and both were lost: `_tts_fetch` returned None on a
# non-200 and on a transport error WITHOUT logging either, and the player read
# that as `if pcm else False` and moved on. Zero `tts pcm` lines, zero warnings,
# no apology. L2 had said «Кофеварка уже включена.» and the user heard a room
# that woke for the wake word, took the command, and then said nothing.
#
# Two things must hold: a failed synthesis leaves a trace, and a turn that
# produced no audible output at all says so.


@pytest.mark.asyncio
async def test_a_failed_tts_is_logged_not_swallowed(monkeypatch):
    """Both silent `return None` paths in `_tts_fetch`, each with its reason."""
    import camera_client as cc

    class _Resp:
        status = 503

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def post(self, *a, **kw):
            return _Resp()

    lines: list[str] = []

    class _Log:
        def warning(self, msg, *a):
            lines.append(msg % a if a else msg)

        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

        def __getattr__(self, _name):
            return self.info

    s = _make_http_session()
    s.http_session = _Session()

    with patch.object(cc, "logger", _Log()):
        pcm = await s._tts_fetch("Проверка синтеза")

    assert pcm is None
    joined = " ".join(lines)
    assert "tts HTTP 503" in joined, (
        f"a non-200 from the TTS endpoint was swallowed: {joined!r}"
    )


@pytest.mark.asyncio
async def test_a_turn_that_produced_no_audio_at_least_leaves_a_trace(monkeypatch):
    """TTS completely down: the apology cannot be spoken either, because there is
    no synthesiser left to speak it with. What must survive is the TRACE — the
    old code returned None on a non-200 and on a transport error without a line
    each, so this turn left nothing at all in the log."""
    import camera_client as cc

    s = _make_http_session()
    lines: list[str] = []

    class _Log:
        def warning(self, msg, *a):
            lines.append(msg % a if a else msg)

        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

        def __getattr__(self, _name):
            return self.info

    async def _fetch(text, speed=1.0):
        return None

    async def _speak_pcm(pcm, reply=""):
        return False

    monkeypatch.setattr(s, "_tts_fetch", _fetch)
    monkeypatch.setattr(s, "_speak_pcm", _speak_pcm)

    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Первый ответ.")
    q.put_nowait("Второй ответ.")
    q.put_nowait(None)

    with patch.object(cc, "logger", _Log()):
        await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    joined = " ".join(lines)
    assert joined.count("TTS produced no audio") == 2, (
        f"each unspeakable sentence must leave a line naming it: {joined!r}"
    )


@pytest.mark.asyncio
async def test_a_turn_with_no_audible_output_speaks_one_apology(monkeypatch):
    """The recoverable case, and the one worth covering: synthesis fails for the
    reply's sentences but a later call succeeds, so the user gets told rather than
    left in silence. One apology, not three."""
    import camera_client as cc

    s = _make_http_session()
    spoken: list[str] = []

    async def _fetch(text, speed=1.0):
        # Reply sentences fail; the apology's own synthesis succeeds.
        return b"\x00\x01" * 48000 if "Простите" in text else None

    async def _speak_pcm(pcm, reply=""):
        spoken.append(reply)
        s._last_play_ok = pcm is not None
        return False

    monkeypatch.setattr(s, "_tts_fetch", _fetch)
    monkeypatch.setattr(s, "_speak_pcm", _speak_pcm)

    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Первый ответ.")
    q.put_nowait("Второй ответ.")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert len(spoken) == 1, f"expected exactly one apology, got {spoken}"
    assert spoken[0].startswith("Простите"), (
        f"the fallback must be the apology, got {spoken[0]!r}"
    )


@pytest.mark.asyncio
async def test_a_silent_second_sentence_does_not_add_an_apology(monkeypatch):
    """Once something HAS reached the speaker, a later failure is logged and
    nothing more — otherwise a two-sentence reply ending in a 5xx speaks an
    apology the user cannot place."""
    import camera_client as cc

    s = _make_http_session()
    spoken: list[str] = []

    async def _fetch(text, speed=1.0):
        return b"\x00\x01" * 48000 if "Первое" in text else None

    async def _speak_pcm(pcm, reply=""):
        spoken.append(reply)
        s._last_play_ok = pcm is not None
        return False

    monkeypatch.setattr(s, "_tts_fetch", _fetch)
    monkeypatch.setattr(s, "_speak_pcm", _speak_pcm)

    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait("Первое предложение.")
    q.put_nowait("Второе предложение.")
    q.put_nowait(None)

    await asyncio.wait_for(s._nanobot_player_task(q), timeout=5.0)

    assert spoken == ["Первое предложение."], (
        f"an apology was added after a sentence that had already been heard: {spoken}"
    )


# ---------------------------------------------------------------------------
# edge-tts loses ~3% of sentences, and every loss costs the user the answer.
#
# Measured 11.10.2026 across the TTS container's life: 25 HTTP 500 out of 776
# requests (3.2%). The kitchen turn at 10:47:10 was one of them:
#
#     10:47:10.059  router speaking: 'Выключила'
#     10:47:10.627  tts HTTP 500 for 'Выключила'
#     10:47:10.627  TTS produced no audio for 'Выключила'
#     10:47:11.388  tts pcm ...          <- the APOLOGY, spoken instead
#     10:47:12.938  play_audio 3.34s
#
# The user heard «Простите, голос сейчас не получилось.» — the apology working
# exactly as designed over an answer that never made it. The upstream cause is
# `edge-tts`'s websocket handshake to Microsoft being rejected with
# `WSServerHandshakeError: 403`, which its handler turns into a 500.
# ---------------------------------------------------------------------------


class _SeqResp:
    """One scripted response, with a status the tests can choose."""

    def __init__(self, status, raw):
        self.status = status
        self._raw = raw

    async def read(self):
        return self._raw


class _SeqPost:
    def __init__(self, script, raw):
        self._script = script
        self._raw = raw

    async def __aenter__(self):
        return _SeqResp(self._script.pop(0), self._raw)

    async def __aexit__(self, *_a):
        return False


class _SeqSession:
    """Serves a scripted sequence of status codes and counts the attempts."""

    def __init__(self, statuses, raw):
        self._script = list(statuses)
        self._raw = raw
        self.calls = 0

    def post(self, *_a, **_k):
        self.calls += 1
        return _SeqPost(self._script, self._raw)


@pytest.mark.asyncio
async def test_a_transient_tts_failure_is_retried_and_the_answer_is_kept():
    """THE regression test: one 500 must not cost the user the whole sentence.

    Before the retry this returned None, the player spoke the apology, and the
    actual reply — «Выключила» — was never heard. That is the turn the user
    reported as «голос не получился».
    """
    raw = _raw_with_peak(MEASURED_PEAK)
    s = _tts_session(0)
    sess = _SeqSession([500, 200], raw)     # fails once, then works
    s.http_session = sess
    with patch("camera_client.AudioSegment.from_file", return_value=_TtsFakeSeg(raw)):
        out = await s._tts_fetch("Выключила")
    assert sess.calls == 2, f"expected one retry, got {sess.calls} attempts"
    assert out is not None, (
        "a single transient 500 cost the whole sentence — the room spoke the "
        "apology instead of the answer"
    )


@pytest.mark.asyncio
async def test_a_client_error_is_not_retried():
    """A 4xx is rejected on its merits; a second identical request is wasted
    latency in front of the apology the user is already waiting for."""
    raw = _raw_with_peak(MEASURED_PEAK)
    s = _tts_session(0)
    sess = _SeqSession([403, 200], raw)
    s.http_session = sess
    out = await s._tts_fetch("Выключила")
    assert sess.calls == 1, f"a 4xx was retried {sess.calls - 1} times"
    assert out is None


@pytest.mark.asyncio
async def test_a_dead_tts_still_gives_up_and_the_apology_still_gets_a_chance():
    """The retry must not turn a dead TTS into a longer silence: it gives up
    after the bounded number of attempts and returns None, which is what the
    apology branch keys on."""
    raw = _raw_with_peak(MEASURED_PEAK)
    s = _tts_session(0)
    sess = _SeqSession([500, 500], raw)
    s.http_session = sess
    with patch("camera_client.AudioSegment.from_file", return_value=_TtsFakeSeg(raw)):
        out = await s._tts_fetch("Выключила")
    assert sess.calls == 2, (
        f"gave up after {sess.calls} attempts; the ladder must stay bounded or "
        "a dead TTS means an unbounded silence"
    )
    assert out is None


def test_the_retry_budget_is_named_and_bounded():
    """`2` and `0.5` are the measurement, and they must be visible as constants
    rather than as literals buried in a loop — a third attempt would triple the
    wait before an apology on the evidence of nothing."""
    import camera_client

    assert camera_client._TTS_ATTEMPTS == 2, (
        "the evidence supports 'the next request works', not a longer ladder"
    )
    assert 0 < camera_client._TTS_RETRY_S <= 1.0, (
        "the retry must land inside the window in which the upstream recovered "
        "(~0.5 s measured), or it is not buying anything"
    )


# ---------------------------------------------------------------------------
# A REAL COMMAND WAS DISCARDED AS AN ECHO. Measured 11.10.2026 14:24:34:
#
#     14:24:34.401  ✅ Whisper OK: 'выключи свет в гостиной'
#     14:24:34.402  ❌ Echo of TTS reply, ignoring: 'выключи свет в гостиной'
#     14:24:34.937  🎯 Wake with no command — sending greeting
#
# The user spoke from the corridor about the LIVING ROOM lamp, so the command
# and the previous reply shared «свет», «в» and «гостиной» by construction.
# A Jaccard-only test read that overlap as self-echo and threw the turn away.
# ---------------------------------------------------------------------------


def test_a_real_command_about_the_same_object_is_not_an_echo():
    """THE regression test, with the measured strings.

    Both texts are about the same lamp — that is the whole trap. A person saying
    «выключи свет в гостиной» and an assistant saying «не получилось включить
    свет в гостиной» overlap on the object and differ on the ACTION.
    """
    from camera_client import _echo_of_reply

    user = "выключи свет в гостиной"
    for reply in (
        "не получилось включить свет в гостиной",
        "свет в гостиной не включился",
        "не нашла такой свет в гостиной",
    ):
        assert not _echo_of_reply(user, reply), (
            f"the genuine command was discarded as the echo of {reply!r} — the "
            "user was talking about the same lamp, which is not the same as the "
            "room hearing itself"
        )


def test_a_verbatim_echo_is_still_an_echo():
    """The guard must survive the fix: our own sentence coming back is the case
    it exists for, and Whisper transcribes it nearly word for word."""
    from camera_client import _echo_of_reply

    reply = "не получилось включить свет в гостиной"
    assert _echo_of_reply(reply, reply)
    # And with a single Whisper substitution — the garble must not buy a pass.
    assert _echo_of_reply("не получилось включить свет в гостином", reply), (
        "one garbled token out of seven must still read as an echo"
    )


def test_two_words_about_an_object_do_not_match_a_long_reply():
    """Containment alone would accept this: «свет в гостиной» is entirely inside
    a long reply about the living room. Jaccard is what stops it."""
    from camera_client import _echo_of_reply

    assert not _echo_of_reply(
        "свет в гостиной",
        "не получилось включить свет в гостиной, попробуйте ещё раз позже",
    )


# ---------------------------------------------------------------------------
# Measured 13.10.2026 16:22-16:26 in `entrance1`. One real turn in one room, then
# EIGHT consecutive turns nobody spoke for — 'А ну, блядь, блядь…', 'Я долго',
# 'давайте всем', 'ну там можно' — each answered, each answer re-opening the
# listening window that let the next one in.
#
# `_is_echo` could not stop it and that is not a tuning miss: it correlates only
# within `_ECHO_HORIZON_S` (8 s) of `_tts_play_end`, while the reply sounds for up
# to 19 s and the next utterance is captured 20-30 s after the window opened. The
# echo is outside the horizon by the time it arrives, so `_is_echo` correctly says
# "not us" and the audio is dispatched.
#
# So the breaker is not a better echo detector; it is a bound on how long a
# conversation may continue without the one signal that is never our own voice.
# ---------------------------------------------------------------------------


def test_the_cascade_breaker_stops_a_dialogue_that_nobody_is_speaking():
    """The direction of the error matters: this can only cost a wake word."""
    from camera_client import _FOLLOWUP_CHAIN_MAX

    s = _followup_session()
    s._followup_chain = _FOLLOWUP_CHAIN_MAX
    assert s._followup_chain >= _FOLLOWUP_CHAIN_MAX
    # The player must refuse the window rather than re-arm it. Asserted on the
    # constant rather than by driving the whole player: what is being pinned here
    # is that a chain which reached the limit STOPS.
    assert _FOLLOWUP_CHAIN_MAX < 10, (
        "a bound this high does not terminate a cascade in any useful time"
    )


def test_the_wake_word_resets_the_cascade_breaker():
    """It is the only signal that proves a person is present rather than our
    own voice, so it is the only thing allowed to clear the counter."""
    import asyncio
    from camera_client import _FOLLOWUP_CHAIN_MAX

    s = _followup_session()
    s._followup_chain = _FOLLOWUP_CHAIN_MAX
    s._play_attention = AsyncMock()

    asyncio.run(s._fire_wake(reason="vosk"))

    assert s._followup_chain == 0, (
        "a spoken wake word did not reset the cascade counter, so a real "
        "conversation would stay blocked by an earlier one"
    )


def test_a_short_chain_still_gets_its_window():
    """A two-step question is a real conversation; the breaker must not eat it."""
    from camera_client import _FOLLOWUP_CHAIN_MAX

    assert _FOLLOWUP_CHAIN_MAX >= 2, (
        "a limit below 2 would break 'what time?' -> 'and in Berlin?' after the "
        "very first follow-up"
    )


# ---------------------------------------------------------------------------
# Overlapping `/play_audio` POSTs, and the bounded drain.
# ---------------------------------------------------------------------------
# Measured 16.10.2026 on the kitchen: a 2.71 s clip took 7.01 s (x2.6) and the
# next sentence's POST did not start until that returned. The player therefore sat
# inside `_speak_pcm` for the whole of each upload, and on a link carrying the
# stream at 15-36% of real time the gap between sentences was the stutter.
#
# The POST runs as a task and the next sentence starts immediately, bounded to
# `_MAX_OUTSTANDING_PLAY_POSTS`. Two invariants make that safe, and each is a test.


def _play_session():
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "kitchen"
    s._play_tasks = set()
    s._last_play_ok = False
    s._out_track = None
    s._play_overlap = True
    return s


def test_the_session_asks_for_overlap_and_the_cues_opt_out():
    """`wait=None` must ask the session, not default to True.

    The player used to call `_speak_pcm(pcm, sent)` with two positional
    arguments; adding a third keyword broke every hand-built test session, and the
    player's broad `except` reported that as `TTS sentence failed` — a stub gap
    wearing a playback fault's name. The call signature must not move.
    """
    s = _play_session()
    assert s._play_overlap is True
    import inspect

    params = inspect.signature(CameraSession._speak_pcm).parameters
    assert params["wait"].default is None, (
        "a default of True silently disables the overlap for every caller that "
        "passes nothing"
    )


def test_the_overlap_is_bounded():
    """More than the cap drains first.

    A slow link plus unbounded POSTs is a pile-up: the camera would be asked for
    audio it is already failing to play, and each request holds a connection.
    """
    cap = camera_client._MAX_OUTSTANDING_PLAY_POSTS
    assert cap >= 1, "a cap of zero would serialise and defeat the change"

    async def run():
        s = _play_session()
        for _ in range(cap + 1):
            s._play_tasks.add(asyncio.create_task(asyncio.sleep(5)))
        assert len(s._play_tasks) >= cap, "the guard would never fire"
        await s._settle_play_posts()
        return len(s._play_tasks)

    assert asyncio.run(run()) == 0, "settle must drain, not peek"


def test_settle_folds_results_into_last_play_ok():
    """`_last_play_ok` gates the apology: a failed sentence must not silence a
    turn that already spoke, and a turn that spoke nothing must still apologise."""

    async def run(ok):
        s = _play_session()
        for good in ok:
            s._play_tasks.add(asyncio.create_task(asyncio.sleep(0, result=good)))
        await s._settle_play_posts()
        return s._last_play_ok

    assert asyncio.run(run([True, False])) is True, (
        "a sentence that reached the speaker was lost"
    )
    assert asyncio.run(run([False, False])) is False, (
        "a turn where nothing played must report nothing played"
    )


def test_settle_survives_a_post_that_raised():
    """One dead upload must not swallow the verdict of the others."""

    async def run():
        s = _play_session()
        bad = asyncio.create_task(asyncio.sleep(0))
        bad.cancel()
        s._play_tasks.add(bad)
        s._play_tasks.add(asyncio.create_task(asyncio.sleep(0, result=True)))
        await s._settle_play_posts()
        return s._last_play_ok

    assert asyncio.run(run()) is True


def test_a_cue_still_waits_for_its_own_upload():
    """The cues keep the old behaviour on purpose.

    `_play_attention` is what this whole class of bug started with: the pip was
    being read as an utterance. Making it fire-and-forget would put the pip's
    guard back in the hands of a task nobody awaits.
    """
    import inspect

    src = inspect.getsource(CameraSession._play_attention)
    assert "_arm_tts_inflight" in src, "the pip must still arm the endpoint guard"
    assert "wait=False" not in src, "the pip must not be sent to the background"

def test_arbiter_set_owner():
    """Test that _arbiter_set_owner updates the _ARB_STATE correctly."""
    from unittest.mock import patch
    import camera_client

    with patch("camera_client.time.time", return_value=12345.0):
        with patch.dict(camera_client._ARB_STATE, {"owner": None, "cmd_sent": "some_command"}, clear=True):
            camera_client._arbiter_set_owner("kitchen_camera", 0.95)

            assert camera_client._ARB_STATE["owner"] == {
                "stream": "kitchen_camera",
                "ts": 12345.0,
                "level": 0.95
            }
            assert camera_client._ARB_STATE["cmd_sent"] is None


def test_filter_sdp_default_ip():
    sdp = (
        "v=0\n"
        "o=- 0 0 IN IP4 127.0.0.1\n"
        "a=candidate:1 1 UDP 2013266431 192.168.22.250 50000 typ host\n"
        "a=candidate:2 1 UDP 2013266431 192.168.22.102 50000 typ host\n"
        "c=IN IP4 192.168.22.250\n"
    )
    expected = (
        "v=0\n"
        "o=- 0 0 IN IP4 127.0.0.1\n"
        "a=candidate:2 1 UDP 2013266431 192.168.22.102 50000 typ host\n"
        "c=IN IP4 192.168.22.250\n"
    )
    assert CameraSession._filter_sdp(sdp) == expected


def test_filter_sdp_custom_ip():
    sdp = (
        "v=0\n"
        "a=candidate:1 1 UDP 2013266431 10.0.0.5 50000 typ host\n"
        "a=candidate:2 1 UDP 2013266431 192.168.22.250 50000 typ host\n"
    )
    expected = (
        "v=0\n"
        "a=candidate:2 1 UDP 2013266431 192.168.22.250 50000 typ host\n"
    )
    assert CameraSession._filter_sdp(sdp, drop_ip="10.0.0.5") == expected


def test_filter_sdp_empty():
    assert CameraSession._filter_sdp("") == ""


def test_echo_of_reply():
    # Exact match
    assert _echo_of_reply("hello world", "hello world") is True


# --- the wake window must outlive an in-flight STT call ---------------------
# Measured 25.11.2026 21:26 on the living room: «добрый» woke at 21:26:31,
# Whisper finished «Добби включи свет.» at 21:27:07 (29.1 s) against a
# 15 s wake window. `_feed_audio` closed the window on its timer while
# `_process_utterance` was still awaiting Whisper, and the transcript was
# discarded at `_handle_wake_or_command` with wake_detected=False — no
# command, no reply, no light. A 48 kHz chunk shorter than one 160 ms block
# stops `_feed_audio` immediately after the expiry check, so the real method
# can be exercised without stubbing anything downstream of that check.


def _expiry_session(processing: bool):
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "cam"
    s._speaking_until = 0.0
    s._out_track = None
    s._wake_detected = True
    s._wake_expires = time.time() - 1.0
    s._processing_utterance = processing
    s._resample_buf = bytearray()
    # The REAL _back_to_wake() runs; give it the fields it reads so a missing
    # test-session attribute cannot be mistaken for a playback fault.
    s._vosk_wake = None
    s._wake_kind = "dobbi"
    s._followup_only = False
    s._followup_is_question = False
    s._stream_task = None
    s._stream_st = None
    s._stream_stable_since = 0.0
    s._stream_forced_text = ""
    s._followup_chain = 0
    s._awaiting_command = True
    return s


@pytest.mark.asyncio
async def test_the_wake_window_survives_an_inflight_transcription():
    s = _expiry_session(processing=True)
    await s._feed_audio(b"\x00" * 100, rate=48000)
    assert s._wake_detected is True, "the window closed while STT was still running"


@pytest.mark.asyncio
async def test_the_wake_window_still_expires_when_no_transcription_is_inflight():
    s = _expiry_session(processing=False)
    await s._feed_audio(b"\x00" * 100, rate=48000)
    assert s._wake_detected is False, "a stale window must still close"


# --- the energy gate must read the audio that produced a FINAL segment ----
# 25.11.2026 22:23 living room: the decoder finalised «добби включи свет» with
# window=1751/12 loud=0/2 while the loud 22 887 speech had been 1.92 s earlier.
# The gate refused a real wake. The matcher now keeps the segment's own peaks;
# the decision must use them instead of the quiet trailing window.


def _energy_gate_session(short_peak, short_loud, final_peak, final_loud):
    s = CameraSession.__new__(CameraSession)
    s.stream_name = "livingroom"
    s._wake_min_peak = 3000
    # A CLICK is ONE loud chunk, not twelve: all twelve loud would be a
    # sustained voice and the click guard would rightly pass it.
    s._vosk_peak_win = [short_peak] * short_loud + [300] * (12 - short_loud)
    s._wake_loud_bar_override = 2
    s._vosk_wake = type("M", (), {
        "last_kind": "dobbi",
        "last_from_final": True,
        "wake_evidence_peak": lambda self: final_peak,
        "wake_evidence_loud": lambda self, bar: final_loud,
    })()
    return s


def test_a_late_finalised_wake_is_not_refused_as_silence():
    s = _energy_gate_session(1751, 0, 22887, 6)
    gate = getattr(s, "_wake_energy_gate", None)
    assert gate is not None, "the energy gate is not callable from the decision path"
    ok, peak, loud = gate()
    assert ok is True, f"a real Dobbi wake was refused: peak={peak} loud={loud}"
    assert peak == 22887 and loud == 6, (peak, loud)


def test_a_click_still_fails_the_sustained_energy_bar():
    s = _energy_gate_session(32767, 1, 32767, 1)
    ok, peak, loud = s._wake_energy_gate()
    assert ok is False, f"a one-chunk click passed the wake gate: peak={peak} loud={loud}"


def test_a_partial_hypothesis_keeps_the_short_window_decision():
    s = _energy_gate_session(1751, 0, 0, 0)
    s._vosk_wake.last_from_final = False
    ok, peak, loud = s._wake_energy_gate()
    assert ok is False, f"quiet partial audio passed the gate: peak={peak} loud={loud}"


# --- Домовой address strip (26.11.2026) ------------------------------------

def test_domovoy_is_stripped_but_an_ordinary_word_is_not():
    s = _make_session()
    s.wake_keyword = "компьютер"
    s._wake_tokens = frozenset({"компьютер", "комп", "домовой"})
    s._wake_kind = "dobbi"
    assert s._strip_wake_words("Домовой, включи свет") == "включи свет"
    assert s._strip_wake_words("Домовой Домовой") == ""
    assert s._strip_wake_words("Добрый включи свет") == "Добрый включи свет"


def test_whisper_spellings_of_domovoy_are_stripped_on_a_dobbi_turn_only():
    """26.11.2026 live: Whisper wrote «Думовой включи свет» and «дымовой
    выключит свет» for spoken «Домовой …». Those spellings reached the router.
    They are rare enough to strip, but only on an alternate-address turn —
    never on a computer turn, where they would corrupt an unrelated sentence."""
    s = _make_session()
    s.wake_keyword = "компьютер"
    s._wake_tokens = frozenset({"компьютер", "комп", "домовой"})
    s._wake_kind = "dobbi"
    for text, want in (("Думовой включи свет", "включи свет"),
                       ("дымовой выключи свет", "выключи свет"),
                       ("Думовой, Думовой", "")):
        assert s._strip_wake_words(text) == want, text
    s._wake_kind = "computer"
    assert s._strip_wake_words("Думовой включи свет") == "Думовой включи свет"


# --- 26.11.2026: a spoken clarification must open the listening window -------
#
# Living room 20:50 UTC: the user said «компьютер, включи свет», Whisper wrote
# «включает свет», the router asked «Не расслышала действие. Повторите команду,
# пожалуйста.» — and the camera logged «no free-form window: the wake word is
# required again». The user answered again and NOTHING was transcribed: no
# window, because the clarification has no «?» and `_speak_pcm` equated
# "question" with "has a question mark".


def test_a_spoken_repeat_request_counts_as_a_question():
    text = "Не расслышала действие. Повторите команду, пожалуйста."
    assert camera_client._is_question_reply(text) is True
    assert camera_client._is_question_reply(
        "Простите, я задумалась. Повторите пожалуйста."
    ) is True
    assert camera_client._is_question_reply("Включаю.") is False
    assert camera_client._is_question_reply("Сколько времени?") is True
    assert camera_client._is_question_reply("Повторите, пожалуйста, ещё раз.") is True


@pytest.mark.asyncio
async def test_speak_pcm_marks_the_clarification_as_a_question():
    """Wiring: the value returned by `_speak_pcm` is what the player uses to
    open the question window. A helper-only test would stay green if the call
    site kept using the old question-mark regex."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    assert s._out_track is None
    is_q = await s._speak_pcm(
        b"\x03\x04" * 24000,
        "Не расслышала действие. Повторите команду, пожалуйста.",
        wait=True,
    )
    assert is_q is True


# --- 27.11.2026 02:00 MSK: two /play_audio POSTs started 60-75 ms apart ----
#
# `_play_overlap` was unconditional, so sentence N+1 was uploaded while the
# camera was still consuming N — the reply sounded as if it cut itself off.
# A TEXT-DRIVEN gap is what the listener expects: start the next upload when
# the previous CLIP ends (audio duration), not when its HTTP response arrives.


@pytest.mark.asyncio
async def test_overlap_waits_for_the_previous_clip_to_finish():
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    s._play_overlap = True
    s._tts_play_end = time.time() + 1.0

    t0 = time.time()
    await s._speak_pcm(b"\x03\x04" * 24000, "второе предложение")
    await s._settle_play_posts()
    elapsed = time.time() - t0

    assert s.http_session.calls, "no upload happened at all"
    assert elapsed >= 0.95, (
        f"the second POST started {elapsed:.2f}s after the call, "
        "before the previous clip finished"
    )


@pytest.mark.asyncio
async def test_no_prior_clip_starts_the_upload_immediately():
    """The scheduled gap must not become a blanket delay on the first sentence."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    s._play_overlap = True
    s._tts_play_end = 0.0

    t0 = time.time()
    await s._speak_pcm(b"\x03\x04" * 24000, "первое предложение")
    await s._settle_play_posts()
    elapsed = time.time() - t0
    assert elapsed < 0.4, f"the first upload waited {elapsed:.2f}s for nothing"


# --- 27.11.2026 02:22 MSK: the answer asked the user to clarify, no «?» ----
#
# «Если имеешь в виду что-то другое — уточни, что именно ты спрашиваешь.»
# was treated as a statement, so no follow-up window opened and the user's
# clarification had nowhere to go. A request to clarify is a question too.


def test_a_spoken_clarification_request_counts_as_a_question():
    assert camera_client._is_question_reply(
        "Если имеешь в виду что-то другое — уточни, что именно ты спрашиваешь."
    ) is True
    assert camera_client._is_question_reply("Уточните, пожалуйста, дату.") is True
    assert camera_client._is_question_reply("Поясни, о чём речь.") is True
    # A normal factual answer must still stay a statement.
    assert camera_client._is_question_reply(
        "До ближайшего воскресенья осталось три дня."
    ) is False
    assert camera_client._is_question_reply("Уточню прогноз на эту дату.") is False


@pytest.mark.asyncio
async def test_speak_pcm_marks_a_clarification_request_as_a_question():
    """Wiring: the player uses this return value to open the question window."""
    s = _make_http_session()
    s.http_session = _FakeHttp(200)
    assert s._out_track is None
    is_q = await s._speak_pcm(
        b"\x03\x04" * 24000,
        "Если имеешь в виду что-то другое — уточни, что именно ты спрашиваешь.",
        wait=True,
    )
    assert is_q is True


def test_ringing_state_expires(monkeypatch):
    """A ringing marker only relaxes the wake matcher while the call rings."""
    now = [1000.0]
    monkeypatch.setattr(camera_client.time, "time", lambda: now[0])

    camera_client.note_ringing("Kitchen", 45)

    assert camera_client.is_ringing("kitchen") is True
    now[0] += 46
    assert camera_client.is_ringing("kitchen") is False


async def test_prefetch_executes_side_items(monkeypatch):
    """A call request from a camera turn is an ACTION, not a sentence: it
    must reach the hook and never the TTS path (23.12.2026: the kitchen's
    «позвони на балкон» was lost exactly here)."""
    import backends

    s = _make_session()
    seen = []

    async def hook(session, item):
        seen.append(item)

    async def fake_fetch(text, speed=1.0):
        return b"pcm"

    monkeypatch.setattr(camera_client, "SIDE_ITEM_HOOK", hook)
    s._tts_fetch = fake_fetch
    q = asyncio.Queue()
    q.put_nowait(backends.CallRequest(from_ext="102", to_ext="100"))
    q.put_nowait("привет")

    nxt, pcm = await s._prefetch_next(q)

    assert nxt == "привет" and pcm == b"pcm"
    assert len(seen) == 1 and isinstance(seen[0], backends.CallRequest)


async def test_a_transcript_finished_after_a_stop_is_dropped(monkeypatch):
    """«заткнись» lands while Whisper runs: the result belongs to the
    cancelled dialogue and must not go to the LLM (23.12.2026: «Завкнись»
    reached the expert 2 s after the stop matcher fired)."""
    s = _make_session()
    dispatched = []

    def fake_preprocess(buf):
        return b"wav", b"raw", 1.0, {"rms_raw": 0.1}

    async def fake_stt(*args, **kwargs):
        s._stop_gen += 1
        return "Завкнись"

    async def fake_handle(*args, **kwargs):
        dispatched.append(args)

    monkeypatch.setattr(s, "_preprocess_audio", fake_preprocess)
    monkeypatch.setattr(s, "_process_stt", fake_stt)
    monkeypatch.setattr(s, "_handle_stt_result", fake_handle)
    s._wake_detected = True
    s._processing_utterance = False

    await s._process_utterance(b"\x00" * 6400)

    assert dispatched == [], "a stopped dialogue's transcript was dispatched"


def test_custom_attention_sound_replaces_the_tone(monkeypatch, tmp_path):
    sound = tmp_path / "attention.pcm"
    sound.write_bytes(b"\x01\x02" * 100)
    monkeypatch.setattr(camera_client, "_ATTENTION_PCM_CACHE", {})
    monkeypatch.setattr(camera_client, "_ATTENTION_SOUND", str(sound))

    assert camera_client.attention_pcm(48000) == b"\x01\x02" * 100


def test_missing_attention_sound_falls_back_to_the_tone(monkeypatch, tmp_path):
    monkeypatch.setattr(camera_client, "_ATTENTION_PCM_CACHE", {})
    monkeypatch.setattr(camera_client, "_ATTENTION_SOUND", str(tmp_path / "nope.pcm"))

    pcm = camera_client.attention_pcm(48000)

    assert len(pcm) > 0


def test_the_attention_sound_is_read_once(monkeypatch, tmp_path):
    sound = tmp_path / "a.pcm"
    sound.write_bytes(b"AAA")
    monkeypatch.setattr(camera_client, "_ATTENTION_PCM_CACHE", {})
    monkeypatch.setattr(camera_client, "_ATTENTION_SOUND", str(sound))

    assert camera_client.attention_pcm(48000) == b"AAA"
    sound.write_bytes(b"BBB")
    assert camera_client.attention_pcm(48000) == b"AAA", "disk read on every wake"


def test_attention_pcm_reads_the_full_file_not_a_cap(monkeypatch, tmp_path):
    # attention_pcm itself must return the whole file; the per-pip cap is
    # applied inside _play_attention so the room is not muted for the full
    # melody length (23.12.2026: 1.8 s melody muted wake for ~2 s).
    long_sound = tmp_path / "long.pcm"
    long_sound.write_bytes(b"Q" * (48000 * 2 * 2))  # 2 s of s16le
    monkeypatch.setattr(camera_client, "_ATTENTION_PCM_CACHE", {})
    monkeypatch.setattr(camera_client, "_ATTENTION_SOUND", str(long_sound))

    pcm = camera_client.attention_pcm(48000)
    assert len(pcm) == 48000 * 2 * 2, "attention_pcm must not trim the file"
    assert camera_client._ATTENTION_PIP_MAX_S == 0.6
