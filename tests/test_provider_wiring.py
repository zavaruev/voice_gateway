"""Wiring tests for the provider chain: the field/env must actually reach the
call site. A chain class with no wiring is the 'parameter added but never
passed' bug this repository has hit repeatedly."""

import pytest

from camera_client import CameraConfig, CameraSession


@pytest.mark.asyncio
async def test_whisper_fallback_serves_the_turn(monkeypatch):
    cfg = CameraConfig(stream_name="cam", whisper_url="http://primary",
                       whisper_fallback_url="http://backup")
    s = CameraSession(cfg)
    calls = []

    async def fake_one(wav, temp, rms, url=None):
        calls.append(url)
        if not url or url.endswith("primary"):
            raise RuntimeError("connection refused")
        return "включи свет"

    monkeypatch.setattr(s, "_fetch_transcription_one", fake_one)
    assert await s._fetch_transcription(b"wav") == "включи свет"
    assert calls[-1] == "http://backup"


@pytest.mark.asyncio
async def test_no_whisper_fallback_keeps_the_old_single_call(monkeypatch):
    s = CameraSession(CameraConfig(stream_name="cam", whisper_url="http://primary"))
    calls = []

    async def fake_one(wav, temp, rms, url=None):
        calls.append(url)
        return "ок"

    monkeypatch.setattr(s, "_fetch_transcription_one", fake_one)
    assert await s._fetch_transcription(b"wav") == "ок"
    assert calls == [None]                # NOT the wrapper's explicit URL


@pytest.mark.asyncio
async def test_a_silent_room_does_not_pay_for_the_fallback_whisper(monkeypatch):
    """W2.3 (13.12.2026): an EMPTY transcript is silence, not a provider
    failure. Counting it as one sent every quiet utterance to the backup
    endpoint too (3 temperature attempts x2), and tripped the breaker on
    healthy primaries."""
    cfg = CameraConfig(stream_name="cam", whisper_url="http://primary",
                       whisper_fallback_url="http://backup")
    s = CameraSession(cfg)
    calls = []

    async def fake_one(wav, temp, rms, url=None):
        calls.append(url)
        return "" if url and url.endswith("primary") else "не должно звать"

    monkeypatch.setattr(s, "_fetch_transcription_one", fake_one)
    assert await s._fetch_transcription(b"wav") == ""
    assert calls == ["http://primary"], calls


@pytest.mark.asyncio
async def test_the_whisper_breaker_persists_across_calls(monkeypatch):
    """W2.3: a fresh ProviderChain per call reset the failure counters, so
    the breaker could never trip and a dead primary was paid for on every
    single turn, forever."""
    cfg = CameraConfig(stream_name="cam", whisper_url="http://primary",
                       whisper_fallback_url="http://backup")
    s = CameraSession(cfg)
    calls = []

    async def fake_one(wav, temp, rms, url=None):
        calls.append(url)
        if url and url.endswith("primary"):
            raise RuntimeError("connection refused")
        return "ок"

    monkeypatch.setattr(s, "_fetch_transcription_one", fake_one)
    for _ in range(3):
        assert await s._fetch_transcription(b"wav") == "ок"
    assert calls.count("http://primary") == 2, (
        f"primary attempted {calls.count('http://primary')} times in 3 turns "
        f"— the breaker state did not persist: {calls}"
    )


@pytest.mark.asyncio
async def test_tts_fallback_is_read_from_env(monkeypatch):
    import main

    monkeypatch.setenv("TTS_FALLBACK_URL", "http://backup-tts")
    monkeypatch.setattr(main, "TTS_URL", "http://primary-tts")
    calls = []

    async def fake_url(text, state, speed, url=""):
        calls.append(url)
        return b"MP3" if url.endswith("backup-tts") else None

    monkeypatch.setattr(main, "_synthesize_tts_mp3_url", fake_url)
    assert await main.synthesize_tts_mp3("тест", {}) == b"MP3"
    assert calls == ["http://primary-tts", "http://backup-tts"]


@pytest.mark.asyncio
async def test_tts_fallback_used_when_primary_url_empty(monkeypatch):
    """An empty primary URL must not short-circuit the configured backup:
    the guard exists for 'nothing to speak with', not for 'no primary'."""
    import main

    monkeypatch.setenv("TTS_FALLBACK_URL", "http://backup-only")
    monkeypatch.setattr(main, "TTS_URL", "")
    monkeypatch.setattr(main, "_TTS_CHAIN", None, raising=False)
    calls = []

    async def fake_url(text, state, speed, url=""):
        calls.append(url)
        return b"MP3" if url.endswith("backup-only") else None

    monkeypatch.setattr(main, "_synthesize_tts_mp3_url", fake_url)
    assert await main.synthesize_tts_mp3("тест", {}) == b"MP3"
    assert "http://backup-only" in calls


@pytest.mark.asyncio
async def test_tts_fallback_still_used_when_primary_url_empty(monkeypatch):
    """An empty primary URL must not disable a configured fallback: the
    guard exists for 'nothing configured', not for 'primary unset'."""
    import main

    monkeypatch.setenv("TTS_FALLBACK_URL", "http://backup-only")
    monkeypatch.setattr(main, "TTS_URL", "")
    monkeypatch.setattr(main, "_TTS_CHAIN", None, raising=False)
    calls = []

    async def fake_url(text, state, speed, url=""):
        calls.append(url)
        return b"MP3" if url.endswith("backup-only") else None

    monkeypatch.setattr(main, "_synthesize_tts_mp3_url", fake_url)
    assert await main.synthesize_tts_mp3("тест", {}) == b"MP3"
    assert calls[-1] == "http://backup-only"


@pytest.mark.asyncio
async def test_the_tts_breaker_persists_across_calls(monkeypatch):
    """W2.3: same persistence requirement on the TTS side — after two
    primary failures the third turn must skip straight to the backup."""
    import main

    monkeypatch.setenv("TTS_FALLBACK_URL", "http://backup-tts2")
    monkeypatch.setattr(main, "TTS_URL", "http://primary-tts2")
    # Isolate from breaker state other tests in this process may have left
    # in the module-level chain singleton.
    monkeypatch.setattr(main, "_TTS_CHAIN", None, raising=False)
    calls = []

    async def fake_url(text, state, speed, url=""):
        calls.append(url)
        return b"MP3" if url.endswith("backup-tts2") else None

    monkeypatch.setattr(main, "_synthesize_tts_mp3_url", fake_url)
    for _ in range(3):
        assert await main.synthesize_tts_mp3("тест", {}) == b"MP3"
    assert calls.count("http://primary-tts2") == 2, (
        f"primary TTS attempted {calls.count('http://primary-tts2')} times "
        f"in 3 turns — breaker state did not persist: {calls}"
    )
