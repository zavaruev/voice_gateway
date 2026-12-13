"""W2.1 (13.12.2026): the shared MP3 decoder used by the ESP32 path.

The helper itself is synchronous (pydub -> ffmpeg); the point of the
wave-2.1 change is that callers run it via asyncio.to_thread. This test
pins the helper's output contract only.
"""

from io import BytesIO


def test_decode_mp3_to_pcm_resamples_to_mono_s16():
    from pydub import AudioSegment

    from audio_utils import decode_mp3_to_pcm

    seg = AudioSegment.silent(duration=200)
    buf = BytesIO()
    seg.export(buf, format="mp3")

    pcm = decode_mp3_to_pcm(buf.getvalue(), 16000)
    # 0.2 s at 16 kHz mono s16le = 6400 bytes (mp3 priming widens a bit).
    assert 4000 < len(pcm) < 9000, len(pcm)
    assert len(pcm) % 2 == 0


def test_env_int_and_float_never_raise_on_a_typo(monkeypatch):
    """W2.5 (13.12.2026): bare int(os.getenv(...)) at import meant one typo
    in compose (PROACTIVE_MCP_PORT=18793#x) crashed the whole gateway
    before /health. The helpers fall back to the default and log."""
    from audio_utils import env_float, env_int

    monkeypatch.delenv("VG_TEST_INT", raising=False)
    assert env_int("VG_TEST_INT", 42) == 42
    monkeypatch.setenv("VG_TEST_INT", "not-a-number")
    assert env_int("VG_TEST_INT", 42) == 42
    monkeypatch.setenv("VG_TEST_INT", "")
    assert env_int("VG_TEST_INT", 42) == 42
    assert env_int("VG_TEST_INT", 42, empty=0) == 0
    monkeypatch.setenv("VG_TEST_INT", "7")
    assert env_int("VG_TEST_INT", 42) == 7

    monkeypatch.setenv("VG_TEST_FLOAT", "1.25")
    assert env_float("VG_TEST_FLOAT", 0.5) == 1.25
    monkeypatch.setenv("VG_TEST_FLOAT", "1,5")
    assert env_float("VG_TEST_FLOAT", 0.5) == 0.5
