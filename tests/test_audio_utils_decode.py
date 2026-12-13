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
