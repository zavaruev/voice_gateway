"""
Camera client module — bidirectional voice assistant for OpenIPC IP cameras.

Per-camera pipeline (one CameraSession per stream, see main.start_camera_sessions):

  MIC (listen):
    go2rtc RTSP (:8554/<stream>?audio=copy)
      -> ffmpeg -> PCM s16le 16k mono
      -> _feed_audio: echo guards (queue + cross-correlation vs TTS ring buffer)
     -> _vad_process: Silero VAD + energy gates
          - utterances end after ~10 VAD-silent frames (~1.44s); the noise
            floor estimate behind the energy gates is floor-biased (median of
            the QUIETEST half of a sliding window) so sustained loud speech
            cannot redefine what counts as "silence"
          - openWakeWord on live chunks (AGC boost to peak=4000), adaptive
            threshold that self-tunes to false fires and decays over time;
            every imminent fire is arbitrated ACROSS cameras by raw mic
            loudness so only the closest device answers (see the arbiter
            section below)
       -> Whisper STT (+ parallel SpeakerID, non-blocking) -> wake/command routing

  SPEAKER (talk back):
    Nanobot WS (streaming) -> sentence flusher -> Edge TTS per sentence
      -> WebRTC sendonly track -> go2rtc backbridge -> camera speaker
      (requires majestic.yaml: rtsp.backchannel=true, audio.srate "8000", codec pcm)

  SELF-HEAL:
    go2rtc sometimes loses the producer or its audio track after a camera reboot
    (serves video-only SDP). After N consecutive ffmpeg stalls the session re-
    registers the stream via go2rtc HTTP API (DELETE ?src=<name> + PUT
    ?name=&src=<url>) which forces a fresh, audio-capable producer.

All identifiers/comments in English; Russian string literals are runtime data.
"""

import asyncio
import base64
import fractions
import hashlib
import io
import wave
import json
import logging
import os
import random
import re
import weakref
import struct
import time
# stdlib in 3.12 (deprecated, removed in 3.13 — the image pins 3.12): the
# stateful 22050->48000 resampler for the streamed TTS relay. A single call
# per chunk, verified in-container; scipy.resample_poly per chunk would be
# slower and the stateful form keeps chunk boundaries continuous.
import audioop
from collections import deque
from dataclasses import dataclass
from math import gcd
from urllib.parse import urlparse

import identity_client
import nvr_events
import vosk_wake
from vosk_wake import transcript_has_wake

# The wake word itself is always stripped from a transcript via `_wake_tokens`
# (the exact form «домовой» is supplied by env). Whisper writes two additional
# spellings for this speaker — «Думовой» and «дымовой» (measured 26.11.2026 on
# the living room). They are stripped ONLY on an alternate-address turn; on a
# computer turn they must stay, or an unrelated sentence would be corrupted.
DOBBI_STRIP_VARIANTS = frozenset({"думовой", "дымовой"})
WAKE_STRIP_VARIANTS = frozenset()

import aiohttp
import av
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from aiortc.rtcicetransport import RTCIceCandidate
from pydub import AudioSegment

from audio_utils import env_float, is_valid_text
from engine import LocalAudioEngine
from streaming_stt import StreamingTranscriber, words as stt_words

logger = logging.getLogger("camera")

# go2rtc stream names that count as "the corridor rooms" — these carry the
# corridor-specific mic gain (a louder AGC target, measured on their own noise).
#
# **Both spellings are kept, and that is deliberate.** These are the SAME two
# physical cameras: the user renamed corridor -> entrance on 11.10.2026 and the
# go2rtc streams now read `entrance1`/`entrance2`. A name set that only knew the
# old spelling would silently drop those rooms back to the generic AGC target
# (4000 instead of 9000) with no error anywhere — the exact failure this set
# exists to prevent, which already happened once when a plain "corridor" stream
# was split into corridor1/corridor2.
#
# Note the Home Assistant entities were NOT renamed: the relays are still
# `switch.corridor1_light_switch_relay`, so nothing here depends on them.
_CORRIDOR_STREAMS = frozenset({
    "corridor", "corridor1", "corridor2",     # the pre-rename names
    "entrance", "entrance1", "entrance2",     # renamed by the user, 11.10.2026
    # The user's own stream name for the first corridor cam, added 12.10.2026.
    # It is listed here rather than inferred: nothing can tell a corridor from a
    # living room by its name, and a room that misses this set silently drops to
    # the generic 4000 AGC target — quieter wake word, no error anywhere.
    "camera-corridor1",
})

# Sample rate of everything we push INTO the camera speaker (AIVoiceOutputTrack
# -> go2rtc -> ONVIF AudioOutput backchannel).
#
# This was 8000 and it was WRONG: the OpenIPC speaker runs its output at
# 48 kHz, so an 8 kHz stream came out six times too fast and an octave too
# high — "пищит как бурундук". 8 kHz is the rate of the ESP32 leg (Opus to a
# tiny speaker codec) and the mic feed is 16 kHz; neither sets the camera's
# playback rate. Note this is the rate of OUR track: go2rtc re-encodes to
# whatever the camera negotiated on its backchannel (PCMU/8000 here).
TTS_PLAY_RATE = 48000
# Follow-up listening windows after a reply, per room via ENV (0 => these
# defaults). They exist because the cameras did NOT listen after an ANSWER,
# only after a question: `_back_to_wake()` closed the window unconditionally
# on any non-question reply. Reported 05.10.2026 as "the dialogue setting does
# not work for cameras the way it does for the ESP32", and it is exactly the
# asymmetry: `_finalize_turn_followup()` in main.py sets status LISTENING in
# BOTH branches for satellites, with STANDBY_TIMEOUT_QUESTION 30 s and
# STANDBY_TIMEOUT_STATEMENT 10 s.
#
# The statement window is the short one on purpose — it exists so a natural
# follow-up ("а теперь выключи") is heard without a second wake word, not so
# the room stays open to the television. Note what makes that safe here and not
# a false-wake risk: the wake word is DECODED, so television speech has to
# actually contain «компьютер» to open the window, and `_wake_gate_open()`
# still refuses while our own playback is in the air.
CAMERA_DIALOGUE_QUESTION_S = 30.0
CAMERA_DIALOGUE_STATEMENT_S = 10.0
# Peak a synthesised reply is normalised to before it is POSTed to the camera
# speaker. 20000 of 32767 is 61 % of full scale. Overridable per room via
# CAMERA_TTS_TARGET_PEAK[_<NAME>] — see CameraConfig.tts_target_peak for why
# that has to be an ENV rather than a constant.
_TTS_TARGET_PEAK_DEFAULT = 20000

# How long the wake decoder stays deaf AFTER a clip we played ourselves.
# Only the direct acoustic return needs a timer: `_is_echo` removes the delayed
# room echo by cross-correlation in `_feed_audio`, before the chunk reaches the
# decoder, and extends suppression itself when a correlation matches. The old
# value was 15 s (16 s for the pip) and it silently ate the user's next wake
# word — measured 04.10.2026, two «компьютер» 8 s and 11 s after the reply were
# decoded and dropped before the third one got through 28 s later.
_ECHO_TAIL_S = 3.0

# How long after playback END our own voice could still be coming back at the
# microphone. `_is_echo` refuses to believe a correlation past this, which is
# what stops room noise from being counted as our own speech out of a stale
# ring buffer (see the docstring there). Both rooms play over /play_audio with
# the WebRTC session off, so the echo is immediate; the 3-40 s late return
# that once justified a wide lag sweep belonged to the ONVIF backchannel, which
# is no longer in the path. 8 s is deliberately generous for that immediate
# return rather than tight.
_ECHO_HORIZON_S = 8.0

# Same-breath debounce: «...компьютер, да, компьютер, выключи свет» must fire
# ONCE, because a second `_fire_wake()` clears `_vad_speech_buf` and throws
# away the command being collected. This replaces `_wake_detected` as the
# firing guard — a wake word must always be able to re-arm the interaction,
# which is the entire point of having one.
# Measured 06.10.2026 14:36: the wake fired at 14:36:48.964 and the decoder
# decoded «компьютер» AGAIN from the same word's tail at 14:36:51.582 — 2.62 s
# later — because the trigger lands in the middle of the word and the tail is fed
# to the fresh recogniser. The guard has to cover the whole word's tail (~2.7 s),
# not a fixed short moment, or the second fire runs `_fire_wake` again and clears
# the command being collected — the exact failure this guard exists to prevent.
_WAKE_REARM_DEBOUNCE_S = 3.0

# Timer regex — Russian voice commands for setting a kitchen timer.
# Matches: «поставь таймер на 5 минут», «таймер на 10 минут», «таймер на 30 секунд»,
# «таймер на 1 час 20 минут», «установи таймер на 2 минуты», «таймер на тридцать
# секунд», «таймер на полчаса», «таймер на час», etc. Both digits and Russian
# number words are accepted. The leading verb is optional: «таймер на 5 минут»
# works without «поставь».
_NUMBER_WORDS = {
    # Units
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    # Teens
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19,
    # Tens
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    # Hundreds
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}

_WORD_NUM_RE = r"(?:\d+|" + "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True)) + r")"

_RE_TIMER = re.compile(
    r"""(?xi)\b
        (?:поставь|установи|заведи|включи|запусти)?\s*
        (?:таймер(?:а|у)?\s*)?
        (?:на\s+)?
        (?:
            (?P<hours>{word})\s*(?:час|часа|часов)\s*
            (?:\s*(?P<minutes>{word})\s*(?:минут|минуты|минуту))?\s*
            (?:\s*(?P<seconds>{word})\s*(?:секунд|секунды|секунда))?
          |
            (?P<minutes2>{word})\s*(?:минут|минуты|минуту)\s*
            (?:\s*(?P<seconds2>{word})\s*(?:секунд|секунды|секунда))?
          |
            (?P<seconds3>{word})\s*(?:секунд|секунды|секунда)
          |
            \s*час
          |
            \s*полчаса
        )
        \s*$
    """.format(word=_WORD_NUM_RE),
)

# How long the camera speaks the timer-done message before going back to standby.
_TIMER_SPEAK_DELAY_S = 0.5


def _word_to_int(word: str) -> int:
    """Convert a Russian number word (or digit string) to an integer. Handles
    single words and simple compounds like «тридцать пять»."""
    word = word.strip()
    if word.isdigit():
        return int(word)
    total = 0
    for part in word.split():
        total += _NUMBER_WORDS.get(part, 0)
    return total


def _parse_timer_seconds(text: str) -> int | None:
    """Parse a Russian timer phrase into total seconds, or None if not a timer."""
    m = _RE_TIMER.search(text)
    if not m:
        return None
    text_norm = text.strip().lower()
    # "час" without a number = 1 hour; "полчаса" = 30 minutes.
    # These match as alternatives without named groups, so all groups are None.
    if m.group("hours") is None and m.group("minutes") is None and m.group("seconds") is None:
        if "полчаса" in text_norm:
            return 1800
        if "час" in text_norm:
            return 3600
    hours = _word_to_int(m.group("hours") or "0")
    minutes = _word_to_int(m.group("minutes") or m.group("minutes2") or "0")
    seconds = _word_to_int(
        m.group("seconds") or m.group("seconds2") or m.group("seconds3") or "0"
    )
    total = hours * 3600 + minutes * 60 + seconds
    return total if total > 0 else None


# The wake pip: the house's own sound when one is installed, else the
# original two-tone "di-ding". The file is raw s16le mono at TTS_PLAY_RATE
# (converted once with ffmpeg).
_ATTENTION_SOUND = "/app/config/sounds/attention.pcm"
_ATTENTION_PCM_CACHE: dict[int, bytes] = {}


def attention_pcm(sr: int) -> bytes:
    """PCM of the wake pip at `sr` (cached: this runs on every wake)."""
    cached = _ATTENTION_PCM_CACHE.get(sr)
    if cached is not None:
        return cached
    try:
        with open(_ATTENTION_SOUND, "rb") as fh:
            pcm = fh.read()
    except OSError:
        pcm = b""
    if not pcm:
        n = int(sr * 0.4)
        t = np.arange(n) / sr
        # Clear two-tone "di-ding" so the wake is unmistakable even in a
        # noisy corridor (a single short 880Hz blip was easy to miss).
        tone = (
            np.where(
                t < 0.2,
                np.sin(2 * np.pi * 988 * t),
                np.sin(2 * np.pi * 1319 * (t - 0.2)),
            )
            * 0.5
        )
        fade_n = int(sr * 0.03)
        env = np.ones(n)
        env[:fade_n] = np.linspace(0, 1, fade_n)
        env[-fade_n:] = np.linspace(1, 0, fade_n)
        pcm = ((tone * env) * 32767).astype(np.int16).tobytes()
    _ATTENTION_PCM_CACHE[sr] = pcm
    return pcm


# Minimum gap between two attention pips. It was 15 s and it produced a measurable
# cascade, measured 06.10.2026 18:21 UTC on the kitchen:
#
#     18:21:16 VOSK WAKE   attention pip skipped: 3.2s left of the limit
#     18:21:19 VOSK WAKE   attention pip skipped: 0.0s left of the limit
#     18:21:23 VOSK WAKE   attention pip
#
# The user repeated the wake word because the room gave NO confirmation, three
# wakes fired in nine seconds, and the third utterance collected «Почему ты
# пиздишь, что не включил кофеварку?» and sent THAT to the router as a command.
# **A limit on the confirmation is a limit on the user's retries.**
#
# What 15 s was really protecting against — two pips from one utterance — is
# already blocked upstream by `_WAKE_REARM_DEBOUNCE_S`, at the decoder, where the
# second wake is refused instead of its beep being hidden. So the pip limit only
# has to sit above that, and **every distinct wake gets feedback.**
_ATTENTION_MIN_GAP_S = 3.5
# How long the acknowledgement pip WAITS before deciding whether it may sound.
#
# The pip is scheduled by the wake word, and the user says the command right
# after the wake word — so the pip lands on the command unless it waits and
# looks. Measured 20.10.2026 17:03, `camera-corridor1`: the pip was requested
# 8 ms before the user's command started, and the buffer it produced held the
# beep (988/1319 Hz, at the rail) and no speech at all — Whisper answered
# «выключи» to a two-tone beep, and the room then spoke about the coffee
# maker. A wait of 0.8 s is enough for that command to become visible.
_ATTENTION_SPEECH_GUARD_S = 0.8
# The confirmation pip must stay short: a long melody keeps the room muted
# (_speaking_until, _feed_audio drops every mic chunk while it's set) and its
# echo reference can suppress the next «компьютер». Cap playback so the pip is
# an acknowledgement, not a blockade of the room.
_ATTENTION_PIP_MAX_S = 0.6
# Lines the room may say after a bare address word. Rotated, never random:
# `random.choice` can pick the same line twice in a row, which reads as a bug.
# Short (TTS cost), no question mark (the player would open a follow-up window)
# and no wake word (the decoder would hear a fresh address in our own reply).
# Two fires of ONE spoken word were measured 7-20 s apart (21.10 08:38 and
# 22.10 07:38). Varying the wording does not help if the room says three lines
# for one address, so a repeat inside this window is ignored. A real second
# address still gets the wake word's other effects; only the cosmetic line is
# held back.
_WAKE_ACK_MIN_GAP_S = 20.0
# Each line is at most three short words. `_speak_pcm` mutes the microphone for
# the whole clip: a 2.2 s «Жду ваших указаний, капитан.» at 20:11.2026 swallowed
# the command the user started immediately after hearing the acknowledgement.
# A beat is enough to say "I heard you"; the answer is the real confirmation.
_WAKE_ACK_PHRASES = (
    "Слушаю.",
    "На связи.",
    "Я тут.",
    "Принято.",
    "Говорите.",
    "Жду.",
    "Слушаю вас.",
    "Готов.",
    "Да, я тут.",
    "Начеку.",
    "К вашим услугам.",
    "Принято, шеф.",
    "Слушаю, капитан.",
)

# Dobbi (the house-elf from «Гарри Поттера»): his own lines — «Добби
# слушает!», «Добби свободен!», «Добби рад помочь». Short and without
# a question mark: an acknowledgement must not drown the command or open
# a follow-up window.
DOBBI_ACK_PHRASES = (
    "Добби слушает{h}!",
    "Домовой рад помочь{h}!",
    "Домовой свободен{h}!",
    "Домовой ждёт{h}!",
    "Домовой на связи{h}!",
)

# Emergency stop word (13.12.2026): ONE word, no synonyms — «молчи»,
# «хватит» and friends stay ordinary commands. A bare «заткнись» in any room
# cancels the current dialogue on ALL cameras (see `_emergency_stop_all`),
# because the accidental-wake cascade it kills is house-wide: the room that
# woke is rarely the room that can hear the human shouting at it.
STOP_WORD = "заткнись"
_STOP_TOKENS = frozenset({STOP_WORD})
_STOP_COOLDOWN_S = 3.0
# VAD backlog above which the stop matcher stops competing for the
# consumer: the wake matcher keeps its full-rate feed, the auxiliary stop
# feed skips chunks (14.12.2026 — host saturation starved every consumer
# at once and the queue shed chunks mid-word).
_STOP_FEED_MAX_QSIZE = 8
# The offended confirmation. No wake token and no stop token inside (the
# room's own echo must not re-wake or re-stop itself), no question mark (a
# question would open a follow-up window), feminine/masculine by persona —
# the same split the two ack pools above already make.
_STOP_CONFIRM_PHRASE = "Поняла. Умолкаю."
_STOP_CONFIRM_PHRASE_DOBBI = "Понял. Умолкаю."


def _is_stop_command(cmd: str) -> bool:
    """True when the post-strip command is exactly the emergency word."""
    return bool(cmd) and cmd.strip().strip(" .,!?-").lower() == STOP_WORD
# How many chunks of the 1.9 s wake window must be at least as loud as the
# energy bar. Measured 21.10.2026 in the corridor, on the decoder's own input
# (12 chunks of 160 ms):
#
#     щелчок   громких=1    пик=32768   <- the false-wake class
#     шум      громких=5    пик=10981   <- the decoder did NOT read a word here
#     room    loud=6-8  peak=3396      <- likewise
#     WORD    loud=9-10 peak=23830-32767   (the log, 08:38)
#
# A word is MANY loud chunks and a click is ONE, and the PEAK cannot tell them
# apart: a click is a sample-wide transient whose peak is on the rail, so it
# passes any peak-based bar. The two false wakes on 20.10.2026 18:48 were
# exactly the click class.
#
# **3, and not 6.** The corridor's word measures 9-10 because that room's
# microphone draws it out over 1.5 s, but a NORMAL «компьютер» is ~0.7 s, which
# is 4-5 chunks of 160 ms — a bar of 6 would refuse the living room's wake. The
# measured click is ONE chunk, so 3 rejects it with a 3x margin and keeps a
# normal word with 1.3x. The bar is low on purpose: the peak guard above it
# already refuses a dead microphone, and the decoder still has to READ a word
# before any of this matters.
_WAKE_MIN_LOUD_CHUNKS = 3
# «Добби» is TWO syllables against «компьютер»'s four. Measured 24.11.2026 in
# the living room: a decoded «добби» with loud=2/3 was refused as "silence"
# while the next one with loud=10/12 fired. A click is still ONE loud chunk, so
# bar 2 keeps the click guard and fits a short word spoken at a normal level.
_DOBBI_MIN_LOUD_CHUNKS = 2
# A 2-word streaming commit is safe ONLY when it contains a command verb.
# Measured 25.11.2026: with min_words=2 LocalAgreement commits «добби какая»
# at 2.4 s for a weather question; dispatched as a forced prefix, the bare
# «какая» escalates to complex_logic for 25 s and asks a clarification. A
# 3+ word prefix is already long enough to be a question/command on its own,
# so it keeps the balcony/entrance1 behaviour unchanged.
_STREAM_COMMAND_VERBS = frozenset({
    "включи", "выключи", "включить", "выключить", "включите", "выключите",
    "поставь", "открой", "закрой", "сделай", "переключи", "перезапусти",
    "погаси", "запусти", "останови", "обнули", "сними",
})
# How long the rate heal may be deferred while the user is talking.
#
# The heal restarts the audio pipeline, and a restart in the middle of a
# sentence destroys the command — measured 20.10.2026 18:48, `camera-corridor1`,
# where the word was cut in half and then decoded three times. The cap exists
# because a room that is truly dead must still recover on its own.
_HEAL_DEFER_MAX_S = 30.0
# After a successful heal re-register the new producer needs time to
# stabilise (14.12.2026, entrance1: counting starved windows during that
# minute re-triggered DELETE+PUT, which interrupted delivery again — a
# self-sustaining loop of 109 STARVED + 38 AUDIO DEAD in one day). Rate
# windows inside the grace neither count an attempt nor heal.
_HEAL_GRACE_S = 90.0

# How many `/play_audio` POSTs may be outstanding for one room at once.
#
# Measured 16.10.2026 on the kitchen, whose link carries the stream at 15-36% of
# real time: a 2.71 s clip took 7.01 s (x2.6) and a 5.54 s clip took 21.21 s
# (x3.8), so the player sat inside `_speak_pcm` for the whole of each POST while
# the camera was still busy with the PREVIOUS sentence. Two in flight is enough
# to keep the speaker fed; more than that turns a slow link into a pile-up, and
# the camera would be asked for audio it is already failing to play.
_MAX_OUTSTANDING_PLAY_POSTS = 2

# How long after the clip the camera speaker may still be sounding. /play_audio
# returns as soon as the body is uploaded and the box then plays it in real
# time, so the margin only has to cover the upload and the duration rounding.
#
# This used to be 3.0 s and it was the reason a follow-up did not work: the mute
# outlived the answer by three seconds, so the beginning of the user's next
# sentence was discarded before Whisper ever saw it (measured 05.10.2026 19:24 —
# utterance started at 19:24:27.2 with the mute ending at 19:24:27.3, Whisper
# empty). Recognising our own returning audio is `_is_echo`'s and
# `_echo_of_reply`'s job, not this timer's.
_SPEAKER_SETTLE_S = 0.3

# How early the camera can possibly start making noise, once the request body
# begins arriving. Small and deliberately so: it exists to cover the gap between
# "we called /play_audio" and "audio is actually in the room", not to be a guard.
_TTS_START_GUARD_S = 0.25

# Chunks of audio kept BEFORE the VAD confirms speech, seeded into the utterance
# when it opens. 160 ms each, so 8 is 1.28 s.
#
# The VAD needs 3 speech frames inside a 6-frame sliding window to call an onset,
# which is up to 0.96 s — and until now every chunk in that window was discarded.
# For a wake-word turn this is invisible, because the wake clears the buffer and
# the command then starts from silence. For a follow-up it is fatal: «а теперь
# выключи» is ~1.3 s, so most of it can be thrown away before the buffer opens,
# and the measured result was an utterance containing no speech at all
# (raw_rms=496 — the room and nothing else).
#
# Overlapping the onset is exactly what a pre-roll is for, and it costs 20 kB.
# The 7 s duration cap now counts the pre-roll as part of the utterance, so it
# fires after 7 s of accumulated audio instead of 7 s of post-onset audio; that
# leaves 5.7 s of speech, still well above the 3.5 s at which Whisper starts
# chopping sentences (measured 04.10.2026).
_PREROLL_FRAMES = 8

# How much of the ALREADY-COLLECTED audio survives a wake word. A streaming
# decoder confirms «компьютер» only after the word is over, so a one-breath
# «компьютер, включи свет» has the command in the buffer BEFORE the fire.
# Measured 24.11.2026 12:41 MSK: the VAD opened speech 0.5 s before the wake,
# the buffer was cleared, and Whisper received only the wake tail as «кан» —
# an L2 turn of ~55 s to switch one lamp. 2 s holds the whole fast phrase;
# bounded so a room that never reports silence cannot hand Whisper minutes of
# noise. 16 kHz s16le = 32000 B/s.
_WAKE_KEEP_BEFORE_S = 2.0

# A wake word decoded without this much energy anywhere near it is a decoder
# artefact. See CameraConfig.wake_min_peak for the measurement.
#
# Measured 06.10.2026 on BOTH sides, which is what makes the number defensible:
# 60 s of living-room ambient with nobody in the room gives chunk peak median
# 1148, p99 1660, MAX 2316; real speech from the recorded utterances gives
# (per 1.9 s window) p10 1579, p25 5024, median 11250. The four ambient decodes
# the gate refused measured 1106/1452/2076/2324 — i.e. every one of them was the
# loudest ambient chunk there is. So 3000 clears the measured ambient ceiling by
# 30 % and sits well under speech.
#
# The error this is allowed to make is asymmetric and deliberately so: a refused
# real wake is recoverable (the user says it again), while a false wake opens a
# 60 s window in which the room answers its own television. Do not lower it
# toward the ambient ceiling without a new measurement of both sides.
_WAKE_MIN_PEAK = 3000

# The gate reads the LOUDEST chunk of the last N, not the trigger chunk alone.
# «компьютер» spans ~10 chunks at the 160 ms hop, so a single chunk is a sample
# from an arbitrary point in the word. Measured effect of the window on the same
# recordings: speech median 5259 -> 11250 (p25 2912 -> 5024) while the ambient
# ceiling does not move at all (2316). ~1.9 s, which covers the whole word.
_WAKE_PEAK_WINDOW = 12

# Hard cap for the vosk debug dump, in megabytes. 16 kHz mono int16 is 32 kB/s,
# so 64 MB is ~33 minutes per room — far more than the question needs, and
# small enough that a forgotten flag cannot fill the log volume.
_VOSK_DUMP_CAP_MB = 64
_VOSK_DUMP_CAP_BYTES = _VOSK_DUMP_CAP_MB * 1024 * 1024

# Bounds for telling the wake word's own audio from the command after it.
# Measured 06.10.2026 and tightened 23.11.2026; see _is_wake_word_alone.
_WAKE_ALONE_MAX_ONSET_S = 0.9   # wake word alone began 0.73 s after the wake
# 23.11.2026, livingroom: the pause endpoint closed 1.5 s after the wake on a
# 1.6 s buffer that held 0.4 s of speech and 1.2 s of room floor — the gap AFTER
# the word. Whisper read the tail as «спят» and the room escalated to L2 for
# 101 s instead of running the command. Real commands ended 2.39/3.10 s after
# the wake (06.10), so the end bound separates the two; 2.0 keeps both measured
# wake-only shapes and excludes both measured commands.
_WAKE_ALONE_MAX_SINCE_S = 2.0
_WAKE_ALONE_MAX_DUR_S = 1.8     # 1.12/1.6 s for the word, 1.68 s for a command

# Raw peak an utterance must reach to count as the USER inside a follow-up window
# (one opened by our own reply, with no wake word spoken).
#
# Measured 05.10.2026 19:24-19:26 in the living room, same session, same room:
# the user's own two commands both peaked at 32767 (the rail), while six
# television utterances peaked at 16074, 12348, 10792, 6021, 5626, 4625 and
# 4130. 24000 sits in that gap with margin on both sides. 0 disables the gate,
# which restores the old behaviour of answering anything said in the window.
_FOLLOWUP_MIN_PEAK = 24000

# How many consecutive turns may be answered from a window opened by our own reply
# before the wake word is required again. 2 lets a real two-step question
# ("what time?" -> "and in Berlin?") finish; a cascade is unbounded by definition,
# so any small number terminates it.
_FOLLOWUP_CHAIN_MAX = 2

# Pause before re-offering the WebRTC session, doubling up to the max. This is
# not politeness, it is the fix: an un-answered offer still makes go2rtc rebuild
# the stream producer, and the abandoned session is what filled the camera's
# send queue to 193 kB and blocked majestic (HTTP 14 s, no RTSP) — measured
# 05.10.2026. Retrying every 24 s produced 7 offers in 12 min; the same session
# connected within 90 s of a gateway restart.
_WEBRTC_BACKOFF_MIN_S = 15.0
_WEBRTC_BACKOFF_MAX_S = 300.0

# After this many CONSECUTIVE unanswered offers the supervisor stops offering for
# `_WEBRTC_GIVEUP_RETRY_S`. Measured 05.10.2026: the living-room camera wedged
# because go2rtc's producer was rebuilt per offer and an abandoned one left the
# camera's send queue at 193 kB, blocking its single-threaded majestic (HTTP
# 11-15 s, no RTSP). Backing off to a 5-minute cap only made that less likely, not
# impossible — and a session that has never been answered is not going to start
# answering. It exists solely as a playback fallback, so its absence costs the
# fallback and nothing else: audio arrives over RTSP regardless.
_WEBRTC_GIVEUP_ATTEMPTS = 4
_WEBRTC_GIVEUP_RETRY_S = 900.0

# How loud a frame must be, relative to the utterance anchor, to count as
# SPEECH rather than as background. The pause test uses the windowed percentile
# above (a responsive question: has the speaker stopped?); this one is about
# whether the utterance contains speech at all, and it must survive a long
# silence — hence the utterance-scoped anchor in _PauseEndpoint.
_ANCHOR_FRAC = 0.5

# How we get audio ONTO the camera speaker. Two paths, and the difference is
# not cosmetic:
#
# 1. `/play_audio` (PREFERRED) — a plain HTTP POST of raw mono s16le PCM with
#    the rate in the Content-Type:
#       curl -u root:PW -X POST --data-binary @x.pcm \
#            -H 'Content-Type: application/octet-stream;rate=48000' \
#            http://<cam>/play_audio
#    (OpenIPC wiki, "How to play audio file on camera's speaker over
#    network".) Straight into the speaker at the right rate — measured
#    03.10.2026: a 1000 Hz tone comes back at 1000 Hz and speech F0 239 Hz in
#    / 235 Hz out, in real time.
#
# 2. The go2rtc ONVIF backchannel via the WebRTC sendonly track (FALLBACK) —
#    broken on this firmware. The camera advertises exactly ONE codec:
#       m=audio 0 RTP/AVP 0 / a=rtpmap:0 PCMU/8000 / a=sendonly
#            / a=control:audio-backchannel
#    ...and then plays that 8 kHz stream at 48 kHz, so everything comes out
#    ~6x too fast ("пищит как бурундук"). Measured with a tone: 1000 Hz sent,
#    6000 Hz heard by the camera's own microphone. Pre-stretching by 6 fixes
#    the pitch but makes every reply take 6x longer to play, so it is not
#    usable for dialogue — hence /play_audio above.
#
# Audio OUTPUT also requires the ONVIF AudioOutput to be enabled on the cam;
# until it is, /play_audio returns 200 but nothing is heard.



# --- Echo guard: what counts as "the room heard itself" -------------------
#
# Measured 11.10.2026 14:24:34, and the reason these are two numbers and not
# one: the user said «выключи свет в гостиной» from the corridor and a Jaccard-
# only test (>= 0.5) matched it against a reply about the same lamp, because
# «свет», «в» and «гостиной» are shared BY CONSTRUCTION whenever a person and
# the assistant talk about the same object. The command was discarded and the
# room said «Да?».
#
#   containment  0.75  measured real command  -> must NOT pass
#   jaccard      0.50  measured real command  -> must NOT pass
#   containment  0.86  a garbled echo (1 of 7 tokens lost) -> MUST pass
#
# Containment alone would accept «свет в гостиной» against any long reply about
# the living room, so Jaccard is kept as the second condition.
_ECHO_CONTAINMENT_MIN = 0.8
_ECHO_JACCARD_MIN = 0.6

# Default for `CameraConfig.echo_repeat_horizon`. See the field's comment for
# the measurements behind it: the guard existed for a 15-25 s speaker delay and
# had no timer, so it discarded commands spoken 9 and 15 minutes later.
_ECHO_REPEAT_HORIZON_S = 45.0
# The 45 s horizon belongs to the REPLY guard (a late ONVIF backchannel return).
# Reusing it for "the user said the same thing twice" dropped a real repeat
# 9 s after the first command on 24.11.2026, while HA's relay acted 185 s later.
# A duplicate STT of one utterance only needs a couple of seconds here.
_REPEAT_DEBOUNCE_S = 3.0



def _echo_of_reply(norm: str, reply_norm: str) -> bool:
    """True if `norm` is the echoed TTS reply `reply_norm`.

    The camera speaker plays our own reply, so Whisper transcribes it
    ~verbatim. A high token-overlap means the incoming transcript is the echo
    of what we just said, not a real user command.

    **Jaccard alone DISCARDS REAL COMMANDS. Measured 11.10.2026 14:24:34:** the
    user said «выключи свет в гостиной» from the corridor, Whisper transcribed it
    correctly, and this function threw it away as the echo of a reply that was
    *about the same lamp* — so the two texts shared «свет», «в» and «гостиной»
    by construction, purely because the user and the assistant were discussing
    the same object. The command was lost and the room said «Да?» instead.

    So two conditions, not one:
      * **containment** — how much of the TRANSCRIPT is inside the reply. A true
        echo is our own sentence coming back, so nearly all of it is there; a
        real command adds a word the reply never said («выключи» against a reply
        that said «включить»). Measured case: 3 of 4 tokens = 0.75, which must
        NOT pass.
      * **Jaccard** — kept, but stricter. It is what stops a two-word transcript
        like «свет в гостиной» from matching a long reply it merely shares
        vocabulary with (0.33 there), which containment alone would accept.

    The defaults are tuned so a garbled echo (one Whisper substitution out of
    seven tokens → containment 0.86, Jaccard 0.86) is STILL an echo, while the
    measured real command is not.
    """
    if not norm or not reply_norm:
        return False
    a = set(norm.split())
    b = set(reply_norm.split())
    if not a or not b:
        return False
    inter = len(a & b)
    containment = inter / len(a)
    jaccard = inter / len(a | b)
    return containment >= _ECHO_CONTAINMENT_MIN and jaccard >= _ECHO_JACCARD_MIN


def _echo_replies_this_soon(now: float, spoken_at: float, horizon: float) -> bool:
    """Is `spoken_at` recent enough for a reply to still be the echo?

    **NEITHER echo guard had this, and both need it.** `_echo_of_reply` is pure
    text similarity: it takes no time input at all, so its verdict on a sentence
    spoken an hour later is identical to its verdict on one spoken during
    playback. The transcript-level anti-loop check had the same hole, and it is
    the one that actually cost a command — measured 14.10.2026, the corridor
    said «включи свет», and nine minutes later the SAME sentence was dropped as
    «Echo repeat» with the reply nine minutes old. A guard that cannot tell
    "the user said that again" from "the microphone replayed that" is not an
    echo guard.
    """
    if not spoken_at:
        return False
    return (now - spoken_at) < horizon


logger.setLevel(logging.INFO)
logging.getLogger("aiortc").setLevel(logging.WARNING)
# aioice is NOT a child of "aiortc" — it is its own top-level logger, so the
# line above never touched it. Measured 04.10.2026 21:31: one gateway restart
# produced 1059 lines of `aioice.ice - Check CandidatePair(...) FAILED` in a
# single minute, 80% of the container's entire log volume, while the ICE storm
# is only a startup burst (zero aioice lines in the 14 minutes after ICE
# connected). Every (re)connect pays it again, so it is log noise that hides
# the lines that matter, not a steady CPU cost.
logging.getLogger("aioice").setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.INFO)
_r = logging.getLogger()

# The durable host-side file, wired here as well as in `main._install_durable_log`
# because THE TWO DO NOT MEET on their own. The camera lines — every wake,
# every utterance, every level reading, i.e. the whole of what this file is for —
# are written by the standard library `camera` logger with `propagate = False`,
# so a loguru sink in `main` receives none of them. Measured 11.10.2026: with the
# sink installed, `docker logs` showed a live audio path while the file stayed
# frozen at its startup lines. Two logging libraries, one process, and the half
# that matters was going nowhere.
#
# So the file handler is added HERE, on the standard-library side, and it is
# shared with the root logger's own handler below so one file covers both.
_LOG_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s:%(lineno)d - %(message)s"


def _durable_file_handler():
    """A FileHandler on `GATEWAY_LOG_DIR`, or None.

    Deliberately best-effort and importable from `main`: the directory is created
    once here, and `main` only adds the loguru sink for its own records.
    """
    import os
    import sys

    log_dir = os.environ.get("GATEWAY_LOG_DIR", "").strip()
    if not log_dir:
        return None
    try:
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "gateway.log")
        # Same file as loguru's sink; both open in append mode, and rotation is
        # the sum of the two configured sizes, not a doubling.
        h = logging.FileHandler(path, encoding="utf-8")
        h.setLevel(logging.DEBUG)
        h.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        return h
    except Exception as e:  # a full or read-only disk must not take us down
        sys.stderr.write(f"durable log handler unavailable ({e!r})\n")
        return None


_durable = _durable_file_handler()
if _r.handlers:
    if _durable is not None:
        _r.addHandler(_durable)
else:
    _rh = logging.StreamHandler()
    _rh.setLevel(logging.DEBUG)
    _rh.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    _r.addHandler(_rh)
    if _durable is not None:
        _r.addHandler(_durable)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setLevel(logging.DEBUG)
    _h.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(_h)
    if _durable is not None:
        # Direct, not via propagation: `propagate` is off on the next line, so
        # the root handler would otherwise never see a camera record at all.
        logger.addHandler(_durable)
logger.propagate = False


# --- TTS synthesis: how many attempts, and how long between them ---------
#
# Measured 11.10.2026 across the `edge-tts` container's life: 25 HTTP 500 out of
# 776 requests — 3.2%, i.e. one reply in thirty lost its text and the room spoke
# the apology («Простите, голос сейчас не получился.») INSTEAD of the answer.
# The upstream cause is `edge-tts`'s websocket handshake to Microsoft being
# rejected (`WSServerHandshakeError: 403`), which its handler surfaces as a 500;
# the next request ~0.5 s later succeeded every time it was checked.
#
# Two attempts, not more: the evidence supports "the next one works", and a
# longer ladder would mean a longer silence before the apology on a TTS that is
# genuinely down.
_TTS_ATTEMPTS = 2
_TTS_RETRY_S = 0.5

# Backstop grace over a backend's own total timeout (13.12.2026 wave 2.2):
# _call_backend waits at most total_timeout + this margin, so a hung
# backend can never wedge the turn (and _processing_utterance) forever.
_BACKEND_CALL_MARGIN_S = 30.0

# Bounded VAD work queue (13.12.2026 wave 2.4): 64 chunks ~= 10 s of audio.
# Processing slower than realtime drops OLDEST chunks (counted in the
# diar's vadq=) instead of accumulating pending tasks forever.
# Raised 64 -> 256 (14.12.2026): under host saturation (loadavg 21) the
# consumer fell behind in bursts and drop-oldest punched holes straight
# through wake words — the kitchen decoder never got a contiguous word
# (offline replay of the same stream decodes fine). 256 chunks ~= 20 s of
# burst absorption (~0.7 MB/room); drop-oldest remains the backstop.
_VAD_QUEUE_MAX = 256

# --- streamed long sentences (10.11.2026, coqui /v1/audio/speech/stream) ---
#
# XTTS whole-file synthesis on these GPUs is RTF ~1.14 with NO first sound
# until the whole sentence is done (measured 46 chars -> 8.63 s audio ->
# 9.8 s wall). `inference_stream(stream_chunk_size=60)` emits a ~2.74 s chunk
# every ~3.65 s (RTF 1.33) — chunky, NOT continuous, which is why a 1-chunk
# lead would gap at 2.74 s. The lead below is TWO chunks of audio: it drains
# at ~0.9 s per produced chunk, so it stays positive for ~22 s of audio at
# RTF 1.33. Longer sentences may tail-gap; the relay logs it, it does not
# hide it.
_TTS_STREAM_LEAD_S = 5.5
# A stream that delivers nothing for this long is dead: what was already
# relayed keeps playing, the turn completes as truncated.
_TTS_STREAM_STALL_S = 20.0
# Crossover between the whole-file and the streamed path, in characters.
# Derived from the measured 46-char sentence (whole-file RTF 1.14 x 0.19
# s/char vs ~7.3 s to first streamed sound): below this the whole-file path
# through the prefetch overlap is cheaper AND it hits the server-side PCM
# cache, above it the streamed first sound wins.
_TTS_STREAM_MIN_CHARS = 32


class AIVoiceOutputTrack(MediaStreamTrack):
    """aiortc sendonly track that plays TTS PCM to the camera speaker.

    recv() pulls the next queued frame (or a pre-built silence frame when
    the queue is dry) and paces it against the RTP clock, so go2rtc sees a
    steady 20 ms stream instead of bursts. Writers use queue_frame(),
    which blocks when the buffer is full rather than dropping audio.
    """

    kind = "audio"

    def __init__(self, sample_rate: int = TTS_PLAY_RATE):
        super().__init__()
        self._sample_rate = sample_rate
        # Buffer for ~10 seconds of audio. If the queue fills up, the
        # writer waits (backpressure) instead of dropping frames.
        self._queue: asyncio.Queue[av.AudioFrame] = asyncio.Queue(maxsize=500)
        self._timestamp = 0
        self._start: float = 0.0

        self._frame_samples = max(sample_rate * 20 // 1000, 160)
        silence_pcm = b"\x00\x00" * self._frame_samples
        self._silence_frame = self._pcm_to_frame(silence_pcm, sample_rate)
        self._frame_count = 0
        self._last_real_recv: float = 0.0
        # Duration (seconds) of the last queued playback; the mic echo-guard
        # holds closed only as long as the playback itself (beeps are short,
        # TTS replies long), instead of a blanket 10s that swallowed the
        # question spoken right after the wake beep.
        self._last_play_duration: float = 0.0

    def _pcm_to_frame(self, pcm: bytes, sample_rate: int) -> av.AudioFrame:
        """Wrap raw s16le mono PCM into a PyAV AudioFrame for the WebRTC track."""
        samples = len(pcm) // 2
        frame = av.AudioFrame(
            format="s16",
            layout="mono",
            samples=samples,
        )
        frame.sample_rate = sample_rate
        frame.planes[0].update(pcm)
        return frame

    async def recv(self):
        try:
            frame = self._queue.get_nowait()
            self._frame_count += 1
            self._last_real_recv = time.time()
            if self._frame_count <= 3 or self._frame_count % 500 == 0:
                logger.info(
                    f"AIVoiceOutputTrack: real frame #{self._frame_count}, queue={self._queue.qsize()}"
                )
        except asyncio.QueueEmpty:
            frame = self._silence_frame

        if self._timestamp == 0:
            self._start = time.time()

        # Strict frame pacing for WebRTC (RTP clock)
        wait = self._start + (self._timestamp / self._sample_rate) - time.time()
        if wait > 0:
            await asyncio.sleep(wait)

        frame.pts = self._timestamp
        frame.time_base = fractions.Fraction(1, self._sample_rate)
        self._timestamp += frame.samples
        return frame

    async def queue_frame(self, pcm: bytes, sample_rate: int = TTS_PLAY_RATE):
        # We use `await put` so long TTS replies never overflow the track
        # and drop words in the middle of a sentence.
        frame = self._pcm_to_frame(pcm, sample_rate)
        await self._queue.put(frame)

    def queue_seconds(self) -> float:
        return self._queue.qsize() * (self._frame_samples / self._sample_rate)

    def echo_active(self) -> bool:
        if self._queue.qsize() > 0:
            return True
        # WebRTC/go2rtc buffers return the camera's own speaker echo back
        # with 8-15s delay, in ~3s bursts. Hold the mic closed for the full
        # playback duration plus a long tail so the delayed echo of the END
        # of the clip is still suppressed (prevents the wake model from
        # re-triggering on its own TTS and looping).
        hold = min(15.0, self._last_play_duration + 0.3)
        return time.time() - self._last_real_recv < hold

    def stop(self):
        pass


_HAS_QUESTION_RE = re.compile(r"[?？]")


def _is_question_reply(reply: str) -> bool:
    """Does this spoken line expect the user to answer?

    A question mark is the common case, but an explicit request to repeat is a
    question in disguise: «Не расслышала действие. Повторите команду,
    пожалуйста.» has no «?», yet the follow-up window MUST open after it.
    Measured 26.11.2026 20:50 in the living room: the user repeated the command
    and nothing was transcribed because no window had been opened.
    """
    t = (reply or "").strip()
    if _HAS_QUESTION_RE.search(t):
        return True
    low = t.lower()
    if "повтори" in low and "пожалуйст" in low:
        return True
    # 27.11.2026 02:22 MSK: the brain asked the user to SPECIFY the question
    # («…уточни, что именно ты спрашиваешь») without a question mark. The room
    # stayed deaf afterwards for the same reason as the repeat request did.
    # «уточню» (I will check) is deliberately not a match — it is a statement.
    return "уточни" in low or "поясни" in low

# Module level, not a class attribute: `_speak` reads it as a BARE name, and
# a class-body assignment is invisible to that lookup (bare names in a method
# go local → global → builtin, never class attrs). Shipped 13.11.2026 as a
# class attribute, so every /api/camera/tts call died with
# `name '_TIME_RE' is not defined` inside the fire-and-forget task — logged
# by the done-callback only, the HTTP answer still said "sent". Found
# 15.11.2026 by the balcony room's first probe.
_TIME_RE = re.compile(r"Сейчас\s+\d{1,2}:\d{2}(:\d{2})?")

# ---------------------------------------------------------------------------
# Cross-camera arbitration.
#
# Cameras overlap acoustically (a voice in the living room is clearly audible
# in the corridor), so one spoken phrase wakes several sessions at once and
# each would answer over the others. Every session registers a claim carrying
# its RAW mic level (untouched by per-stream AGC, so it is a proximity proxy:
# the nearest microphone clips highest). After a short grace window the
# loudest claim wins; losers stand down silently (no pip, no Nanobot call).
# ---------------------------------------------------------------------------
_ARB_STATE: dict = {"claims": {}, "sent": {}, "cmd_sent": None}
# stream -> (timestamp, mean_raw_peak of last ~2s). Cross-room loudness map
# used to veto "distant source" wakes: a camera that hears the wake word
# much quieter than another room is hearing a muffled through-the-wall
# copy, which this TTS-trained model scores HIGHER than close live speech.
_ROOM_PEAKS: dict = {}
_ARB_LOCK: asyncio.Lock | None = None


def _arbiter_set_owner(stream: str, level: float) -> None:
    """Mark `stream` as the camera currently owning the interaction."""
    _ARB_STATE["owner"] = {"stream": stream, "ts": time.time(), "level": level}
    # A new owner starts a fresh interaction: the previous owner's dispatched
    # command no longer protects it from a proximity steal.
    _ARB_STATE["cmd_sent"] = None


def _arbiter_owner_active(exclude: str, max_age: float = 45.0):
    """Return (other_owner_active, owner_level) if another camera is mid-dialogue.

    Ownership is advisory and time-limited: `max_age` (45s) must span one
    full question->answer exchange, after which a stale entry no longer
    blocks new wakes (e.g. if the owning session died mid-reply without
    calling _arbiter_clear_owner).
    """
    o = _ARB_STATE.get("owner")
    if not o:
        return False, 0.0
    if time.time() - o["ts"] > max_age:
        return False, 0.0
    if o["stream"] == exclude:
        # The owner asking about itself is never "busy elsewhere" — this is
        # what lets the owning camera run its own follow-up dialogue.
        return False, 0.0
    return True, float(o.get("level", 0.0))


# Every live camera session, for the emergency stop (13.12.2026): one
# «заткнись» heard in any room cancels the dialogue in all of them — the
# accidental-wake cascade plays out house-wide (owner answers, its reply
# opens follow-up windows, neighbours pick up the tail), so the kill has to
# be house-wide too. A WeakSet: sessions register in __init__ and vanish
# with the object, no unregister path to forget.
_ALL_CAMERA_SESSIONS: weakref.WeakSet = weakref.WeakSet()


def _emergency_stop_all(origin, reason: str = "transcript") -> bool:
    """Cancel the current dialogue on EVERY camera session.

    Synchronous on purpose: the matcher path reaches here from inside the
    VAD consumer (which holds `_vad_lock`), so nothing here may await — the
    cancellations land on the targets' next await points.

    The offended confirmation is scheduled on exactly one room: the origin
    if it had a dialogue, else the first room that did. Rooms that were
    idle stay silent — «Поняла» in chorus from six cameras is not a
    confirmation, it is the next episode.
    """
    sessions = list(_ALL_CAMERA_SESSIONS)
    if origin is not None and all(s is not origin for s in sessions):
        sessions.append(origin)
    had = []
    for s in sessions:
        try:
            if s._emergency_stop(reason):
                had.append(s)
        except Exception:
            logger.exception(
                f"[{getattr(s, 'stream_name', '?')}] emergency stop failed "
                f"for one room — continuing with the others"
            )
    # Origin first, then any cancelled room — skipping rooms whose
    # confirmation is disabled, so one muted room cannot silence the
    # confirmation house-wide (review finding, 13.12.2026).
    ordered = (
        [origin] if origin is not None and any(s is origin for s in had) else []
    ) + [s for s in had if s is not origin]
    confirmer = next(
        (s for s in ordered if getattr(s, "_stop_confirm", True)), None
    )
    if confirmer is not None:
        confirmer._schedule_stop_confirmation()
    return bool(had)


def _any_dialogue_active(*extra) -> bool:
    """True when any registered session (or an explicit extra) is in a
    dialogue: wake/follow-up window open or a turn task alive. Feeds the
    stop-matcher idle skip in `_feed_stop_matcher` (14.12.2026 CPU): with
    no dialogue anywhere a stop changes nothing, so the auxiliary
    recogniser is not fed at all — the wake feed is never skipped."""
    for s in list(extra) + list(_ALL_CAMERA_SESSIONS):
        if getattr(s, "_wake_detected", False):
            return True
        for attr in ("_player_task", "_utt_task"):
            t = getattr(s, attr, None)
            if t is not None and not t.done():
                return True
    return False


def _arbiter_clear_owner(stream: str) -> None:
    """Release the arbitration ownership only if `stream` currently holds it.

    Called when a winner goes back to standby or resets; ownership by a
    DIFFERENT camera is left untouched so a concurrent interaction is not
    silently stolen by a late reset.
    """
    o = _ARB_STATE.get("owner")
    if o and o.get("stream") == stream:
        _ARB_STATE["owner"] = None
        _ARB_STATE["cmd_sent"] = None


def _arbiter_mark_sent(key: tuple, stream: str) -> None:
    """Winner reports that it actually dispatched the command.

    Receipts are keyed by (arbitration bucket, stream) and expire after
    _SENT_TTL seconds; pruning happens here so the dict cannot grow
    without bound over a long uptime.
    """
    now = time.time()
    sent = _ARB_STATE["sent"]
    sent[(key, stream)] = now
    stale = [k for k, ts in sent.items() if now - ts > _SENT_TTL]
    for k in stale:
        del sent[k]


# How long a "winner dispatched" receipt stays meaningful. Must comfortably
# exceed the 2.2s fallback wait in CameraSession._cmd_fallback.
_SENT_TTL = 60.0


def _arbiter_sent_recently(key: tuple, stream: str, within: float = 3.0) -> bool:
    """True if `stream` reported a dispatch within the last `within` seconds.

    Falls back to a stream-only scan because the winner may hold a DIFFERENT
    bucket key than the loser that is asking (their claims landed in adjacent
    3s buckets but were merged into one verdict group). An exact
    (key, stream) lookup alone would miss such dispatches and trigger a
    bogus take-over of a command that was already answered.
    """
    now = time.time()
    ts = _ARB_STATE["sent"].get((key, stream))
    if ts and now - ts <= within:
        return True
    return any(
        s == stream and now - t <= within for (_k, s), t in _ARB_STATE["sent"].items()
    )


def _arb_lock() -> asyncio.Lock:
    """Lazily create the module-level arbitration lock.

    Built on first use because the lock binds to the event loop that
    creates it; constructing at import time would tie the arbiter to a
    loop that may not be the one uvicorn ends up running.
    """
    global _ARB_LOCK
    if _ARB_LOCK is None:
        _ARB_LOCK = asyncio.Lock()
    return _ARB_LOCK


async def _arbiter_submit(
    kind: str,
    stream: str,
    level: float,
    grace: float = 0.7,
    quality: float = 0.0,
    respect_owner: bool = False,
) -> tuple[bool, tuple, str]:
    """Register a claim and report whether `stream` won its group.

    `kind` separates concurrent event types ("wake" vs "cmd"). Claims land in
    coarse 3s time buckets; the verdict merges the bucket plus its predecessor
    and filters by recency, so groups straddling a bucket edge still compete
    together instead of both winning.
    """
    # An active interaction owned by another room wins outright. First
    # detector takes the dialogue; no mid-dialogue takeovers — they produced
    # double pips and duelling answers.
    if respect_owner:
        busy, _olvl = _arbiter_owner_active(stream)
        if busy:
            logger.info(
                f"⚖️ arbiter[{kind}]: '{stream}' stands down — "
                f"interaction owned elsewhere"
            )
            return False, ("owned", 0), "owner"

    now = time.time()
    bucket_key = (kind, int(now // 3))
    async with _arb_lock():
        _ARB_STATE["claims"].setdefault(bucket_key, {})[stream] = (
            now,
            float(level),
            float(quality),
        )
    await asyncio.sleep(grace)
    async with _arb_lock():
        # prune buckets that are entirely stale
        for k in [
            k
            for k, b in _ARB_STATE["claims"].items()
            if all(now - ts > 8 for ts, _, _q in b.values())
        ]:
            del _ARB_STATE["claims"][k]
        # Wake detections across rooms can stagger by seconds (different
        # detectors/debounce), so group them more generously than commands.
        span = 5.0 if kind == "wake" else 3.0
        # key=(stream) -> [max_level, max_quality]
        merged: dict[str, list[float]] = {}
        for bk in (
            (kind, bucket_key[1] - 1),
            (kind, bucket_key[1]),
            (kind, bucket_key[1] + 1),
        ):
            for st, (ts, lvl, q) in _ARB_STATE["claims"].get(bk, {}).items():
                if abs(now - ts) <= span:
                    cell = merged.setdefault(st, [0.0, 0.0])
                    cell[0] = max(cell[0], lvl)
                    cell[1] = max(cell[1], q)
        # Louder wins; on a clipping tie (both 32767) the richer transcript wins.
        winner = (
            max(merged.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
            if merged
            else stream
        )
        pretty = {k: (round(v[0]), round(v[1])) for k, v in merged.items()}
        logger.info(f"⚖️ arbiter[{kind}]: {pretty} -> '{winner}'")
        # Tuple so losers know WHO won (for the take-over-if-silent fallback).
        return winner == stream, bucket_key, winner


# Global: while any TTS playback is running (ESP32 or camera), neither path
# may send to nanobot — kills echo cascade (camera hears ESP32 TTS, resends).
GLOBAL_TTS_UNTIL = 0.0

# Rooms with a SIP call ringing right now (set by the gateway's AMI listener).
# The ringtone plays from the camera's own speaker into its mic, so the wake
# matcher gets a relaxed near-miss rule while it lasts.
_RINGING: dict[str, float] = {}


def note_ringing(room: str, seconds: float = 45.0) -> None:
    """Mark one room as ringing for the next `seconds`."""
    _RINGING[str(room or "").lower()] = time.time() + float(seconds)


def is_ringing(room: str) -> bool:
    return _RINGING.get(str(room or "").lower(), 0.0) > time.time()


# Executes queue items that are not speech (a SIP call request or action).
# Set by main at startup: camera_client must not import main.
SIDE_ITEM_HOOK = None
# Who set it, from what, and for how long. Added 06.10.2026 after a correctly
# recognised command was lost to this guard and the log could not say why: the
# only setter is `_speak_pcm`, the reply in that window was the single word
# «Включила», and the arithmetic puts the guard's expiry 14 s BEFORE the refusal —
# so something in the log was not telling the truth and guessing which layer was
# the only alternative. Set next to GLOBAL_TTS_UNTIL and printed by the refusal.
_GLOBAL_TTS_BY = "—"
_GLOBAL_TTS_DUR = 0.0


class _PauseEndpoint:
    """Level-based utterance endpointing, independent of the Silero verdict.

    WHY THIS EXISTS
    An utterance is supposed to end when the speaker stops: Silero reports
    speech=False for a few frames and _vad_silence_limit (10 x 160 ms) commits
    it. In the living room that NEVER HAPPENS — Silero reported speech=True for
    the whole capture (0 speech=False in 15 live minutes, and every
    "VAD rms=... speech=True" line sits above consec=250), so every command ran
    to the 7 s duration cap instead. Measured 04.10.2026: wake at 19:20:10.1,
    Whisper at 19:20:17.3 — 7.2 s, of which the user's «выключи свет» was the
    first 1.5.

    Lowering the cap is NOT the fix: the cap is load-bearing for long commands.
    «я просил включить следующую серию черного зеркала» transcribes correctly at
    7.04 s and is chopped at 3.5 s.

    WHAT IT DOES
    The gap between words is a DROP IN LEVEL, whatever the VAD thinks. So the
    endpoint watches the level envelope against a trailing reference and ends
    the utterance after a run of dip frames — but only once enough speech has
    been seen, so the gap right after «компьютер» does not dispatch a bare
    wake word.

    WHY A TRAILING REFERENCE AND NOT A FLOOR
    With the television on there is no quiet room to measure a floor against,
    and an absolute floor is unreachable there. The reference is a high
    percentile of the trailing window (NOT the max: one door slam must not
    redefine it, and NOT the min: sustained noise would pull it down until
    everything reads as a pause). If the reference cannot be established —
    speech quieter than the background — no pause is ever reported and the
    utterance falls back to the duration cap. That is the safe direction:
    slower, never chopped.
    """

    def __init__(
        self,
        ratio: float = 0.55,
        run_frames: int = 6,
        min_speech_frames: int = 5,
        ref_frames: int = 12,
        anchor_frames: int = 4,
        noise_mult: float = 0.0,
        noise: "_NoiseFloor | None" = None,
    ):
        # 0 from a config field means "unset" — the env is optional and a
        # half-filled override must not silently zero a threshold.
        self.ratio = ratio if ratio > 0 else 0.55
        self.run_frames = run_frames if run_frames > 0 else 6
        self.min_speech_frames = (
            min_speech_frames if min_speech_frames > 0 else 5
        )
        self.ref_frames = ref_frames if ref_frames > 0 else 12
        self.anchor_frames = anchor_frames if anchor_frames > 0 else 4
        # Noise-based mode. 0 => the trailing-window reference (the original
        # behaviour); > 0 => test against `noise.value * noise_mult`. Measured on
        # this room's own saved utterances: 4 of 4 commands ended on the 7 s cap
        # with the window, and 2.08-2.40 s with mult 2.5 against a ground truth
        # of 1.28-1.44 s.
        self.noise_mult = noise_mult
        self.noise = noise
        self.reset()

    def reset(self) -> None:
        self._ref: list[float] = []
        self._utt: list[float] = []
        self._anchor = 0.0
        self._run = 0
        self._speech_frames = 0

    def forget_dip(self) -> None:
        """Drop the accumulated dip run, keeping the speech count.

        Called when OUR OWN audio starts. The run counter is evidence collected
        BEFORE our speaker opened — it describes a room we were not playing into —
        and the endpoint is not fed while the playback window is open (the window
        guards the decision, `time.time() >= self._tts_playing_until`). So the
        counter sits still during our playback and the first quiet frame after it
        completes a run that began before the pip.

        Measured 16.10.2026 08:22 on the kitchen, the attention pip:

            08:22:44.971  pip POST starts          (0.40 s of audio)
            08:22:47.070  POST returns            x5.2 — the camera is audibly
                                                playing for the WHOLE 2.07 s
            08:22:47.770  _tts_playing_until expires
            08:22:47.792  VAD UTTERANCE END via pause   <-- 22 ms later

        22 ms is under one 160 ms frame, so the endpoint did not need a single
        new frame of evidence: the six dip frames it used were already in the
        counter. The buffer it committed was 3.12 s of which ~2.07 s was our own
        pip at `peak=32767`, Whisper answered `Whisper empty`, and the user's
        command — which was in the room — never reached the transcript.

        **Why this is safe and the mute is not.** The obvious alternative is to
        mute the mic for the whole pip, and the pip path deliberately does not:
        measured 13.10.2026, a 0.4 s pip whose POST took 6 s muted the room for
        6 s and swallowed the user's speech. Here the cost of a stale counter is
        a false end; the cost of over-muting is the command. Clearing the counter
        can only DELAY an end, which degrades to the duration cap — the direction
        this file already calls the safe one.

        `_speech_frames` is deliberately kept: "a human spoke" stays true, so
        `min_speech_frames` does not have to be earned a second time and a
        sentence with a pause in the middle of it still ends on the pause.
        """
        self._run = 0

    def _feed_noise(self, rms: float) -> tuple[str, str]:
        """Pause = below `noise_mult` x the tracked room floor.

        One threshold, so speech and pause are exact complements and there is no
        second, independent floor that can disagree about what "quiet" means —
        the windowed version had both a reference and an anchor floor, and on this
        room's audio the anchor floor (0.0072) sat BELOW the 0.011 background, so
        silence counted as speech (`speech=41` on a silent utterance).
        """
        floor = self.noise.value
        thresh = floor * self.noise_mult
        is_pause = floor > 0.0 and rms < thresh
        if is_pause:
            self._run += 1
        else:
            self._run = 0
            self._speech_frames += 1
        detail = (
            f"rms={rms:.4f} floor={floor:.4f} thresh={thresh:.4f} "
            f"run={self._run} speech={self._speech_frames}"
        )
        if (
            self._run >= self.run_frames
            and self._speech_frames >= self.min_speech_frames
        ):
            self.reset()
            return "end", detail
        return ("pause" if is_pause else "speech"), detail

    def feed(self, rms: float) -> tuple[str, str]:
        """Classify one 160 ms frame.

        Returns ("speech"|"pause"|"end", detail). The detail carries the numbers
        that produced the verdict — they are the only way to tune this from
        field logs instead of from a guess.
        """
        rms = float(rms)
        if self.noise_mult > 0.0 and self.noise is not None:
            return self._feed_noise(rms)
        self._ref.append(rms)
        if len(self._ref) > self.ref_frames:
            self._ref.pop(0)
        # 80th percentile of the trailing window: high enough that ordinary
        # speech sets it, low enough that a single transient cannot. This decides
        # whether the speaker PAUSED — a responsive, windowed question.
        ref = float(np.percentile(self._ref, 80))

        # The speech floor is a SEPARATE, utterance-scoped number: the median of
        # the first few frames, then frozen.
        #
        # It has to be utterance-scoped. A windowed reference collapses to the
        # room floor after ~2 s of silence, the pause test stops matching, and
        # from then on every quiet frame looks like speech — which is the one
        # thing min_speech_frames exists to exclude. Measured failure of the
        # windowed version: a bare «компьютер» (3 speech frames) followed by a
        # pause drove _speech_frames to 50 on silence alone.
        #
        # Frozen after the first few frames so a single transient — a door slam
        # — cannot redefine "speech" for the rest of the sentence. The cost is
        # that a user who starts very quietly and gets louder is under-counted,
        # which degrades to the duration cap: the safe direction.
        if self._anchor == 0.0 and len(self._utt) < self.anchor_frames:
            self._utt.append(rms)
            if len(self._utt) >= self.anchor_frames:
                self._anchor = float(np.median(self._utt))
        floor = self._anchor * _ANCHOR_FRAC

        is_pause = ref > 0.0 and rms < ref * self.ratio
        if is_pause:
            self._run += 1
        else:
            self._run = 0
            if floor > 0.0 and rms >= floor:
                self._speech_frames += 1

        detail = (
            f"rms={rms:.4f} ref={ref:.4f} floor={floor:.4f} "
            f"run={self._run} speech={self._speech_frames}"
        )
        # Enough speech FIRST: the gap right after the wake word is a gap
        # between words, not the end of a sentence.
        if (
            self._run >= self.run_frames
            and self._speech_frames >= self.min_speech_frames
        ):
            self.reset()
            return "end", detail
        return ("pause" if is_pause else "speech"), detail


class _NoiseFloor:
    """Continuously tracked room noise floor: fast down, very slow up.

    Room-scoped on purpose. The first attempt at level-based endpointing used a
    trailing 12-frame window as its reference, and that reference was unusable in
    this room for two independent reasons, both measured on the living room
    05.10.2026 from the real 160 ms envelope of a saved utterance:

      * the attention pip is **0.59 rms against a 0.010 floor** — 60x — so the
        reference was the pip for the whole first second, and the gap right after
        it looked like a pause before any word was spoken;
      * once the pip left the 1.9 s window the reference decayed to the floor
        itself, and silence is never below 55 % of the reference when it IS the
        reference. Measured on the real command «включи свет»: `run` stayed 0 for
        6.88 s and the utterance ended on the 7 s cap. 4 of 4 commands did.

    Tracking the floor instead fixes both at once. It is seeded from the LOW end
    of the first 12 frames so a transient cannot define it, falls quickly when the
    room goes quiet and rises very slowly, so sustained noise lifts it only over
    many seconds. Speech in this room measures 0.037-0.13 against a 0.010-0.011
    floor — 3.4x to 13x — so `floor * mult` separates the two classes with slack
    on both sides and the factor is not a tuned-to-death constant.

    When the floor cannot be established the detector reports no pause and the
    utterance falls back to the duration cap: slower, never chopped.
    """

    def __init__(self, fast_down: float = 0.4, slow_up: float = 0.003,
                 seed_frames: int = 12, mult: float = 2.5):
        self.fast_down = fast_down
        self.slow_up = slow_up
        self.seed_frames = seed_frames
        self.mult = mult
        self.value = 0.0
        self._seed: list[float] = []

    def feed(self, rms: float) -> None:
        if self.value == 0.0:
            self._seed.append(rms)
            if len(self._seed) >= self.seed_frames:
                # Seed with the minimum, NOT the mean or the first frame: the
                # attention pip would otherwise become the floor.
                self.value = float(min(self._seed))
            return
        # ONLY frames already below the speech threshold may inform the floor.
        # This is not an optimisation, it is the correctness of the whole idea:
        # the floor is fed on every frame, so if speech could raise it, a long
        # utterance would lift its own threshold until the speech itself read as a
        # pause. Caught by the test for continuous sound — a 7 s stretch at
        # 0.04-0.06 rms with no gap was cut short because the floor had climbed
        # to meet it.
        if rms >= self.value * self.mult:
            return
        if rms < self.value:
            self.value += (rms - self.value) * self.fast_down
        else:
            self.value += (rms - self.value) * self.slow_up


@dataclass
class CameraConfig:
    """Everything one CameraSession needs: go2rtc endpoints, STT/TTS/Nanobot
    URLs, wake-word tuning and the go2rtc re-register hints. Defaults match
    the in-home services; main.start_camera_sessions() fills them from env.
    """
    stream_name: str
    # Every endpoint below defaults to "" on purpose: the core must not carry
    # a home address. main.start_camera_sessions() fills them from env; a
    # direct construction without values fails loudly at use, room by room.
    go2rtc_host: str = ""
    go2rtc_port: int = 1984
    # RTSP port is separate from the API port: a one-room pilot can keep the
    # old API on 1984 while pulling audio from another go2rtc on 18554.
    go2rtc_rtsp_port: int = 8554
    http_session: aiohttp.ClientSession | None = None
    chat_id: str | None = None
    whisper_url: str = ""
    whisper_model: str = "koekaverna/faster-whisper-podlodka-turbo"
    tts_url: str = ""
    tts_voice: str = "ru-RU-SvetlanaNeural"
    # Voice for turns woken by «добби». Empty = every word uses tts_voice.
    tts_voice_dobbi: str = ""
    # person key -> honorific (сэр / мэм). Filled from main.py's config so the
    # camera never imports main (cycle). Unknown speaker -> no address.
    honorific_map: dict = None
    # Which backend preset is live, so a Silero-only speaker can never be sent
    # to Coqui/edge (where it would 400 and cost the user a whole sentence).
    tts_backend: str = ""
    tts_api_key: str = ""
    # Streaming endpoint for LONG sentences (coqui /v1/audio/speech/stream).
    # Empty => every sentence goes through the whole-file path, exactly as
    # before; the player consults it per turn, so a typo in the env var
    # degrades to the old behaviour rather than to silence.
    tts_stream_url: str = ""
    nanobot_url: str = ""
    # Gateway device token (legacy env name NANOBOT_TOKEN): authenticates the
    # upstream WS when the legacy Nanobot backend is in use. No default on
    # purpose: an empty token must fail the handshake, not "work" as 'token'.
    device_token: str = ""
    speaker_id_url: str = ""
    aec_block_ms: int = 1500
    wake_keyword: str = "компьютер"
    # Per-room openWakeWord threshold. 0 => the historical default (kitchen
    # 0.40, everything else 0.30). A room-specific model has its own score
    # distribution, so its operating point has to be measured, not inherited:
    # the livingroom head saturates its positives at 1.000 and still fires on
    # nothing else at 0.70 (36/36 hits, 0/42 false), while the library head it
    # replaced sat at 0.006 median and reached only 2/36 even at 0.10.
    wake_threshold: float = 0.0
    # Path to a vosk model directory. When set, THIS room detects the wake word
    # by DECODING it (vosk_wake.VoskWakeMatcher) instead of scoring it with
    # openWakeWord, and the acoustic head is skipped entirely. Empty = acoustic
    # as before, so corridor/kitchen keep their tuned openWakeWord behaviour.
    # See vosk_wake's module docstring for the measured numbers: 94 % recall and
    # 0 false accepts on a held-out television tail, where an acoustic head
    # trained on this room managed 229 false/hour.
    wake_vosk_model: str = ""

    # Cut-off (Hz) of a high-pass applied ONLY to the audio fed to the vosk wake
    # decoder. 0 => off. See _wake_audio() for why it exists and why the peak
    # gate deliberately stays on the raw signal.
    wake_highpass_hz: float = 0.0

    # Directory for the wake-decoder debug dump ("" => off, the default).
    # When set, the EXACT bytes passed to VoskWakeMatcher.feed() are appended to
    # <dir>/<stream_name>.raw. Diagnostic only, hard-capped at _VOSK_DUMP_CAP_MB.
    vosk_dump_dir: str = ""

    wake_timeout: float = 15.0
    vad: object = None
    wakeword_model_path: str = ""
    activation_wav_path: str = "/app/activation.wav"
    # Source RTSP URL used to (re)register this stream with go2rtc when its
    # audio track is lost after a camera reboot. If empty, the healer tries to
    # derive it from go2rtc's own /api/streams listing.
    go2rtc_source_url: str = ""
    # OpenIPC /play_audio endpoint (e.g. http://192.168.22.241/play_audio) plus
    # its HTTP basic credentials. When set, TTS is POSTed there as raw 48 kHz
    # mono s16le — the only path that plays at the right pitch on this
    # firmware. Empty => fall back to the (pitch-broken) go2rtc backchannel.
    play_audio_url: str = ""
    play_audio_user: str = ""
    play_audio_password: str = ""
    # Open the WebRTC session at all. Measured 05.10.2026: the session delivers
    # NOTHING this gateway uses — the VAD is fed by the RTSP loop and TTS goes
    # out over /play_audio — while its negotiation makes go2rtc rebuild the
    # stream's producer. When the answer never arrives the supervisor used to
    # re-offer every 24 s with no pause, and the abandoned offers left sessions
    # whose send queue on the CAMERA filled to 193 kB, blocking majestic: the
    # camera then answered HTTP in 11-15 s and produced no RTSP at all, while a
    # plain `docker restart voice_gateway` cleared it completely (HTTP 14.3 s ->
    # 0.02 s, audio back to 100 % of real time). So the session is opt-in for
    # rooms that need its backchannel fallback for playback; a room with
    # /play_audio configured gains nothing from it. Default stays true so the
    # rooms relying on the fallback are unchanged.
    webrtc: bool = True
    # Consecutive ffmpeg stalls before triggering a go2rtc stream re-register.
    heal_stalls: int = 3
    # Level-based utterance endpointing for this room. Off by default because
    # it replaces a measured behaviour in a live pipeline; enable per room once
    # its end-of-utterance log lines have been read on real audio. When off, an
    # utterance ends only on VAD silence or the duration cap — see
    # _PauseEndpoint for why that costs 7 s in a room with the TV on.
    pause_endpoint: bool = False
    # Endpoint tuning, per room, as ENV rather than constants: the whole point
    # of logging rms/ref/floor/run/speech is to tune from what the room actually
    # does, and tuning must not cost a rebuild + redeploy per iteration. 0 => the
    # _PauseEndpoint default.
    pause_ratio: float = 0.0
    pause_run_frames: int = 0
    pause_min_speech_frames: int = 0
    # Test the pause against `room noise floor * this` instead of against a
    # trailing-window reference. 0 => the trailing-window behaviour, unchanged.
    #
    # Measured 05.10.2026 on this room's own saved utterances: the windowed
    # reference never recovered from the attention pip (0.59 rms vs a 0.010
    # floor) and then decayed to the floor itself, so 4 of 4 commands ran the
    # full 7 s cap while the command itself was over in 1.28-1.44 s. Against a
    # tracked floor, mult 2.5 ends them at 2.08-2.40 s, and still falls back to
    # the cap on an utterance that carries continuous sound (our own TTS echo),
    # which is the safe direction.
    pause_noise_mult: float = 0.0
    # Raw peak an utterance must reach to count as the user inside a follow-up
    # window — one opened by our own reply, with no wake word spoken.
    #
    # 0 => _FOLLOWUP_MIN_PEAK. Measured 05.10.2026 in the living room: the
    # user's two commands both peaked at 32767 while six television utterances
    # peaked at 4130-16074, so the user's voice is what separates them — not a
    # keyword. Set 0 to disable the gate entirely (answer anything in the window).
    followup_min_peak: int = 0
    # Open a free-form listening window after our OWN reply, so «а теперь
    # выключи» needs no wake word.
    #
    # DEFAULT FALSE, chosen by the user on 06.10.2026 after the measurement that
    # made the alternative untenable: in the living room the user's own voice
    # measured peak 4725 and 9124 while the television and the appliances measured
    # 13197, 16074 and 32522. The noise is LOUDER than the user, so there is no
    # threshold that separates them — `followup_min_peak` refused the user twice
    # ('ключ', 'Выключить свет.') and let noise through twice ('атака',
    # 'пиздец') in the same twenty minutes. The wake word is the only discriminator
    # measured to work: decoded, and 0 false accepts in 99 windows of television.
    #
    # Kept as a flag rather than a `0` window, because `0` means "unset, use the
    # built-in default" throughout this file — setting the window to 0 would have
    # silently produced a 30 s window instead of none.
    #
    # Three states, not two:
    #   "question" (default) — listen only when WE asked a question. The user said
    #     on 06.10.2026: when the camera asks, it must listen to the answer
    #     immediately, no wake word. An answer to our own question is the one
    #     follow-up that needs no keyword to be recognised.
    #   "none"             — the wake word is required again after any reply.
    #   "all"              — also listen after a plain statement.
    #
    # "all" is not the default and the earlier measurement says why: a statement
    # window is 10 s of open microphone in a room whose television is louder than
    # its occupant, and it accepted noise ('атака' 32522, 'пиздец' 13197) while
    # refusing the user (4725, 9124). A question window does not have that
    # problem: it is short, and something is expected to be said in it.
    followup_window: str = "question"
    # Play the attention beep on the wake word. True by default so existing rooms
    # keep the cue they are used to.
    #
    # Measured case for turning it off (05.10.2026 21:06): our own pip leaked into
    # the microphone at the rail, the VAD read that as speech and opened an
    # utterance, and the buffer it produced was [silence, PIP, silence] — 1.6 s in
    # which Whisper transcribed the beep as «пап» and the user's command was not
    # present at all. The router then escalated a one-word turn to L2 and spent
    # 8 s on it. The mute bug behind that is fixed independently; this flag exists
    # because the beep also costs 0.4 s of deafness on every wake and is 60x the
    # room floor in the pause detector's reference.
    attention_pip: bool = True
    # Second opt-in address word. Empty => the room behaves exactly as before.
    # The tokens are measured from a live recording, never guessed: an allowlist
    # built on "looks like the word" is how «компот» once woke the house.
    alt_wake_word: str = ""
    alt_wake_tokens: str = ""
    # Spoken acknowledgement when the address word is followed by a real pause.
    # Replaces the beep as the "I heard you" signal, while a command spoken in
    # one breath gets no sound at all — the way addressing a person works.
    wake_ack_delay: float = 2.0
    wake_ack_enabled: bool = False
    # "" means "use the rotating pool"; a non-empty value is an explicit single
    # override. It must NOT be compared with the pool's first phrase: that
    # phrase changes when the pool is shortened (20:11 incident).
    wake_ack_phrase: str = ""
    # Pipe-separated alternative lines for the pause acknowledgement. Empty =>
    # _WAKE_ACK_PHRASES. An explicit single wake_ack_phrase still wins over the
    # built-in pool, so an existing override keeps its old behaviour.
    wake_ack_phrases: str = ""
    # Emergency stop word «заткнись»: play the offended confirmation line
    # («Поняла. Умолкаю.») from one room after a stop. False keeps the stop
    # itself and drops only the phrase.
    stop_confirm: bool = True
    # Barge-in: while TTS sounds, feed the muted mic chunks to the stop
    # matcher instead of dropping them, so «заткнись» shouted over the
    # speaker still cancels the turn. Off until the offline spike on live
    # dumps passes for the room — shouting over our own speaker at the same
    # mic is exactly the signal the echo guards were built to distrust.
    stop_barge: bool = False
    # SpeexDSP noise-suppression cutoff in raw rms. 0 => 400. Was hardcoded per
    # room (`800 if kitchen else 400`); see _preprocess_audio.
    ns_rms_gate: int = 0
    # How long a transcript may still be treated as our own voice coming back
    # through the microphone. 0 => _ECHO_REPEAT_HORIZON_S.
    #
    # The anti-loop guard this bounds was WRITTEN for a 15-25 s speaker delay
    # (its own comment says so) but carried no timer at all, so it outlived its
    # own justification by hours. Measured 14.10.2026: every one of its two
    # firings in the log was a REAL command — 923 s and 543 s after the reply,
    # both «включи свет» — and zero genuine echoes. 45 s covers the worst
    # measured return of the ONVIF backchannel (3-40 s, AGENTS.md 07.10.2026)
    # and is 12x shorter than the nearest false positive. Per-room because the
    # two playback paths differ: `/play_audio` answers in 0.06-0.11 s and its
    # acoustic tail measured ~1.9 s, while a WebRTC-only room still depends on
    # the backchannel.
    echo_repeat_horizon: float = 0.0
    # Host directory for a labelled dump of every utterance. "" => off (the
    # legacy in-container `/tmp/utterances/` tmpfs dump still runs).
    #
    # Written 16.10.2026 because `/tmp` is a tmpfs: it is wiped by every restart,
    # and that is precisely why the STT level threshold could not be derived on
    # 15.10.2026 — the silence samples were gone before they could be measured,
    # and the threshold built from what was left had to be removed again.
    utterance_dump: str = ""
    # Minimum raw peak a chunk must reach for a decoded wake word to count.
    #
    # A decoder fed near-silence returns its most likely phrase, and for this
    # system that phrase is «компьютер». Measured 06.10.2026 on the kitchen, whose
    # microphone is dead (rms 4, -77.8 dB, peak 135-388): the room woke itself and
    # then answered a command Whisper invented from the same silence. The user's
    # own commands measure 8000-32767 at the rail. 0 => _WAKE_MIN_PEAK.
    wake_min_peak: int = 0
    # How many 160 ms chunks of the wake window must reach `wake_min_peak`.
    # 0 => the per-word default (3 for «компьютер», 2 for «Добби»), both derived
    # from the SMALL Vosk model. A big model (vosk-model-ru-0.42) commits to a
    # word much earlier — measured 24.11.2026: its «компьютер» partial appears
    # when only 1-2 of 12 chunks are loud, so the default bar refuses a word it
    # heard correctly. That model also produces NO wake word at all on clicks,
    # bangs, noise or a 1 kHz tone (measured), so the click guard it replaces
    # is redundant there. Set 1 for a room running the big model; 0 keeps the
    # proven small-model behaviour everywhere else.
    wake_loud_bar: int = 0
    # Peak the reply is normalised to before it goes to the camera speaker.
    # 0 => _TTS_TARGET_PEAK_DEFAULT.
    #
    # Exists because of an UNRESOLVED field report of crackling playback
    # (05.10.2026). Everything on this side of the wire was measured clean:
    # the PCM peaks at 17091 (52 % of full scale) with 0 samples at the rail,
    # the 24 kHz -> 48 kHz resample really resamples, and the camera hears
    # exactly 1000 Hz from a 1 kHz tone whatever rate is declared. So the
    # remaining suspect is the camera's own output stage, and the microphone
    # cannot measure it: input peaks of 20000, 10000 and 4000 were all
    # captured as rms ~26 300, peak 32768, ~40 % of samples pinned at the
    # rail — the captured level does not follow the input at all.
    #
    # The default drives a small speaker at 61 % of full scale, which is a
    # plausible way to clip a cheap amplifier. Making it a per-room ENV means
    # the level is found by listening and restarting, with no rebuild per
    # iteration — the same rule the pause endpoint follows.
    tts_target_peak: int = 0
    # Follow-up listening windows, per room, as ENV rather than constants:
    # 0 => CAMERA_DIALOGUE_QUESTION_S / CAMERA_DIALOGUE_STATEMENT_S. Mirrors the
    # satellite's STANDBY_TIMEOUT_QUESTION 30 s / STANDBY_TIMEOUT_STATEMENT 10 s
    # so a camera and an ESP32 answer a follow-up on the same terms.
    dialogue_question_s: float = 0.0
    dialogue_statement_s: float = 0.0
    # Optional second Whisper endpoint. Empty = sole primary (old behaviour).
    whisper_fallback_url: str = ""
    # Streaming STT (LocalAgreement-2). Off by default: it changes WHEN an    # utterance is dispatched, which is the most dangerous class of change in
    # this file. Enable per room only after replaying that room's own utterance
    # dumps through the policy — see streaming_stt.py and AGENTS.md.
    streaming_stt: bool = False
    streaming_window_s: float = 2.0
    streaming_step_s: float = 0.5
    streaming_stable_s: float = 0.7
    streaming_min_words: int = 3


class CameraSession:
    """One bidirectional voice session for a single go2rtc camera stream.

    Owns the full loop: RTSP mic feed -> echo guards -> VAD/wake gate ->
    cross-camera arbiter -> Whisper STT -> LLM backend -> TTS back out over
    the WebRTC sendonly track, plus the self-heal path that re-registers a
    dead go2rtc stream. Lifetime: start() -> _run() reconnect loop -> stop().
    """

    # CLASS-LEVEL defaults, not only instance ones, because several test
    # helpers build a session with `CameraSession.__new__` and assign fields by
    # hand — an attribute that exists only in `__init__` simply is not there on
    # such an instance, and the AttributeError then surfaces inside the live
    # audio path instead of as a clear failure. That exact shape has bitten this
    # file before (`_StubVosk` raised it from inside `_vad_process`), so a new
    # attribute has to be readable off the class to be safe.
    _audio_rate_ok = 0.8
    _min_audio_rate = 0.5
    _starve_restarts = 3
    go2rtc_rtsp_port = 8554
    # A stream at 41-80 % of real time is still DELIVERING; re-registering the
    # go2rtc producer cannot make a weak radio link faster. Measured 20.11.2026
    # on camera-corridor1: 342 DELETE+PUT in 7 days against a repeater-fed link
    # (quality 64/100 vs 24/100 on the router), with no lasting benefit and a
    # command cut in half each time a heal landed mid-sentence. So the DEGRADED
    # band gets a cooldown; STARVED (<0.5) still heals at once, because a stream
    # delivering nothing CAN be a dead producer and a re-register fixes that.
    # Class defaults so `__new__` sessions in tests do not raise mid-audio-path.
    _degraded_heal_cooldown_s = 300.0
    _last_heal_at = 0.0
    _heal_grace_until = 0.0
    # Streaming STT state (LocalAgreement-2). Class defaults so hand-built
    # sessions in tests can read them; __init__ replaces _stream_st with a real
    # transcriber only when the room opts in.
    _stream_st = None
    _stream_task = None
    _stream_forced_text = ""
    _stream_stable_since = 0.0
    _stream_calls = 0
    # Streaming TTS endpoint (from the config) and the per-turn bail flag.
    # `_stream_fallback_needed` is set BEFORE the camera POST when the stream
    # could not even start (non-200, missing X-Sample-Rate, connect failure) —
    # in that case NOTHING was relayed and the player may fall back to the
    # whole-file path. A stream that dies MID-AUDIO does not set it: the audio
    # already played, and a fallback would speak the reply twice.
    tts_stream_url = ""
    _stream_fallback_needed = False
    # How many utterances the VAD has opened, and how many at the last wake
    # word. Kept for backwards compat; the pip guard no longer reads it — it
    # uses `_speech_run` below (the wake itself manufactures an utterance open
    # ~0.7 s after it fires, so the old counter always tripped).
    _speech_starts = 0
    # Identity answer for the last identified speaker. Class-level default so a
    # hand-built session (CameraSession.__new__ in the tests) cannot turn a new
    # attribute into an AttributeError inside the live audio path.
    _last_honorific = ""
    # Whether the LAST identification actually got an answer from identity.
    # A blank honorific FROM identity is authoritative (the UI cleared it);
    # it must not be replaced by the stale Phase A map. An outage must clear
    # this flag so the local map decides for the NEW engine uid.
    _honorific_from_identity = False
    # One-shot enrollment capture: a bounded tap on the LIVE 16 kHz feed. No
    # second ffmpeg consumer is started — a camera with one media thread cannot
    # serve two readers without dropping the gateway's own stream.
    _capture_buf = None
    _capture_deadline = 0.0
    # F1: decaying counter of frames whose level is at or above the room's own
    # noise floor (`self._noise.value * self._noise.mult`). It answers "is the
    # user speaking RIGHT NOW?" at the pip decision instant — measured against
    # the same instrument the endpoint uses, per room, with no new constant.
    # Incremented on an elevated frame, decayed otherwise, so a single noise
    # spike cannot hold it up.
    _speech_run = 0
    # Class-level default: hand-built sessions (CameraSession.__new__ in tests)
    # must never raise AttributeError from inside the live audio path.
    _honorific_map = {}
    # The level (normalised, as fed to _noise) at the last frame — logged with
    # the pip decision so the threshold is verifiable from the log.
    _speech_rms = 0.0
    # Durable flag: set in _fire_wake, cleared when the command is dispatched
    # or the wake window closes (_back_to_wake). A LATE wake (we are already
    # awaiting a command) must NOT clear _vad_speech_buf/_preroll and must NOT
    # reset _vad_has_speech — the command in flight must survive. Measured
    # 12:27 and 21.10 08:38: a second fire of one spoken word wiped the buffer
    # and Whisper got 7 s of room noise instead of the command.
    # Readable off the class so hand-built test sessions do not raise
    # AttributeError inside the live audio path (same trap as _speech_starts).
    _awaiting_command = False
    # Which address word woke the room. Class default because several helpers
    # build a session with __new__; a missing attribute would raise inside the
    # live audio path and read as a playback fault.
    _wake_kind = "computer"
    # The pool explicitly configured for this room (CAMERA_WAKE_ACK_PHRASE /
    # ..._PHRASES), kept separately from the rotating copy so `_fire_wake`
    # cannot overwrite it on the one turn an ack is actually spoken.
    # Class default: hand-built sessions (CameraSession.__new__) must not
    # raise AttributeError inside the live audio path.
    _wake_ack_configured_pool = None
    _wake_tokens = vosk_wake.WAKE_TOKENS
    _alt_wake_tokens = frozenset()
    # Class default for hand-built sessions: an AttributeError here would be
    # swallowed by `_call_backend`'s broad except and read as a backend outage.
    dev_backend = None
    _tts_voice_dobbi = ""
    tts_backend = ""
    # When the rate heal was first deferred because the user was talking.
    _heal_deferred_since = 0.0

    def __init__(self, config: CameraConfig, backend=None, dev_backend=None):
        if not re.match(r"^[a-zA-Z0-9_-]+$", config.stream_name):
            raise ValueError(f"Invalid stream_name: {config.stream_name}")
        self.stream_name = config.stream_name
        # Kept whole for introspection (the /api/cameras dashboard reads it);
        # the individual fields are still copied below where hot paths use them.
        self.config = config

        # LLM backend (BaseLLMBackend from backends.py). None => legacy Nanobot path.
        # This USED to be a hard `self.backend = None`, which silently threw
        # away the backend main.start_camera_sessions() builds (Cascade ->
        # jev-router -> Hermes) and sent every camera command down the legacy
        # Nanobot WebSocket. Nanobot is retired, so that path 401s on connect
        # and the camera goes mute after the wake word: observed 03.10.2026 —
        # "Wake word (openWakeWord)" + "Whisper OK: 'компьютер компьютер'"
        # followed by "Nanobot error: Cannot connect to host localhost:8765".
        self.backend = backend
        # Optional second brain, used only for turns woken by «добби».
        self.dev_backend = dev_backend
        self.go2rtc_host = config.go2rtc_host
        self.go2rtc_port = config.go2rtc_port
        self.go2rtc_rtsp_port = config.go2rtc_rtsp_port
        self.chat_id = config.chat_id or self._make_chat_id(config.stream_name)
        self.http_session = config.http_session
        self.whisper_url = config.whisper_url
        self.whisper_fallback_url = getattr(config, "whisper_fallback_url", "")
        self.whisper_model = config.whisper_model
        self.tts_url = config.tts_url
        self.tts_voice = config.tts_voice
        self._tts_voice_dobbi = config.tts_voice_dobbi
        self._honorific_map = dict(getattr(config, "honorific_map", None) or {})
        self.tts_backend = config.tts_backend
        self.tts_api_key = config.tts_api_key
        self.tts_stream_url = config.tts_stream_url
        self._nanobot_url = config.nanobot_url.rstrip("/")
        self._device_token = config.device_token
        self._speaker_id_url = config.speaker_id_url
        self.aec_block_ms = config.aec_block_ms
        self.wake_keyword = config.wake_keyword
        self._wake_timeout = config.wake_timeout

        self.go2rtc_source_url = config.go2rtc_source_url
        self._heal_stalls = config.heal_stalls
        # Rate-watchdog knobs. TWO thresholds, because "not starving" and "well"
        # are different questions and the file conflated them for a week.
        #
        # `_min_audio_rate` (0.5) is the STARVE floor: below it the stream is
        # broken and a heal is worth attempting. `_audio_rate_ok` (0.8) is the bar
        # a heal must clear before it is BELIEVED.
        #
        # They were one number, so a room that starved, healed and came back at
        # 70% was logged as `audio rate recovered: 70%`, the counter was reset,
        # and the room collapsed again — the loop ran all day and the gateway
        # never reached the escalation that names the real remedy. Measured
        # 19.10.2026 on `entrance1`, 08:33-08:47: `AUDIO STARVED: 1%` ->
        # `recovered: 70%` -> `AUDIO STARVED: 10%` -> `recovered: 50%` ->
        # `AUDIO STARVED: 45%`, in that order, with the counter never reaching
        # its budget once.
        #
        # 0.8 is DERIVED from the two sides, not chosen. Capture measured at
        # 12 s per sample, 19.10.2026: healthy 1.08, 1.08, 1.08 (livingroom);
        # every broken room below it — corridor 0.71, 0.48, 0.30; kitchen 0.55,
        # 0.41, 0.29; entrance1 0.027, 0.0016, 0.0013. The 15.10.2026 pass put
        # the same boundary between 0.59 and 1.01. So the gap is 0.71..1.01 and
        # 0.8 sits inside it with room on both sides.
        self._min_audio_rate = 0.5
        self._audio_rate_ok = 0.8
        self._starve_restarts = 3
        # Per-room override, `0` = unset = the default above (the file-wide
        # convention: a literal 0 would disable the cooldown, the opposite of
        # the intent). Hyphens in stream names are real and work in env names.
        _cooldown = env_float(
            f"CAMERA_DEGRADED_HEAL_COOLDOWN_{config.stream_name.upper()}", 0.0, empty=0.0
        )
        self._degraded_heal_cooldown_s = _cooldown or self._degraded_heal_cooldown_s
        self._last_heal_at = 0.0
        self._heal_grace_until = 0.0
        self._wake_threshold = config.wake_threshold
        # vosk wake-word config, read in __init__ because _init_audio_processing()
        # builds the matcher and has no access to the CameraConfig object.
        self._wake_vosk_model = config.wake_vosk_model

        self._wake_highpass_hz = float(getattr(config, "wake_highpass_hz", 0) or 0)
        self._hp_sos = None
        self._hp_zi = None
        if self._wake_highpass_hz > 0:
            self._init_wake_highpass()
        # Level-based utterance endpointing for this room (see _PauseEndpoint).
        # Read here because _init_audio_processing() has no CameraConfig.
        self._pause_endpoint_on = config.pause_endpoint
        # Tracked on every frame and never reset: a property of the room.
        # The multiplier is shared with the detector — the floor only tracks
        # frames it considers noise, so the two must agree on the threshold.
        self._noise = _NoiseFloor(mult=config.pause_noise_mult or 2.5)
        self._pause_ratio = config.pause_ratio
        self._pause_run_frames = config.pause_run_frames
        self._pause_min_speech_frames = config.pause_min_speech_frames
        self._pause_noise_mult = config.pause_noise_mult
        # Streaming STT: opt-in per room. The transcriber is fed a COPY of the
        # raw PCM in a background task so a Whisper round trip never blocks
        # _vad_process (which holds the VAD lock — blocking there costs audio).
        self._stream_st: StreamingTranscriber | None = None
        if getattr(config, "streaming_stt", False):
            self._stream_st = StreamingTranscriber(
                self._stream_transcribe,
                window_s=config.streaming_window_s or 2.0,
                step_s=config.streaming_step_s or 0.5,
            )
            self._stream_stable_s = config.streaming_stable_s or 0.7
            self._stream_min_words = config.streaming_min_words or 3
            logger.info(
                f"[{self.stream_name}] streaming STT enabled "
                f"(window={self._stream_st.window_bytes / 32000:.1f}s "
                f"step={self._stream_st.step_bytes / 32000:.1f}s)"
            )
        # `bool` kept as a derived value so existing callers and tests that set it
        # directly still mean "any window at all".
        self._followup_mode = str(config.followup_window or "question").strip().lower()
        if self._followup_mode not in ("none", "question", "all"):
            logger.warning(
                f"[{self.stream_name}] unknown CAMERA_FOLLOWUP="
                f"{config.followup_window!r}, using 'question'"
            )
            self._followup_mode = "question"
        self._followup_window = self._followup_mode != "none"
        self._followup_min_peak = (
            config.followup_min_peak
            if config.followup_min_peak > 0
            else _FOLLOWUP_MIN_PEAK
        )
        # 0 => the default, so a half-filled override cannot mute the speaker.
        self._tts_target_peak = config.tts_target_peak or _TTS_TARGET_PEAK_DEFAULT
        # 0 => the default, so a half-filled override cannot close the window
        # the user is trying to lengthen.
        self._dialogue_question_s = config.dialogue_question_s or CAMERA_DIALOGUE_QUESTION_S
        self._dialogue_statement_s = config.dialogue_statement_s or CAMERA_DIALOGUE_STATEMENT_S
        # Always defined so _vad_process() can test it without a hasattr guard,
        # and so tests that build a session via __new__ cannot trip over it.
        self._vosk_wake = None
        # Emergency stop word (13.12.2026): the stop matcher is a SECOND
        # recogniser on the same model, fed the same chunks, firing only on
        # «заткнись». `_stop_gen` invalidates everything a cancelled turn
        # might still do after the fact (open a follow-up window, speak an
        # apology); `_stop_cooldown_until` makes a second room hearing the
        # same shout a no-op instead of a second episode.
        self._stop_wake = None
        self._stop_confirm = bool(getattr(config, "stop_confirm", True))
        self._stop_barge = bool(getattr(config, "stop_barge", False))
        self._stop_gen = 0
        self._stop_cooldown_until = 0.0
        self._stop_suppress_until = 0.0
        self._stop_kind = "computer"
        self._confirm_task: asyncio.Task | None = None
        self._player_task: asyncio.Task | None = None
        self._utt_task: asyncio.Task | None = None
        self._stop_feed_lock = asyncio.Lock()
        _ALL_CAMERA_SESSIONS.add(self)
        # diagnostic counters for the "why did the live room stay silent"
        # question; see the vosk diag log line in _vad_process
        self._vosk_chunks = 0
        self._vosk_suppressed = 0
        self._last_wake_fired_at = 0.0
        self._vosk_last_peak = 0
        self._vosk_last_log = 0.0
        # Audio-rate watchdog. The stall handlers only catch total timeouts; a
        # camera whose mic driver wedges keeps delivering a trickle and the
        # wake word just silently never fires.
        self._rate_bytes = 0
        self._rate_start = 0.0
        # When the heal was first deferred because the user was talking.
        self._heal_deferred_since = 0.0
        self._rate_check = 0.0
        self._rate_ratio = 1.0
        self._rate_starved = 0
        self._play_audio_url = config.play_audio_url
        self.webrtc = config.webrtc
        self._attention_pip = config.attention_pip
        self._alt_wake_word = config.alt_wake_word or ""
        # "computer" is accepted for the temporary 26.11.2026 A/B where the
        # living room swaps its primary and alternate address words.
        if self._alt_wake_word not in ("", "dobbi", "computer"):
            logger.warning(
                f"[{self.stream_name}] unknown alt wake word "
                f"{self._alt_wake_word!r} — second word disabled"
            )
            self._alt_wake_word = ""
        self._alt_wake_tokens = frozenset(
            t.strip().lower().replace("ё", "е")
            for t in (config.alt_wake_tokens or "").split("|") if t.strip()
        ) if self._alt_wake_word else frozenset()
        self._wake_tokens = (
            vosk_wake.WAKE_TOKENS | self._alt_wake_tokens
            if self._alt_wake_tokens else vosk_wake.WAKE_TOKENS
        )
        self._wake_kind = "computer"
        self._wake_ack_delay = float(config.wake_ack_delay or 2.0)
        self._wake_ack_enabled = config.wake_ack_enabled
        self._wake_ack_min_gap_s = _WAKE_ACK_MIN_GAP_S
        self._wake_ack_gen = 0
        self._last_wake_ack_at = 0.0
        # One pool per session, shuffled once at startup and then ROTATED: every
        # pause gets a different line until the pool is exhausted.
        configured = [p.strip() for p in (config.wake_ack_phrases or "").split("|") if p.strip()]
        if configured:
            self._wake_ack_configured_pool = list(configured)
            self._wake_ack_pool = configured
        elif config.wake_ack_phrase:
            self._wake_ack_configured_pool = [config.wake_ack_phrase]
            self._wake_ack_pool = [config.wake_ack_phrase]
        else:
            self._wake_ack_configured_pool = None
            self._wake_ack_pool = list(_WAKE_ACK_PHRASES)
        if len(self._wake_ack_pool) > 1:
            random.shuffle(self._wake_ack_pool)
        self._wake_ack_idx = 0
        self._wake_ack_task: asyncio.Task | None = None
        self._ns_rms_gate = config.ns_rms_gate
        self._vosk_peak_win: deque = deque(maxlen=_WAKE_PEAK_WINDOW)
        # Debug dump of the EXACT bytes handed to the wake decoder. Off unless
        # CAMERA_VOSK_DUMP_DIR is set, and hard-capped: this is a diagnostic for
        # one unanswered question, not a recorder. See the dump in _vad_process.
        self._vosk_dump_fh = None
        self._vosk_dump_written = 0
        self._vosk_dump_path = ""
        if config.vosk_dump_dir:
            try:
                os.makedirs(config.vosk_dump_dir, exist_ok=True)
                self._vosk_dump_path = os.path.join(config.vosk_dump_dir, f"{self.stream_name}.raw")
                self._vosk_dump_fh = open(self._vosk_dump_path, "wb")
                logger.info(
                    f"[{self.stream_name}] vosk dump ON -> "
                    f"{self._vosk_dump_path} "
                    f"(cap {_VOSK_DUMP_CAP_MB} MB, rotating)"
                )
            except Exception as e:  # a diagnostic must never break the audio path
                logger.warning(
                    f"[{self.stream_name}] vosk dump unavailable: {e!r}"
                )
                self._vosk_dump_fh = None
        self._wake_min_peak = (
            config.wake_min_peak if config.wake_min_peak > 0 else _WAKE_MIN_PEAK
        )
        # 0 means "unset": the per-word bars below stay in force. A positive
        # value applies to BOTH words in this room (the big model needs 1).
        self._wake_loud_bar_override = (
            config.wake_loud_bar if config.wake_loud_bar > 0 else 0
        )
        # 0 means "unset, use the default" like every other tuning value here.
        self._utterance_dump = (config.utterance_dump or "").rstrip("/")
        # POSTs still in flight for this room, and "something reached the speaker
        # since we last looked" — see `_MAX_OUTSTANDING_PLAY_POSTS`.
        self._play_tasks: set[asyncio.Task] = set()
        self._play_completed_since_check = False
        # Overlap `/play_audio` uploads between sentences of one reply. The cues
        # and every single-clip caller bypass it via `wait=True`.
        self._play_overlap = True
        self._echo_repeat_horizon = (
            config.echo_repeat_horizon
            if config.echo_repeat_horizon > 0
            else _ECHO_REPEAT_HORIZON_S
        )
        # NOTE: an STT level gate (drop a room-floor buffer before Whisper)
        # was written and REMOVED on 15.10.2026 — see the field history in
        # AGENTS.md. Whole-buffer rms does NOT separate: real corridor commands
        # measure 553 and so does a hallucination from silence.
# Pre-built Authorization header: aiohttp.BasicAuth is deprecated in
        # aiohttp 4, and /play_audio is the only place we do HTTP basic auth.
        self._play_audio_headers = {}
        if config.play_audio_url and config.play_audio_user:
            token = base64.b64encode(
                f"{config.play_audio_user}:{config.play_audio_password or ''}".encode()
            ).decode()
            self._play_audio_headers["Authorization"] = f"Basic {token}"

        self._vad = config.vad
        if self._vad is not None:
            self._vad.energy_threshold = 0.005
            self._vad.rms_noise_floor = 0.005
            self._vad.rms_alpha = 0.0
        self._wakeword_model_path = config.wakeword_model_path or ""
        self._activation_wav_path = config.activation_wav_path

        self._init_state()
        self._init_audio_processing()

    def _init_state(self):
        self._wake_detected = False
        self._wake_expires = 0.0
        self._ww_consec = 0  # consecutive openWakeWord fires (debounce)
        self._ww_recent: list[float] = []  # last 3 oww scores (sliding debounce)
        # Gray-zone wake handling: when gates hold a decent oww score, do not
        # pip — instead let the next utterance reach Whisper, and a live
        # «компьютер» in the transcript confirms the wake (or drops it).
        self._stt_confirm_until = 0.0  # wall clock: STT-confirmation window
        self._confirm_saw_text = False  # a transcript arrived during window
        self._tts_play_end = 0.0  # approx wall clock: speaker finishes
        # Did the last `_speak_pcm` actually put audio into the speaker?
        #
        # `_speak_pcm` returns `is_question` — a property of the TEXT, not of the
        # playback — so it cannot answer that, and reading it as a success flag
        # would have set the player's "already spoke" mark only on questions.
        # Set inside `_speak_pcm` from its own `played` flag and read by the player
        # to decide whether a failed sentence needs an apology.
        self._last_play_ok = False
        self._veto_until = 0.0  # wall clock: sticky distant-veto
        self._wake_greeting_task = None
        # True while the AUTO-greeting (bare wake, no command yet) is being
        # spoken: shortens the ownership/follow-up window so other rooms do
        # not stay deaf for half a minute when the user walks away.
        self._auto_greeting = False
        self._last_auto_greet_ts = 0.0
        self._last_tts_reply = ""  # normalized text we last spoke (echo guard)
        self._last_tts_reply_at: float = 0.0  # when we last spoke it
        self._wake_greeting_delay = 5.0
        # True while a follow-up window WE opened is still live. The player's
        # finally block uses it to decide whether it may close the window, and
        # it must be per-TURN: leftover True from an earlier turn would keep
        # the mic open forever.
        self._followup_open = False
        # True while the wake window was opened by our own REPLY rather than by a
        # heard wake word. Such a window must not treat the room as the user.
        self._followup_only = False
        # True when that window was opened by a QUESTION we asked.
        self._followup_is_question = False
        # A wake-only transcript was committed; the command has not arrived yet.
        self._wake_only_pending = False
        # Where the user's audio goes to die. See _feed_audio.
        self._drop_muted = 0      # dropped by the speaker-settle mute
        self._drop_track = 0      # dropped by the WebRTC track's echo guard
        self._drop_echo = 0       # dropped by cross-correlation with our TTS
        # Wall clock of the most recent VAD "speech" frame. The greeting
        # asks "is the user talking?", and `_vad_has_speech` answers that
        # wrongly while an utterance is in flight (see _wake_greeting).
        self._last_speech_at = 0.0
        self._audio_epoch = 0.0

        self._pc: RTCPeerConnection | None = None
        self._out_track: AIVoiceOutputTrack | None = None
        self._last_transcript: str = ""
        # When that transcript was HEARD. Without it the anti-loop guard below
        # cannot tell "the user said the same thing twice" from "the microphone
        # played the same audio twice" — measured 14.10.2026, where it discarded
        # «включи свет» in two different rooms, 923 s and 543 s after the reply
        # it was supposedly the echo of, and caught no real echo at all.
        self._last_transcript_at: float = 0.0
        self._speaking = False
        self._speaking_until = 0.0
        # "The camera might be making noise until this moment" — deliberately
        # WIDER than `_speaking_until`, and used only to stop the pause endpoint
        # from ending an utterance on our own audio. See `_arm_tts_inflight`.
        self._tts_playing_until: float = 0.0
        # Suppress the wake *model* for the full delayed-echo window after TTS
        # (the AI's own "компьютер" echoes back 8-15s later and would re-trigger
        # the model). This is separate from _speaking_until (which hard-mutes the
        # mic) so the user's real follow-up still reaches the mic.
        self._wake_suppress_until = 0.0
        # Operator mute (dashboard): drops the room's audio before the wake
        # decoder/VAD see it. Live-toggleable; resets on gateway restart.
        self.manual_muted = False
        self._stall_count = 0
        self._last_heal_ts = 0.0
        # Consecutive ffmpeg connections that delivered ZERO audio. This is a
        # different failure from a stall: a stall needs 20 s of silence AFTER
        # bytes have flowed, so when go2rtc has no producer for the stream the
        # stall counter never moves and the healer never runs. Measured
        # 04.10.2026 20:18-20:19: 25+ reconnects every 3.2 s, no AUDIO STARVED,
        # no heal, no reason logged anywhere.
        self._dead_cycles = 0
        # Same thing but NOT reset by healing: how many zero-byte connections
        # have happened in a row in total. Escalation needs this — resetting
        # `_dead_cycles` after each heal made the "declared dead" branch
        # unreachable, because it can never climb past `_heal_stalls`.
        self._dead_total = 0
        # Reconnect backoff. 3 s normally; raised once the room is declared dead
        # so a hopeless loop does not bury everything else in the log.
        self._audio_sleep = 3.0

        # Stats and timers
        self._last_attention = 0.0
        self._last_feed_log = 0.0
        self._last_rms_log = 0.0

        self._wake_cmd_sent = False
        self._last_uid = None
        self._last_uid_ts = 0.0
        self._last_fire_ts = 0.0
        self._last_decay_ts = 0.0
        self._vad_max_duration = 7.0
        # How each utterance was terminated since boot, so one log line answers
        # "is the endpoint working or is everything still hitting the cap?".
        # Lives here rather than in _init_audio_processing because it is state,
        # not wiring.
        self._end_reason: dict[str, int] = {}
        self._vad_lock = asyncio.Lock()
        self._processing_utterance = False

        self._tasks: set[asyncio.Task] = set()
        self._stopped = asyncio.Event()

        self._attention_played = False

    def _init_audio_processing(self):
        # Echo reference ring buffer (16 kHz float32) — holds recently played
        # TTS audio so the mic feed can be checked for our own echo (the camera
        # speaker returns via the mic 8-15s later). Cross-correlation against
        # this buffer at the expected echo delay lets us drop the echo precisely
        # instead of blind time-suppression that also eats the user's answer.
        self._tts_ring_len = 40 * 16000
        self._tts_ring = np.zeros(self._tts_ring_len, dtype=np.float32)
        self._tts_total = 0  # monotonic samples written
        self._echo_corr_threshold = 0.4
        self._last_echo_log = 0.0
        # Wall-clock seconds per second of audio the camera actually played, from
        # the last successful /play_audio call. 1.0 is real time; measured healthy
        # 0.06-0.11 s per 1 s of audio, and a wedged majestic 3-17x. Initialised
        # here so a read before the first reply is 0.0 ("nothing measured yet")
        # rather than an AttributeError.
        self._play_slow_ratio = 0.0

        self._bg_window: list[int] = []
        self._resample_buf = bytearray()

        self._engine = LocalAudioEngine(vad_threshold=0.03)
        self._vad_buf = bytearray()
        self._vad_speech_buf = bytearray()
        # Audio seen before the VAD confirmed an onset. See _PREROLL_FRAMES.
        self._preroll: list[bytes] = []
        self._vad_silence_frames = 0
        self._vad_has_speech = False
        self._vad_speech_consecutive = 0
        self._vad_window: list[int] = []
        self._vad_silence_limit = 10
        # None unless this room enabled pause endpointing. Every use is a
        # cheap None test, and with it off the utterance is ended by exactly
        # the two terminators that existed before (VAD silence, duration cap).
        self._endpoint = (
            _PauseEndpoint(
                ratio=self._pause_ratio,
                run_frames=self._pause_run_frames,
                min_speech_frames=self._pause_min_speech_frames,
                noise_mult=self._pause_noise_mult,
                noise=self._noise,
            )
            if self._pause_endpoint_on
            else None
        )
        self._ww_ring: list[bytes] = []
        # Raw (pre-AGC) chunk peaks, proximity proxy for cross-camera arbitration.
        self._recent_peaks: list[int] = []
        self._last_utt_peak = 0
        self._last_utt_dur = 0.0
        self._last_utt_end_ts = 0.0
        self._last_utt_env: list[float] = []
        self._skipped_noise = 0
        # Adaptive wake threshold (false-wake immunity for the noisy corridor).
        #
        # The openWakeWord score of a genuine "компьютер" varies with distance
        # and background level (observed 0.55-0.95), so a fixed threshold is
        # either deaf or jumpy. Instead it self-tunes:
        #   * every fire NOT followed by a command ("Пип был зря") raises the
        #     bar by +0.07 — the environment just taught us it was wrong;
        #   * a successful command resets it to the sensitive base immediately;
        #   * after 2.5 quiet minutes it decays by -0.02/min back to base, so
        #     sensitivity is never lost for long;
        #   * hard floor/base 0.58, hard ceiling 0.70;
        #   * any single-chunk score >=0.88 bypasses everything (a loud,
        #     confident "компьютер" can never be locked out).
        # Kitchen's weak mic link tops out at ~0.55-0.57 on a real "компьютер"
        # (measured live) — its base threshold is lowered so the room stays
        # usable; false-fire protection there still comes from the 2-chunk
        # debounce + cross-camera arbitration.
        self._ww_base_thresh = self._wake_threshold or (
            0.40 if self.stream_name == "kitchen" else 0.30
        )
        self._ww_thresh = self._ww_base_thresh

        # vosk decoder replaces the acoustic head for this room when configured.
        # The model is a process-wide singleton (88 MB); only the recogniser is
        # per stream. A failure here must not take the room down — fall back to
        # the acoustic path, which is deaf for this word but still handles the
        # rest of the pipeline.
        if self._wake_vosk_model:
            try:
                from vosk_wake import VoskWakeMatcher

                self._vosk_wake = VoskWakeMatcher(
                    self._wake_vosk_model,
                    alt_tokens=self._alt_wake_tokens,
                    alt_word=self._alt_wake_word,
                )
                logger.info(
                    f"[{self.stream_name}] vosk wake-word: "
                    f"{self._wake_vosk_model} "
                    f"(openWakeWord отключён для этой комнаты)"
                    + (f" + alt={self._alt_wake_word}" if self._alt_wake_word else "")
                )
                # Second recogniser on the same (singleton) model, primary
                # token = the emergency stop word only. Its failure must not
                # cost the room its wake matcher above, hence the inner try.
                try:
                    self._stop_wake = VoskWakeMatcher(
                        self._wake_vosk_model, primary_tokens=_STOP_TOKENS
                    )
                except Exception as e:
                    logger.warning(
                        f"[{self.stream_name}] emergency-stop matcher "
                        f"недоступен ({e!r}) — «заткнись» только по транскрипту"
                    )
                    self._stop_wake = None
            except Exception as e:
                logger.warning(
                    f"[{self.stream_name}] vosk недоступен ({e}), "
                    f"остаюсь на openWakeWord"
                )
                self._vosk_wake = None

    @staticmethod
    def _make_chat_id(name: str) -> str:
        h = hashlib.sha256(name.lower().encode()).hexdigest()
        return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    async def start(self):
        """Boot the engine and spawn the WebRTC + RTSP background tasks.

        Both tasks are registered in `self._tasks` with a discard callback
        so `stop()` can cancel them and re-start does not leak the old ones.
        """
        self._stopped.clear()
        await self._init_engine()
        if self.webrtc:
            task = asyncio.create_task(self._run())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        else:
            logger.info(
                f"[{self.stream_name}] WebRTC session disabled (CAMERA_WEBRTC="
                f"false): audio comes from the RTSP loop and replies go out over "
                f"/play_audio, so nothing here needs it — and every abandoned "
                f"offer made go2rtc rebuild the producer, which is what wedged "
                f"the camera"
            )
        rtsp_task = asyncio.create_task(self._rtsp_audio_loop())
        self._tasks.add(rtsp_task)
        rtsp_task.add_done_callback(self._tasks.discard)
        logger.info(f"[{self.stream_name}] CameraSession started")

    async def _init_engine(self):
        # Startup race: the config bind-mount may not be visible for the
        # first seconds after container start (observed 22:43 — all three
        # cameras initialized with a dead engine and never retried).
        deadline = time.time() + 90.0
        while True:
            try:
                await self._init_engine_once()
                return
            except Exception as e:
                if time.time() >= deadline or self._stopped.is_set():
                    logger.error(
                        f"[{self.stream_name}] engine init failed permanently: {e}"
                    )
                    return
                logger.warning(
                    f"[{self.stream_name}] engine init deferred ({e}); retrying"
                )
                await asyncio.sleep(3.0)

    async def _init_engine_once(self):
        if True:  # exceptions propagate to the retry wrapper on purpose
            model_path = self._wakeword_model_path or "config/computer.onnx"
            if not os.path.exists(model_path):
                # Bare name (e.g. 'hey_jarvis') -> built-in pretrained model
                # shipped inside the openwakeword package.
                import openwakeword

                cand = os.path.join(
                    os.path.dirname(openwakeword.__file__),
                    "resources",
                    "models",
                    model_path,
                )
                if not cand.endswith(".onnx"):
                    cand += ".onnx"
                if os.path.exists(cand):
                    model_path = cand
                else:
                    import glob as _glob

                    hits = sorted(
                        _glob.glob(
                            os.path.join(
                                os.path.dirname(cand),
                                os.path.basename(cand)[:-5] + "*.onnx",
                            )
                        )
                    )
                    if hits:
                        model_path = hits[0]
            await asyncio.to_thread(
                self._engine.initialize_models,
                model_path,
            )

    async def stop(self):
        """Set the stop flag, cancel every background task, close the PC."""
        self._stopped.set()
        vad_task = getattr(self, "_vad_consumer_task", None)
        if vad_task is not None:
            vad_task.cancel()
        for t in list(self._tasks):
            t.cancel()
        await self._cleanup()
        logger.info(f"[{self.stream_name}] CameraSession stopped")

    async def _cleanup(self):
        """Close (and forget) the WebRTC peer connection, swallowing errors.

        The PC reference is cleared FIRST so a concurrently running
        _connect() cannot accidentally close a freshly created one.
        """
        pc = self._pc
        self._pc = None
        if pc:
            try:
                await pc.close()
            except Exception:
                # Closing a peer connection that is already gone is routine; the
                # reconnect supervisor in _run() owns any real recovery.
                pass

    async def _run(self):
        """Reconnect supervisor: keep _connect() alive until stop() is called.

        Any connect failure (go2rtc down, camera rebooting, SDP mismatch)
        is logged and retried instead of killing the session.

        The pause between attempts is BACKED OFF, and after a run of unanswered
        offers the supervisor STOPS offering for a long while. Both are the fix,
        and the reason is a measured camera failure rather than tidiness: every
        `webrtc/offer` makes go2rtc rebuild this stream's producer, and an
        abandoned one leaves a session nobody reads — the camera's send queue then
        fills (193 kB observed) and blocks majestic. That is what wedged the
        living-room camera for hours, and it cost 7 offers in 12 minutes because
        the supervisor re-entered `_connect()` with no pause at all.

        Backing off is not enough on its own, though: doubling to a 5-minute cap
        still offers forever, and a session that has never once been answered is
        not going to start answering — it exists only as a playback fallback, so
        if it is not there the fallback is simply not there. After
        `_WEBRTC_GIVEUP_ATTEMPTS` unanswered attempts it stops, says so once, and
        then only re-checks every `_WEBRTC_GIVEUP_RETRY_S`. Bounded by
        construction instead of merely unlikely.
        """
        backoff = _WEBRTC_BACKOFF_MIN_S
        misses = 0
        while not self._stopped.is_set():
            if misses >= _WEBRTC_GIVEUP_ATTEMPTS:
                logger.info(
                    f"[{self.stream_name}] WebRTC gave up after "
                    f"{misses} unanswered offers — not offering for "
                    f"{_WEBRTC_GIVEUP_RETRY_S / 60:.0f} min. The camera's audio "
                    f"comes from the RTSP loop and is unaffected; only the "
                    f"backchannel playback fallback is missing."
                )
                await asyncio.sleep(_WEBRTC_GIVEUP_RETRY_S)
                misses = 0
                continue
            connected = False
            try:
                connected = await self._connect()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"[{self.stream_name}] {exc}", exc_info=True)
            if connected:
                backoff = _WEBRTC_BACKOFF_MIN_S
                misses = 0
                continue
            misses += 1
            logger.info(
                f"[{self.stream_name}] WebRTC retrying in {backoff:.0f}s "
                f"(miss {misses}/{_WEBRTC_GIVEUP_ATTEMPTS})"
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, _WEBRTC_BACKOFF_MAX_S)

    @staticmethod
    def _filter_sdp(sdp: str, drop_ip: str = "192.168.22.250") -> str:
        """Drop candidates on the macvlan host alias .250.

        go2rtc answers from .250:8555 and picks a host pair on .250 if the
        offer advertises one; packets then traverse the macvlan host path
        and get lost (all-zero windows). Keeping .250 out of the offer makes
        go2rtc send to the peer-reflexive .102 address instead.
        """
        lines = sdp.split("\n")
        out: list[str] = []
        dropped = 0
        for line in lines:
            if line.startswith("a=candidate:") and drop_ip in line:
                logger.debug(f"filter_sdp: dropping {line.strip()[:80]}")
                dropped += 1
            else:
                out.append(line)
        if dropped:
            logger.info(f"filter_sdp: dropped {dropped} candidate(s) on {drop_ip}")
        return "\n".join(out)

    @staticmethod
    def _parse_candidate(value) -> RTCIceCandidate | None:
        """Parse an ICE candidate from go2rtc's dict or bare-string form.

        Accepts both shapes the signalling channel may deliver
        (`{"candidate": "candidate:...", "sdpMid": ..., ...}` and the raw
        SDP attribute string). Returns None for malformed input instead of
        raising — a bad candidate must not tear down the whole session.
        """
        if isinstance(value, dict):
            raw = value.get("candidate", "")
            sdp_mid = value.get("sdpMid") or "0"
            sdp_ml = value.get("sdpMLineIndex")
        else:
            raw = value
            sdp_mid = "0"
            sdp_ml = None
        if sdp_ml is None:
            sdp_ml = 0
        if not raw or not raw.startswith("candidate:"):
            return None
        parts = raw.split()
        if len(parts) < 8:
            return None
        try:
            cand = RTCIceCandidate(
                component=int(parts[1]),
                foundation=parts[0].split(":")[1],
                ip=parts[4],
                port=int(parts[5]),
                priority=int(parts[3]),
                protocol=parts[2],
                type=parts[7],
                sdpMid=sdp_mid,
                sdpMLineIndex=sdp_ml,
            )
            return cand
        except (ValueError, IndexError):
            return None

    @staticmethod
    async def _add_candidate(pc: RTCPeerConnection, value):
        """Parse `value` and hand it to the PC; log-and-ignore on failure.

        Late/trickle candidates regularly arrive after the PC is closed or
        are rejected by aiortc — both are normal, never fatal.
        """
        cand = CameraSession._parse_candidate(value)
        if cand is None:
            logger.debug(f"candidate parse failed: {str(value)[:80]}")
            return
        try:
            await pc.addIceCandidate(cand)
        except Exception as e:
            logger.debug(f"candidate add failed: {e}")

    async def _connect(self):
        """Negotiate one WebRTC session. Returns True if it was ever answered.

        The bool is the supervisor's only input for its backoff: a session that
        never got an answer must be retried slowly (see _run), one that did is
        not a failure even though the socket later closes.
        """
        sig_url = (
            f"ws://{self.go2rtc_host}:{self.go2rtc_port}"
            f"/api/ws?src={self.stream_name}"
        )

        if self._pc:
            try:
                await self._pc.close()
            except Exception:
                pass
        self._pc = RTCPeerConnection()

        self._out_track = AIVoiceOutputTrack(sample_rate=TTS_PLAY_RATE)
        self._pc.addTransceiver(self._out_track, direction="sendonly")
        self._pc.addTransceiver("audio", direction="recvonly")
        logger.info(
            f"[{self.stream_name}] created sendonly track + recvonly transceiver"
        )

        @self._pc.on("track")
        async def on_track(track):
            logger.info(f"[{self.stream_name}] Incoming audio track: {track.kind}")
            await self._recv_audio(track)

        offer = await self._pc.createOffer()
        await self._pc.setLocalDescription(offer)
        offer_sdp = self._filter_sdp(offer.sdp)

        async with aiohttp.ClientSession() as sig:
            async with sig.ws_connect(sig_url) as ws:
                await ws.send_json(
                    {
                        "type": "webrtc/offer",
                        "value": offer_sdp,
                    }
                )
                answered = False
                announced = False
                ticks = 0
                wait_ticks = 0
                while not self._stopped.is_set():
                    try:
                        msg = await ws.receive(timeout=3.0)
                    except asyncio.TimeoutError:
                        if not answered:
                            # go2rtc accepted the WS but never answered the
                            # offer (seen after Frigate restarts). Retry with
                            # a fresh peer instead of hanging forever.
                            wait_ticks += 1
                            if wait_ticks >= 8:
                                logger.warning(
                                    f"[{self.stream_name}] no WebRTC answer in 24s, reconnecting"
                                )
                                return False
                            continue
                        st = self._pc.connectionState
                        if st not in ("connected", "connecting"):
                            logger.warning(
                                f"[{self.stream_name}] ICE lost ({st}), reconnecting"
                            )
                            return False
                        ticks += 1
                        if ticks % 10 == 0:
                            logger.info(
                                f"[{self.stream_name}] keepalive {ticks * 3}s ICE={st}"
                            )
                        continue

                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        st = self._pc.connectionState if answered else "None"
                        logger.warning(
                            f"[{self.stream_name}] signaling WS closed ({st}), reconnecting"
                        )
                        return answered

                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue

                    data = json.loads(msg.data)
                    t = data.get("type")
                    if t == "webrtc/candidate":
                        await self._add_candidate(self._pc, data["value"])
                    elif t == "webrtc/answer":
                        answer_sdp = data["value"]
                        logger.info(f"[{self.stream_name}] ANSWER SDP: {answer_sdp}")
                        await self._pc.setRemoteDescription(
                            RTCSessionDescription(sdp=answer_sdp, type="answer")
                        )
                        answered = True
                        logger.info(
                            f"[{self.stream_name}] WebRTC ready (bidirectional)"
                        )

                    if answered:
                        st = self._pc.connectionState
                        if st == "connected" and not announced:
                            announced = True
                            logger.info(f"[{self.stream_name}] WebRTC connected")
                            asyncio.create_task(self._delayed_attention())
                        elif st == "failed":
                            logger.warning(
                                f"[{self.stream_name}] WebRTC failed, retrying"
                            )
                            return False

        # Only reached when stop() set the flag: no session worth keeping.
        return False

    @staticmethod
    def _resample_16k(mono_48k: bytes) -> bytes:
        """Resample a 160ms mono block from 48kHz to 16kHz in a worker thread.

        Resampling per 20ms frame was too slow: it held the aiortc track lock
        long enough for the UDP socket buffer to overflow, dropping RTP
        packets and producing all-zero feed windows (35%+ vs 0% for a plain
        reader on the same stream). One polyphase pass per 160ms block is
        ~8x cheaper and runs off the event loop.
        """
        from scipy.signal import resample_poly

        arr = np.frombuffer(mono_48k, dtype=np.int16).astype(np.float32)
        return resample_poly(arr, 1, 3).astype(np.int16).tobytes()

    @staticmethod
    def _resample_generic(pcm: bytes, rate: int) -> bytes:
        """Resample s16le mono PCM from `rate` to the internal 16 kHz.

        Uses scipy's polyphase resampler (band-limited, no audible aliasing
        on speech) with the gcd-reduced up/down factors.
        """
        from scipy.signal import resample_poly

        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        g = np.gcd(16000, rate)
        up, down = 16000 // g, rate // g
        return resample_poly(arr, up, down).astype(np.int16).tobytes()

    def _loud_chunks_in_window(self) -> int:
        """How many chunks of the wake window are at least as loud as the bar.

        The window's PEAK cannot tell a VOICE from a CLICK: a click is one
        sample-wide transient and its peak is on the rail, so it passes any
        peak-based bar. Measured 20.10.2026 18:48, `camera-corridor1`: two of
        the three wake fires were on clicks (window=26210/3000 and
        32767/3000 while the room's own level was rms 442-535), and each fire
        wiped the speech buffer — so the user's command was destroyed twice by
        noise.

        A voice is SUSTAINED: many chunks, and a much higher RMS than the
        floor. This counter is the measurement of that, and it is logged on
        every wake so the threshold can be derived from the room's own numbers
        instead of argued.
        """
        try:
            return sum(
                1 for p in self._vosk_peak_win if p >= self._wake_min_peak
            )
        except Exception:
            return 0

    def _wake_loud_bar(self) -> int:
        """Per-word loud-chunk bar. The matcher already decided WHICH word it
        heard before this gate runs, so the short address gets its own bar."""
        override = getattr(self, "_wake_loud_bar_override", 0)
        if override > 0:
            return override
        matcher = getattr(self, "_vosk_wake", None)
        kind = getattr(matcher, "last_kind", "computer")
        return _DOBBI_MIN_LOUD_CHUNKS if kind == "dobbi" else _WAKE_MIN_LOUD_CHUNKS

    def _wake_energy_gate(self):
        """Decide the wake energy gate from the audio that produced the word.

        Returns `(ok, peak, loud)` — the SAME numbers that go into the log, so
        the instrument cannot disagree with the decision (07.10.2026: the log
        printed the trigger chunk while the gate judged the window maximum).

        A FINAL recogniser segment is the case that matters for the short
        address: «добби включи свет» was finalised 1.92 s after the loud 22 887
        speech, when the trailing 1.9 s window had fallen to 1751 with zero
        loud chunks, and the gate called a real wake silence. For a FINAL the
        matcher keeps the peaks of the whole segment (~8 s, bounded), and the
        sustained-loud-chunk guard still applies to those peaks: a click is
        ONE loud chunk no matter which window it is measured in.
        """
        matcher = getattr(self, "_vosk_wake", None)
        final_peak, final_loud = 0, 0
        if matcher is not None and getattr(matcher, "last_from_final", False):
            final_peak = int(getattr(matcher, "wake_evidence_peak", lambda: 0)())
            final_loud = int(
                getattr(matcher, "wake_evidence_loud", lambda bar: 0)(
                    self._wake_min_peak
                )
            )
        win = getattr(self, "_vosk_peak_win", ())
        short_peak = int(max(win)) if win else 0
        peak = max(short_peak, final_peak)
        loud = max(self._loud_chunks_in_window(), final_loud)
        bar = self._wake_loud_bar()
        return (peak >= self._wake_min_peak and loud >= bar, peak, loud)

    def _user_is_talking(self, now: float) -> bool:
        """Is the user talking to THIS room right now?

        The wake window is the signal that works in a room whose VAD never
        reports silence: the corridor's floor keeps `speech=True` indefinitely
        (consec>100 observed), so the VAD's flag cannot say "somebody is
        talking" there — the wake word can, because it is a real event.
        """
        return (
            getattr(self, "_wake_detected", False)
            and (now - getattr(self, "_last_wake_fired_at", 0.0)) < self._wake_timeout
        )

    async def _account_audio_rate(self, nbytes: int) -> bool:
        """Accumulate delivered audio against wall clock; return True if the
        stream should be restarted.

        Separate from `_rtsp_audio_loop` so the recovery decision is testable
        without driving ffmpeg, and so the "restart" signal cannot be confused
        with task cancellation (which is fatal here, see the call site).
        """
        now = time.time()
        self._rate_bytes += nbytes
        self._rate_start = self._rate_start or now
        if now - self._rate_check < 20.0:
            return False

        span = now - self._rate_start
        ratio = (
            self._rate_bytes / (span * 16000 * 2) if span > 0 else 1.0
        )
        self._rate_ratio = ratio
        self._rate_bytes = 0
        self._rate_start = now
        self._rate_check = now

        if ratio >= self._audio_rate_ok:
            # Verified recovery. The heal did something and the stream says so.
            if self._rate_starved:
                logger.info(
                    f"[{self.stream_name}] audio rate recovered: "
                    f"{ratio*100:.0f}% of real time"
                )
            self._rate_starved = 0
            self._heal_deferred_since = 0.0
            return False

        # Heal grace: the window right after a successful re-register is
        # not evidence — the new producer is still connecting, and counting
        # it re-triggers the heal that interrupts delivery again (the
        # entrance1 loop of 14.12.2026). The window itself was already
        # reset above; attempts resume after the grace.
        if now < float(getattr(self, "_heal_grace_until", 0.0) or 0.0):
            logger.info(
                f"[{self.stream_name}] ⏸ heal grace: {ratio*100:.0f}% window "
                f"ignored ({self._heal_grace_until - now:.0f}s left)"
            )
            return False

        # THE HEAL WAITS FOR THE USER TO STOP TALKING.
        #
        # The heal restarts the audio pipeline, and a restart in the middle of a
        # sentence destroys the command. Measured 20.10.2026 18:48,
        # `camera-corridor1`: the user started speaking at 18:48:16, the rate
        # watchdog declared 45 % at 18:48:21 and re-registered the stream, and
        # the word that came at 18:48:32 was cut in half and then decoded three
        # times — each fire wiping the speech buffer, so the command never
        # reached Whisper at all.
        #
        # And the heal does not even fix this fault: the watchdog's camera
        # restart at 22:08:42 did not either (the room was still starved at
        # 22:09:07). A 41-80 % rate is a WEAK LINK, not a dead producer, and
        # no restart makes a camera's WiFi faster. So the disruptive step waits
        # for a quiet moment, bounded — a room that is truly dead must still
        # recover.
        if self._user_is_talking(now):
            if not self._heal_deferred_since:
                self._heal_deferred_since = now
            waited = now - self._heal_deferred_since
            if waited < _HEAL_DEFER_MAX_S:
                logger.info(
                    f"[{self.stream_name}] ⏸ heal deferred {waited:.0f}s/"
                    f"{_HEAL_DEFER_MAX_S:.0f}s: пользователь говорит — перезапуск "
                    "потока разрезал бы команду (20.10.2026 18:48)"
                )
                return False
        else:
            self._heal_deferred_since = 0.0

        if ratio >= self._min_audio_rate:
            # The band between the two thresholds: the stream is arriving, and it
            # is arriving badly. Measured on 19.10.2026 this is where a wedged
            # `majestic` sits — the corridor at 0.30-0.71, the kitchen at
            # 0.29-0.55 — and it is BELOW what the wake path needs, because the
            # decoder is fed a stretched stream.
            #
            # It used to be called "recovered" here. That is the whole defect:
            # calling it recovered reset the counter, so a room oscillating
            # between 1% and 70% never exhausted its budget and the gateway never
            # reached the line that names `majestic restart`. Now the counter
            # keeps climbing and the heal keeps trying, which is the only honest
            # description of a room at 70%.
            self._rate_starved += 1
            logger.warning(
                f"[{self.stream_name}] ⚠ AUDIO DEGRADED: {ratio*100:.0f}% of real "
                f"time (want {self._audio_rate_ok*100:.0f}%), heal "
                f"{self._rate_starved}/{self._starve_restarts}"
            )
        else:
            self._rate_starved += 1
            logger.warning(
                f"[{self.stream_name}] ⚠ AUDIO STARVED: {ratio*100:.0f}% of real "
                f"time (min {self._min_audio_rate*100:.0f}%), attempt "
                f"{self._rate_starved}/{self._starve_restarts}"
            )
        if self._rate_starved >= self._starve_restarts:
            # ffmpeg restarts and stream re-registration did not help.
            #
            # The old text here said a manual REBOOT was the only cure. That was
            # measured twice on this hardware and is wrong as a first step: on
            # 07.10.2026 both rooms hit exactly this state (capture stuck at
            # 0.04x-0.66x real time) and `/etc/init.d/S95majestic restart` fixed
            # BOTH — the living room's `/play_audio` went 17.0 s -> 3.5 s for
            # 1 s of audio and the kitchen's capture went 0.66x -> 1.00x.
            # Capture and playback both live inside `majestic` (there is no
            # separate audio service on this firmware), so restarting it is the
            # cheapest lever and it costs the video stream for a few seconds.
            # The gateway re-registers the go2rtc producer by itself afterwards
            # — measured, unaided: `AUDIO STARVED -> DELETE -> re-registered ->
            # audio rate recovered`.
            #
            # A reboot is named only as the next step, and `Reboot` is not
            # implemented over ONVIF on OpenIPC, so it is a power cycle.
            logger.error(
                f"[{self.stream_name}] 🔴 CAMERA AUDIO DEAD — ffmpeg restart and "
                f"stream re-register did not help ({ratio*100:.0f}% of real "
                f"time). Run `/etc/init.d/S95majestic restart` on the camera "
                f"(capture and playback both live inside majestic); this "
                f"recovered it on 07.10.2026 in both rooms. Only if that fails, "
                f"power-cycle {self.stream_name} — ONVIF Reboot is not "
                f"implemented on OpenIPC."
            )
            self._rate_starved = 0
            return False

        # A DEGRADED stream is still delivering audio. DELETE + re-register
        # cannot improve a weak link, and every re-register drops audio that is
        # in flight — measured on `camera-corridor1` (20.11.2026): 342 heals in
        # 7 days while the room sat behind the repeater, and one of them cut a
        # spoken word into three separate wake fires. Keep counting toward the
        # escalation above (the operator still learns that majestic is the
        # lever), but do not churn the producer more than once per cooldown.
        # STARVED is deliberately exempt: zero bytes is a different fault and
        # a re-register is the measured remedy for a dead go2rtc producer.
        degraded = ratio >= self._min_audio_rate
        if degraded and self._last_heal_at and (
            now - self._last_heal_at < self._degraded_heal_cooldown_s
        ):
            logger.info(
                f"[{self.stream_name}] ⏸ heal skipped: weak link at "
                f"{ratio*100:.0f}% — re-register cannot fix the radio "
                f"(cooldown {self._degraded_heal_cooldown_s:.0f}s)"
            )
            return False

        self._last_heal_at = now
        try:
            _healed = await self._heal_go2rtc_stream()
        except Exception as e:
            logger.warning(f"[{self.stream_name}] starve heal error: {e}")
            _healed = False
        if _healed:
            self._heal_grace_until = now + _HEAL_GRACE_S
        return True

    async def _recv_audio(self, track):
        """Pull audio frames off the go2rtc WebRTC track until stop().

        A 10 s recv() timeout keeps the loop responsive when the producer
        goes quiet, and a non-audio frame (video keyframe, application
        data) is skipped rather than crashing the consumer.
        """
        frame_count = 0
        while not self._stopped.is_set():
            try:
                frame = await asyncio.wait_for(track.recv(), timeout=10.0)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.info(f"[{self.stream_name}] _recv_audio ended: {e}")
                break

            if not isinstance(frame, av.AudioFrame):
                continue

            frame_count += 1
            if frame_count <= 2:
                logger.info(
                    f"[{self.stream_name}] recv frame #{frame_count}: "
                    f"rate={frame.sample_rate} fmt={frame.format.name} "
                    f"layout={frame.layout.name} planes={len(frame.planes)} "
                    f"samples={frame.samples}"
                )
            # Mic audio comes from the RTSP loop (ffmpeg, raw L16, see
            # _rtsp_audio_loop) — the WebRTC audio track is not used for VAD.

    async def _heal_go2rtc_stream(self) -> bool:
        """Force go2rtc to recreate this stream's producer.

        After a camera reboot go2rtc sometimes reconnects the producer without
        the audio track (serves video-only SDP), which makes ffmpeg stall.
        Re-registering the stream forces a fresh producer that re-negotiates
        audio. Rate-limited to once per minute.
        """
        now = time.time()
        if now - self._last_heal_ts < 60.0:
            return False
        self._last_heal_ts = now

        # Resolve the source URL to (re)register.
        source_url = self.go2rtc_source_url
        derived = False
        if not source_url:
            try:
                base = f"http://{self.go2rtc_host}:{self.go2rtc_port}"
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=8)
                ) as s:
                    async with s.get(f"{base}/api/streams") as r:
                        if r.status == 200:
                            data = await r.json()
                            prods = data.get(self.stream_name, {}).get("producers", [])
                            for p in prods:
                                u = p.get("url", "")
                                if u and u.startswith("rtsp://"):
                                    source_url = u
                                    derived = True
                                    break
            except Exception as e:
                logger.warning(
                    f"[{self.stream_name}] heal: failed to query go2rtc streams: {e}"
                )
            # go2rtc's own listing is a LOSSY copy of the configured source:
            # it strips the credentials and the "#backchannel=1" fragment
            # (rtsp://root:pass@cam/stream=0#backchannel=1 comes back as
            # rtsp://cam/stream=0). Re-registering from it therefore either
            # 401s (no credentials) or, worse, succeeds without the speaker
            # track and this room stops answering out loud from the first
            # heal on. Say so loudly instead of failing quietly later.
            if derived and source_url:
                logger.warning(
                    f"[{self.stream_name}] heal: using the URL go2rtc reports "
                    f"({source_url}), which carries no credentials and no "
                    f"#backchannel=1 — set GO2RTC_SOURCE_URL_{self.stream_name.upper()} "
                    f"to the verbatim go2rtc config entry"
                )

        if not source_url:
            logger.warning(
                f"[{self.stream_name}] heal: no source URL (set GO2RTC_SOURCE_URL), cannot re-register"
            )
            return False

        # A source that points at our OWN RTSP endpoint under this same stream
        # name is self-referential: DELETE + PUT would recreate the alias with
        # itself as the source, and go2rtc would answer DESCRIBE 404 forever.
        # The internal UUID stream has the same host/port but a different path
        # and stays allowed.
        parsed = urlparse(source_url)
        own_hosts = {"127.0.0.1", "localhost", self.go2rtc_host}
        if (
            parsed.scheme == "rtsp"
            and parsed.hostname in own_hosts
            and (parsed.port or 554) == self.go2rtc_rtsp_port
            and parsed.path.lstrip("/") == self.stream_name
        ):
            logger.warning(
                f"[{self.stream_name}] heal: refused self-referential source "
                f"{source_url} — point GO2RTC_SOURCE_URL_{self.stream_name.upper()} "
                "at the camera or its internal UUID stream"
            )
            return False

        base = f"http://{self.go2rtc_host}:{self.go2rtc_port}"
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10)
            ) as s:
                # Best-effort remove the broken entry so POST creates a fresh one.
                # go2rtc quirk: the DELETE query param is named "src" but holds
                # the stream NAME ("?src=corridor"); "?name=" silently no-ops.
                try:
                    async with s.delete(
                        f"{base}/api/streams", params={"src": self.stream_name}
                    ) as r:
                        logger.info(
                            f"[{self.stream_name}] heal: DELETE stream -> HTTP {r.status}"
                        )
                except Exception as e:
                    logger.info(f"[{self.stream_name}] heal: DELETE skipped ({e})")
                # Re-register with the source URL. go2rtc-under-Frigate rejects
                # POST (400); PUT creates or updates the entry (200).
                async with s.put(
                    f"{base}/api/streams",
                    params={"name": self.stream_name, "src": source_url},
                ) as r:
                    body = (await r.read()).decode(errors="replace")[:200]
                    logger.info(
                        f"[{self.stream_name}] heal: re-registered stream -> HTTP {r.status} {body}"
                    )
                    ok = r.status in (200, 201)
                    if ok:
                        # Set here, not only at the `_account_audio_rate`
                        # call site: the RTSP loop's zero-bytes path heals
                        # through this same method and must open the same
                        # grace (15.12.2026: that path re-triggered heals
                        # ~20 s after a successful re-register).
                        self._heal_grace_until = time.time() + _HEAL_GRACE_S
                    return ok
        except Exception as e:
            logger.warning(f"[{self.stream_name}] heal: re-register failed: {e}")
            return False

    async def _rtsp_audio_loop(self):
        rtsp_url = (f"rtsp://{self.go2rtc_host}:{self.go2rtc_rtsp_port}/"
                    f"{self.stream_name}?audio=copy")
        logger.info(
            f"[{self.stream_name}] RTSP audio loop starting (ffmpeg): {rtsp_url}"
        )
        while not self._stopped.is_set():
            proc = None
            drain_task = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    rtsp_url,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-f",
                    "s16le",
                    "pipe:1",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                self._audio_epoch = time.time()
                drain_task = asyncio.create_task(
                    self._drain_ffmpeg_stderr(proc)
                )
                frame_bytes = 1280 * 2
                delivered = 0
                try:
                    while not self._stopped.is_set():
                        chunk = await asyncio.wait_for(
                            proc.stdout.readexactly(frame_bytes), timeout=20.0
                        )
                        if not chunk:
                            break
                        self._stall_count = 0
                        delivered += len(chunk)
                        # Rate accounting: the stall handlers above only fire on
                        # TIMEOUTS, i.e. when ffmpeg stops delivering altogether.
                        # They cannot see a stream that keeps delivering but at a
                        # fraction of real time — which is exactly what happened
                        # on 04.10.2026 and it went unnoticed for over an hour,
                        # with the wake word simply never firing.
                        #
                        # `break` (not an exception) is the recovery signal: it
                        # leaves the inner read loop, the `finally` reaps ffmpeg
                        # and control falls through to the reconnect below.
                        # Raising asyncio.CancelledError here would be caught by
                        # the `except asyncio.CancelledError: break` of THIS
                        # task's own handler and terminate the whole loop for
                        # good — the session would never take audio again even
                        # after the camera recovered, while still looking
                        # healthy (WebRTC connected, keepalive ticking,
                        # /health ok).
                        if await self._account_audio_rate(len(chunk)):
                            break
                        await self._feed_audio(chunk)
                finally:
                    # Runs on EVERY exit from the read loop, including the
                    # IncompleteReadError raised by the very first read — which
                    # is the case that matters. A connection that delivered
                    # nothing never started streaming at all.
                    if not self._stopped.is_set():
                        await self._audio_cycle_done(proc, delivered)
            except asyncio.IncompleteReadError:
                logger.info(f"[{self.stream_name}] RTSP ffmpeg stream ended")
            except asyncio.TimeoutError:
                self._stall_count += 1
                logger.warning(
                    f"[{self.stream_name}] RTSP ffmpeg stalled ({self._stall_count}/"
                    f"{self._heal_stalls}), restarting"
                )
                if self._stall_count >= self._heal_stalls:
                    self._stall_count = 0
                    logger.warning(
                        f"[{self.stream_name}] persistent stalls -> healing go2rtc stream"
                    )
                    try:
                        await self._heal_go2rtc_stream()
                    except Exception as e:
                        logger.warning(f"[{self.stream_name}] heal error: {e}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"[{self.stream_name}] RTSP audio error: {e}")
            finally:
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    # Bounded reap: asyncio occasionally reports 'exit status
                    # already read' and an unbounded proc.wait() then blocks
                    # FOREVER — the audio loop froze silently and the camera
                    # went deaf until a container restart (18:25 trace).
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except Exception:
                        pass
                    if drain_task is not None:
                        drain_task.cancel()
                        try:
                            await asyncio.wait_for(drain_task, timeout=2.0)
                        except Exception:
                            pass
            if not self._stopped.is_set():
                # Backoff, not a fixed 3 s: once the room is declared dead a
                # 3 s retry loop only buries every other line in the log.
                logger.info(
                    f"[{self.stream_name}] RTSP audio reconnecting in "
                    f"{self._audio_sleep:.0f}s..."
                )
                await asyncio.sleep(self._audio_sleep)

    async def _audio_cycle_done(self, proc, delivered: int) -> None:
        """Judge one ffmpeg connection now that it has ended.

        Two cases, and only the first one existed before:

        * bytes flowed -> a normal end or a stream restart; nothing to do.
        * zero bytes   -> the connection never started streaming. go2rtc had
          no producer for this stream, so ffmpeg was handed nothing and
          exited. Counted SEPARATELY because the stall counter cannot see
          it: a stall needs 20 s of silence AFTER audio has been flowing,
          so with no audio ever arriving _stall_count stays 0 forever and
          _heal_go2rtc_stream() is never called. Measured 04.10.2026 20:18:
          exactly that — 25+ reconnects, no AUDIO STARVED, no heal, no
          explanation anywhere.
        """
        if delivered > 0:
            self._dead_cycles = 0
            self._dead_total = 0
            self._audio_sleep = 3.0
            return

        self._dead_cycles += 1
        self._dead_total += 1
        err = await self._read_ffmpeg_stderr(proc) or "(пусто)"
        logger.warning(
            f"[{self.stream_name}] RTSP audio: 0 байт за соединение "
            f"({self._dead_cycles}) — ffmpeg: {err}"
        )

        # Feed the rate watchdog on the failure path too. It only ever ran
        # inside the success path, so "20 s of wall clock, zero bytes" was
        # invisible to it — the exact condition it exists to catch.
        await self._account_audio_rate(0)

        if self._dead_cycles >= self._heal_stalls:
            self._dead_cycles = 0
            logger.warning(
                f"[{self.stream_name}] нет аудио {self._heal_stalls} "
                f"попыток подряд -> перерегистрирую поток в go2rtc"
            )
            try:
                await self._heal_go2rtc_stream()
            except Exception as e:
                logger.warning(f"[{self.stream_name}] heal error: {e}")

        # `if`, not `elif`: the same cycle can heal AND declare the room dead.
        # Keyed on _dead_total because _dead_cycles was just reset above.
        if self._dead_total >= self._heal_stalls * 4:
            self._audio_sleep = 30.0
            logger.error(
                f"[{self.stream_name}] КАМЕРА БЕЗ АУДИО — соединение "
                f"устанавливается, но не приходит ни байта. Почти всегда "
                f"у go2rtc нет producer для этого потока. "
                f"ffmpeg: {err}. Продолжаю раз в 30 с."
            )

    async def _drain_ffmpeg_stderr(self, proc) -> None:
        """Continuously drain ffmpeg's stderr into a bounded tail
        (13.12.2026 wave 2.4). The pipe was previously read only at cycle
        end: a verbose ffmpeg could fill the 64 KB pipe buffer, block on
        its own stderr write, and stall the audio — with the diagnostic
        unread. The drain keeps the pipe empty; _read_ffmpeg_stderr
        serves the tail."""
        tail = getattr(self, "_ffmpeg_stderr_tail", None)
        if tail is None:
            tail = deque(maxlen=50)
            self._ffmpeg_stderr_tail = tail
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                tail.append(line.decode("utf-8", "replace").strip())
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _read_ffmpeg_stderr(self, proc) -> str:
        """Whatever ffmpeg said on its way out.

        stderr is piped and was NEVER read, so every real cause was thrown
        away while the loop logged only "reconnecting in 3s". Measured
        04.10.2026 20:18: 25 consecutive reconnects and not one line in the
        whole log said why. Since wave 2.4 a drain task owns the pipe and
        this serves its tail; the direct read remains for callers/tests
        that never started a drain.
        """
        tail = getattr(self, "_ffmpeg_stderr_tail", None)
        if tail is not None:
            # Two yields let the drain task catch up on the final lines
            # after EOF before we snapshot.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return " ".join(tail)[-300:]
        if proc is None or getattr(proc, "stderr", None) is None:
            return ""
        try:
            data = await asyncio.wait_for(proc.stderr.read(), timeout=0.5)
        except Exception:
            return ""
        if not data:
            return ""
        return data.decode("utf-8", "replace").strip()[-300:]

    def _store_tts_echo(self, pcm: bytes, rate: int = TTS_PLAY_RATE) -> None:
        """Record played TTS audio into the echo reference ring buffer,
        resampled to the 16 kHz the mic feed runs at.

        `rate` is whatever we queued on the output track (TTS_PLAY_RATE = 48 kHz).
        The resampling has to track it: a hardcoded 8k->16k stretch here would
        leave the reference 3x too long once playback moved to 48 kHz, and
        _is_echo would stop matching the mic's echo at all.
        """
        try:
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
            if len(arr) == 0:
                return
            if rate != 16000:
                if rate <= 0 or 16000 % rate:
                    # Non-integer ratio: resample properly rather than stretch.
                    from scipy.signal import resample_poly

                    g = gcd(16000, rate)
                    up = resample_poly(arr, 16000 // g, rate // g).astype(np.float32)
                else:
                    up = np.repeat(arr, 16000 // rate)
            else:
                up = arr
            n = len(up)
            i0 = self._tts_total % self._tts_ring_len
            if i0 + n <= self._tts_ring_len:
                self._tts_ring[i0 : i0 + n] = up
            else:
                first = self._tts_ring_len - i0
                self._tts_ring[i0:] = up[:first]
                self._tts_ring[: n - first] = up[first:]
            self._tts_total += n
        except Exception:
            pass

    def _is_echo(self, pcm_16k: bytes) -> bool:
        """Return True if the 16 kHz mic chunk is our own TTS echoed back.

        **Bounded by an actual playback horizon, and this bound is the fix.**
        Measured 07.10.2026 15:21, living room, silent room and nothing playing:
        `drop[muted=230 track=0 echo=32]` climbing to `echo=163` over 25 minutes
        with `Echo chunk dropped (corr)` every 2-4 s, and the wake gate refusing
        the user's word every single time with `echo_tail=+1.9s / +0.8s / +0.0s`.
        The word was HEARD (`window=24286/3000`) and blocked anyway.

        Cause: the ring buffer is never cleared, and the lag sweep reaches 46 s
        back through it. So long after any echo is possible, a speech clip from a
        previous turn is still in the ring, 44 chances at 2-46 s of lag are tried
        per chunk, and room noise matches one of them by chance often enough to
        count as our own voice. Each match then pushed the wake block 3 s further
        out (see the `now + _ECHO_TAIL_S` floor at the call sites), so the block
        never expired: `echo` climbing while `muted` stayed frozen at 230 is the
        signature — nothing was playing, so nothing could have been muted.

        Both rooms play over `/play_audio` with `CAMERA_WEBRTC=false`, so the ONVIF
        backchannel whose 3-40 s late return motivated that wide sweep is gone;
        our own voice comes back essentially at once. A horizon of
        `_ECHO_HORIZON_S` is therefore generous rather than tight, and past it a
        correlation is coincidence, not echo.
        """
        x = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32)
        n = len(x)
        if n == 0:
            return False
        play_end = float(getattr(self, "_tts_play_end", 0.0) or 0.0)
        if play_end <= 0.0 or time.time() - play_end > _ECHO_HORIZON_S:
            # Nothing of ours could still be in the air. A match now would be a
            # coincidence against a stale reference, and believing it is what
            # muted the room for half an hour.
            return False
        if self._tts_total < n + 2 * 16000:
            return False
        xn = float(np.linalg.norm(x))
        if xn < 2000.0:  # too quiet to be a played clip echo
            return False
        ring = self._tts_ring
        total = self._tts_total
        best = 0.0
        for d in range(2, 46):  # observed RTSP backchannel echo: 3-40s after playback
            ds = d * 16000
            start = total - ds - n
            if start < 0:
                continue
            i0 = int(start) % self._tts_ring_len
            if i0 + n <= self._tts_ring_len:
                seg = ring[i0 : i0 + n]
            else:
                seg = np.concatenate([ring[i0:], ring[: i0 + n - self._tts_ring_len]])
            sn = float(np.linalg.norm(seg))
            if sn < 1e-3:
                continue
            corr = float(np.dot(x, seg) / (xn * sn))
            if corr > best:
                best = corr
        return best >= self._echo_corr_threshold

    def _tap_capture(self, chunk: bytes) -> None:
        """Copy the newest 16 kHz chunk into an active enrollment capture.

        Called from _feed_audio, i.e. after echo/mute guards and resampling:
        the bytes are exactly what the wake decoder hears, not a second read of
        the camera. Bounded so a stuck deadline cannot grow memory forever.
        """
        if self._capture_buf is None or time.monotonic() >= self._capture_deadline:
            return
        if len(self._capture_buf) + len(chunk) <= 30 * 32000:
            self._capture_buf.extend(chunk)

    async def record_sample(self, seconds: float) -> bytes:
        """Record the next N seconds of this room's mic as a mono 16 kHz WAV.

        The tap is armed in-memory and filled by _feed_audio; nothing is sent
        to the camera and no ffmpeg process is started. Cancelled or empty
        captures leave no state behind.
        """
        if self._capture_buf is not None:
            # A second capture would replace the first one's buffer and its
            # finally block would clear both — a corrupt voice sample.
            raise RuntimeError("capture already active on this room")
        seconds = max(2.0, min(30.0, float(seconds)))
        self._capture_buf = bytearray()
        self._capture_deadline = time.monotonic() + seconds
        try:
            while time.monotonic() < self._capture_deadline:
                await asyncio.sleep(0.05)
            pcm = bytes(self._capture_buf or b"")
        finally:
            self._capture_buf = None
            self._capture_deadline = 0.0
        out = io.BytesIO()
        try:
            with wave.open(out, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm)
            return out.getvalue()
        except Exception:
            logger.exception(f"[{self.stream_name}] enrollment WAV build failed")
            raise

    async def _feed_audio(self, pcm: bytes, rate: int = 16000):
        if getattr(self, "manual_muted", False):
            # Operator mute from the dashboard: nothing downstream runs.
            return
        # Both early returns below DROP the user's audio before anything can
        # recognise it — the wake decoder, the VAD, the utterance buffer, Whisper.
        # They are counted because on 05.10.2026 a follow-up vanished with nothing
        # in any log to say where: the collected 7 s buffer had raw_rms=496, i.e.
        # the room and no user, while the window was open and the user was
        # speaking. "The user said nothing" and "we threw it away" look identical
        # from the outside, so the counters are what tell them apart.
        _muted = time.time() < self._speaking_until
        # Barge-in (opt-in per room): while our own TTS sounds, the chunk is
        # still resampled and echo-checked below, but instead of entering
        # the VAD/wake pipeline it is fed ONLY to the stop matcher, so a
        # shouted «заткнись» over the speaker can cancel the turn. The wake
        # matcher never sees these chunks — our own voice cannot wake us.
        _barge = _muted and bool(
            getattr(self, "_stop_barge", False)
            and getattr(self, "_stop_wake", None) is not None
        )
        if _muted and not _barge:
            if self._drop_muted == 0:
                left = self._speaking_until - time.time()
                logger.debug(
                    f"[{self.stream_name}] mic muted by our playback, "
                    f"{left:.1f}s left"
                )
            self._drop_muted += 1
            return
        # Hard echo guard: while TTS frames are still queued for playback,
        # the camera speaker is (or will be) sounding — do not feed the mic.
        if self._out_track and self._out_track.echo_active():
            self._drop_track += 1
            return

        # The wake window is a TIMER, and STT is not: measured 25.11.2026
        # 21:26 on the living room, Whisper answered «Добби включи свет.»
        # in 29.1 s against a 15 s `wake_timeout`. This check runs on every
        # chunk, so it called `_back_to_wake()` at +15 s while the transcript
        # was still being produced, and the correctly transcribed command
        # arrived with `wake_detected=False` and was discarded silently at
        # `_handle_wake_or_command` — no command, no reply, no light.
        # `_processing_utterance` spans the Whisper call AND the handling of
        # its result (`_process_utterance`), so holding the window for that
        # long is exactly the lifetime an in-flight answer needs. A missed
        # close can only DELAY `_back_to_wake()` until the next chunk; it
        # cannot keep a stale window open once STT has finished.
        if (
            not _barge
            and self._wake_detected
            and time.time() >= self._wake_expires
            and not getattr(self, "_processing_utterance", False)
        ):
            self._back_to_wake()

        if rate == 48000:
            self._resample_buf.extend(pcm)
            # 160ms at 48kHz mono = 7680 samples = 15360 bytes
            while len(self._resample_buf) >= 15360:
                block = bytes(self._resample_buf[:15360])
                del self._resample_buf[:15360]
                pcm_16k = await asyncio.to_thread(self._resample_16k, block)
                # Drop our own TTS echo (returned via the mic 8-15s later) by
                # cross-correlation with the recently played audio. This is what
                # lets the user's real answer through while silencing the echo.
                if self._is_echo(pcm_16k):
                    if _barge:
                        # Barge feeds BEFORE the echo drop (review finding,
                        # 13.12.2026): a shout over our own playback is a
                        # mixture that contains the echo, so correlation
                        # eats exactly the chunks carrying the stop word.
                        # The wake matcher never sees these chunks either
                        # way; the stop matcher's only failure mode here is
                        # a false stop, which is the safe direction.
                        await self._feed_stop_barge(pcm_16k)
                        continue
                    self._drop_echo += 1
                    now = time.time()
                    if now - self._last_echo_log > 2.0:
                        self._last_echo_log = now
                        logger.info(
                            f"[{self.stream_name}] 🔁 Echo chunk dropped (corr)"
                        )
                    # Confirmed TTS echo in the mic feed: keep the wake model
                    # suppressed while echoes keep arriving. The RTSP
                    # backchannel returns our own speech 3-40s after playback;
                    # without this a fixed window expired mid-burst and the
                    # late tail re-fired the wake. Bounded by play_end+45s:
                    # an unbounded now+N per chunk let the burst push its own
                    # deadline forward indefinitely and muted the mic for
                    # minutes after every dialogue (user: «перестала
                    # реагировать на компьютер»).
                    # Anchored to when playback ENDS, not to now.
                    #
                    # `min(now + 20, ...)` was a sliding deadline: while the reply
                    # was still sounding, every chunk that correlated with it pushed
                    # the block 20 s past the CURRENT moment, so the last echo chunk
                    # of a reply left the room deaf for 20 s after the reply ended.
                    # Measured 06.10.2026 12:40 as three consecutive refusals reading
                    # `echo_tail=+19.6s / +17.4s / +14.7s` — the user said
                    # «компьютер» three times and was told it was heard while it
                    # was blocked. Reported as "both cameras take a long time to
                    # react to «компьютер» after a confirmation".
                    #
                    # The old `+20 s` existed because the ONVIF backchannel returns
                    # our own speech 3-40 s late. That path is gone: both rooms
                    # play over `/play_audio` (`CAMERA_WEBRTC` off), and
                    # `_tts_play_end` is written after the POST returns, which is
                    # when the camera actually starts playing. So playback_end plus
                    # the same `_ECHO_TAIL_S` covers the tail, and it does not move
                    # as more echo arrives.
                    # Anchored to playback END only — no `now + _ECHO_TAIL_S`
                    # floor. The floor existed so a stale `_tts_play_end` could not
                    # park the block for a whole reply, but it also meant ANY
                    # correlation pushed the deadline out by 3 s, so a run of false
                    # echoes held the wake gate shut indefinitely. Now that
                    # `_is_echo` only believes a correlation inside
                    # `_ECHO_HORIZON_S` of real playback, this cannot accumulate.
                    self._wake_suppress_until = max(
                        self._wake_suppress_until,
                        float(getattr(self, "_tts_play_end", 0.0) or 0.0)
                        + _ECHO_TAIL_S,
                    )
                    continue
                if _barge:
                    await self._feed_stop_barge(pcm_16k)
                else:
                    self._vad_buf.extend(pcm_16k)
                    self._drain_vad_buf()
        else:
            pcm_16k = await asyncio.to_thread(self._resample_generic, pcm, rate)
            if not _barge and self._is_echo(pcm_16k):
                # Counted HERE as well as on the 48 kHz path above. The counter
                # was first added to only one of the two call sites and read
                # `echo=0` while `Echo chunk dropped (corr)` was in the log every
                # few minutes — an instrument that lies is worse than none.
                self._drop_echo += 1
                now = time.time()
                if now - self._last_echo_log > 2.0:
                    self._last_echo_log = now
                    logger.info(f"[{self.stream_name}] 🔁 Echo chunk dropped (corr)")
                # Same anchoring as the 48 kHz path above — see the comment there.
                # Same anchoring as the 48 kHz path above — see the comment there.
                self._wake_suppress_until = max(
                    self._wake_suppress_until,
                    float(getattr(self, "_tts_play_end", 0.0) or 0.0) + _ECHO_TAIL_S,
                )
                return
            if _barge:
                await self._feed_stop_barge(pcm_16k)
            else:
                self._vad_buf.extend(pcm_16k)
                self._drain_vad_buf()

    # --- bounded VAD consumer (13.12.2026 wave 2.4) -------------------------
    # _drain_vad_buf used to spawn an unreferenced create_task per 160 ms
    # chunk. Serialised by _vad_lock that only QUEUES the work: processing
    # slower than realtime (CPU load, a stall) accumulated pending tasks
    # without bound, each holding its PCM, then burst-processed stale
    # audio; an exception in a chunk task was invisible ("Task exception
    # was never retrieved" — this file shipped that dead VAD once). One
    # consumer task behind a bounded queue: drop-oldest when full, counted
    # in _vad_dropped and printed in the diag line as vadq=.

    def _ensure_vad_consumer(self):
        task = getattr(self, "_vad_consumer_task", None)
        if task is None or task.done():
            q = getattr(self, "_vad_queue", None)
            if q is None:
                q = asyncio.Queue(maxsize=_VAD_QUEUE_MAX)
                self._vad_queue = q
            task = asyncio.create_task(self._vad_consumer_loop())
            self._vad_consumer_task = task
            task.add_done_callback(self._vad_consumer_done)
        return task

    def _vad_consumer_done(self, task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                f"[{self.stream_name}] VAD consumer died: {exc!r}",
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    async def _vad_consumer_loop(self) -> None:
        q = self._vad_queue
        while True:
            chunk = await q.get()
            try:
                await self._vad_process(chunk)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    f"[{self.stream_name}] VAD chunk processing failed"
                )
            finally:
                q.task_done()

    def _enqueue_vad_chunk(self, chunk) -> None:
        q = getattr(self, "_vad_queue", None)
        if q is None:
            q = asyncio.Queue(maxsize=_VAD_QUEUE_MAX)
            self._vad_queue = q
        self._ensure_vad_consumer()
        if q.full():
            try:
                q.get_nowait()
                q.task_done()
            except asyncio.QueueEmpty:
                pass
            self._vad_dropped = getattr(self, "_vad_dropped", 0) + 1
            if self._vad_dropped % 50 == 1:
                logger.warning(
                    f"[{self.stream_name}] VAD queue full: dropped "
                    f"{self._vad_dropped} stale chunks (processing behind "
                    "realtime)"
                )
        q.put_nowait(chunk)

    def _drain_vad_buf(self):
        """Carve _vad_buf into fixed 160 ms chunks and hand them to _vad_process.

        Silero VAD needs a stable frame size, so incoming (jittery) RTSP
        data is buffered here and emitted in exact chunk_bytes units; the
        per-3s RMS/peak log and the background-noise window are updated on
        the chunk boundary.
        """
        chunk_bytes = 2560
        while len(self._vad_buf) >= chunk_bytes:
            chunk = bytes(self._vad_buf[:chunk_bytes])
            del self._vad_buf[:chunk_bytes]

            # Pre-roll: keep the last `_PREROLL_FRAMES` chunks of audio that has
            # already passed the mute and echo gates, so the moment the VAD
            # confirms speech the utterance can start at the beginning of what was
            # said rather than 0.96 s into it. Filled HERE, after the gates and
            # before any speech decision, so it can never hold muted audio.
            self._preroll.append(chunk)
            while len(self._preroll) > _PREROLL_FRAMES:
                self._preroll.pop(0)

            now = time.time()
            if now - self._last_feed_log >= 3.0:
                self._last_feed_log = now
                samples_f32 = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                rms_int = int(np.sqrt(np.mean(np.square(samples_f32))))
                peak = int(np.max(np.abs(samples_f32)))
                logger.info(f"[{self.stream_name}] feed rms={rms_int} peak={peak}")
                self._bg_window.append(rms_int)
                if len(self._bg_window) > 20:
                    self._bg_window.pop(0)

            self._tap_capture(chunk)
            self._enqueue_vad_chunk(chunk)

    def _proximity_level(self) -> float:
        """Mean raw chunk peak of the last ~2s — stable closeness proxy.

        Mean over max: two cameras can both clip at 32767 when the user stands
        between rooms, but the mean still ranks them by how much of the time
        the signal was loud.
        """
        return (
            float(sum(self._recent_peaks) / len(self._recent_peaks))
            if self._recent_peaks
            else 0.0
        )

    def _relative_level(self, level: float) -> float:
        """`level` divided by THIS room's own tracked noise floor.

        WHY THIS EXISTS — the arbiter's rule is "louder wins", and that is only
        a proximity test when every microphone has the same gain. These do not:
        the median feed rms measured 13.10.2026 is 495 in the living room, 1981
        at the entrance and 3616 in the kitchen — a ~4x spread. A raw comparison
        is therefore mostly a measurement of which mic is most sensitive, and it
        hands every tie to that room.

        Measured 13.10.2026 09:03, the user speaking directly beside the
        living-room camera and the ENTRANCE camera answering. Both rooms heard
        the same word 37 ms apart and the arbiter logged
            {'livingroom': (7303, 0), 'entrance1': (9577, 0)} -> 'entrance1'
        which reads like a correct decision. Against their own floors the same
        event was 16.2x for the living room and 6.6x for the entrance: the room
        he was next to heard it 2.5x better and lost to a microphone that is
        simply louder.

        A floor that cannot be established (`_NoiseFloor.value` stays 0.0 until
        it is seeded from the first 12 frames) scores 0, so the room stands
        down — another room answers, never the wrong one carrying the user's
        command. `_NoiseFloor` is fed `orig_rms`, which is already divided by
        32768, hence the multiplication back into raw units here.

        NOTE this changes the UNITS of the number in `arbiter[...]` log lines:
        they are now multiples of the room's own floor, not raw peaks.
        """
        floor = self._noise.value * 32768.0
        if floor <= 1.0:
            return 0.0
        return float(level) / floor

    def _init_wake_highpass(self) -> None:
        """4th-order Butterworth high-pass for the wake decoder's input.

        Measured 13.10.2026 on `camera-corridor1` (192.168.22.165). The room is
        not quiet and not clipped — it is LOW-FREQUENCY DOMINATED, and its SNR is
        15-20 dB worse than a healthy room in every band:

            band         corridor   livingroom
            0-3 kHz      +5.8 dB    +25.9 dB
            3-7 kHz     +19.9 dB    +35.0 dB

        **The microphone does pass high frequencies** — the +19.9 dB in 3-7 kHz
        is speech, clearly present. What is missing is margin, and the margin
        sits below 300 Hz.

        Replaying the camera's own speaker into its own mic (the loopback that
        worked on 12.10) through a correctly implemented filter:

            no filter      -> ['капля яда', 'включи']
high-pass 150Hz -> ['капля яда включи свет в коридоре', 'включай']

        **A crude block-FFT filter rejected this outright** — it decoded to
        nothing, which is how I first concluded a high-pass would not help. It
        had no overlap-add and its own reconstruction artefacts were destroying
        the signal. The rejection was an artefact of the implementation, not of
        the idea.
        """
        try:
            from scipy.signal import butter

            self._hp_sos = butter(
                4,
                float(self._wake_highpass_hz) / (16000.0 / 2.0),
                btype="highpass",
                output="sos",
            )
            # Shape is (n_sections, 2). Leaving it None makes sosfilt
            # return a bare array instead of (y, zf) — see _wake_audio.
            self._hp_zi = np.zeros((len(self._hp_sos), 2), dtype=np.float64)
        except Exception as exc:  # pragma: no cover - dependency missing
            self._hp_sos = None
            logger.warning(
                f"[{self.stream_name}] wake high-pass requested at "
                f"{self._wake_highpass_hz} Hz but the filter could not be "
                f"built ({exc!r}); feeding the decoder unfiltered"
            )

    def _wake_audio(self, chunk: bytes) -> bytes:
        """`chunk` as the wake decoder should hear it — high-passed if asked.

        The filter state is CARRIED between chunks (`zi`) on purpose: running a
        zero-phase or per-chunk filter over a 160 ms block would put a transient
        at every chunk boundary, and a transient every 160 ms is exactly the kind
        of edge that eats consonants. `sosfilt` is causal, so there is no such
        edge and no need for padding or overlap.

        Everything else in the wake path keeps the RAW signal: the
        `CAMERA_WAKE_MIN_PEAK` gate is a raw-peak gate, and the log line prints
        the raw trigger peak. Filtering them too would change what the gate means
        without saying so in the log.
        """
        if self._hp_sos is None:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        if len(x) < 64:
            return chunk
        from scipy.signal import sosfilt

        # With `zi` passed, sosfilt returns exactly (y, zf) and zf is the
        # state to carry. Without it — which is what happened when this was
        # first written and `_hp_zi` was still None — it returns a bare array,
        # and unpacking that raised a ValueError inside the audio path.
        y, zi = sosfilt(self._hp_sos, x, zi=self._hp_zi)
        self._hp_zi = zi
        return np.clip(y, -32768, 32767).astype(np.int16).tobytes()

    async def _stream_transcribe(self, pcm: bytes, rms_raw: float) -> str:
        """One overlapping window through the SAME Whisper endpoint as the
        full-buffer path; a failure is an empty hypothesis, never an exception
        out of the background task."""
        try:
            wav = await asyncio.to_thread(self._encode_wav, pcm)
            return (await self._fetch_transcription(
                wav, temperature="0.0", rms_raw=rms_raw)) or ""
        except Exception as exc:                                   # noqa: BLE001
            logger.warning(f"[{self.stream_name}] streaming STT window failed: {exc!r}")
            return ""

    def _stream_cancel(self) -> None:
        """Drop the in-flight window and the hypothesis history. The forced
        text is deliberately NOT cleared here: if a commit already happened,
        the utterance that was just ended must still carry it to STT."""
        task = getattr(self, "_stream_task", None)
        if task is not None and not task.done():
            task.cancel()
        self._stream_task = None
        if self._stream_st is not None:
            self._stream_st.reset()
        self._stream_stable_since = 0.0

    async def _stream_maybe_feed(self, pcm: bytes, rms_raw: float,
                                 loud: bool) -> None:
        """Background task: one window per call. Ends the utterance EARLY only
        on a committed (2-window stable) prefix AND real voice energy AND a
        quiet-enough commit age. A single loud frame or a fresh hypothesis can
        never end it — that is the failure mode of the level-only endpoints."""
        st = self._stream_st
        if st is None:
            return
        now = time.time()
        changed = await st.feed(pcm, rms_raw, now)
        if changed:
            self._stream_stable_since = now
        text = st.committed
        if (not text or not self._wake_detected or self._processing_utterance
                or time.time() < self._tts_playing_until):
            return
        committed_words = stt_words(text)
        if len(committed_words) < getattr(self, "_stream_min_words", 3):
            return
        if len(committed_words) == 2 and not any(
            w in _STREAM_COMMAND_VERBS for w in committed_words
        ):
            # «добби какая» is not a command — let the full buffer decide.
            return
        if now - self._stream_stable_since < getattr(self, "_stream_stable_s", 0.7):
            return
        if not loud:
            return
        self._stream_forced_text = text
        logger.info(
            f"[{self.stream_name}] streaming STT commit "
            f"({len(stt_words(text))}w, {st.windows} windows, "
            f"{st.last_latency_s:.2f}s/window): {text[:60]!r}"
        )
        self._stream_cancel()
        self._end_utterance(f"streaming ({len(stt_words(text))}w)")

    async def _vad_score_chunk(self, chunk):
        s16 = np.frombuffer(chunk, dtype=np.int16)
        self._ww_ring.append(chunk)
        if len(self._ww_ring) > 25:
            self._ww_ring.pop(0)
        # raw peak of this chunk — feeds the proximity arbiter
        self._recent_peaks.append(int(np.abs(s16.astype(np.int32)).max()))
        if len(self._recent_peaks) > 12:  # ~2s window
            self._recent_peaks.pop(0)
        global _ROOM_PEAKS
        _ROOM_PEAKS[self.stream_name] = (
            time.time(),
            self._proximity_level(),
        )
        orig_rms = (
            float(np.sqrt(np.mean(np.square(s16.astype(np.float64))))) / 32768.0
        )
        speech, _ = await self._vad.is_speech(s16.tobytes())
        now = time.time()

        # Only trust VAD if original audio has meaningful energy.
        # Corridor noise floor (mic AGC-boosted) sits at 0.015-0.042
        # normalized (quiet hours 0.022-0.029); ticks/artifacts reach 0.05+.
        # Distant speech (3m) sits ~0.03-0.12. Gate at ~0.0015
        # (≈ rms_int 49) to reject the idle noise floor while keeping
        # distant speech.
        if orig_rms < 0.0015:
            speech = False

        # Room noise floor: fed on EVERY frame, never reset, because it is a
        # property of the room and not of an utterance. It is what the
        # noise-based endpoint tests against; see _PauseEndpoint.
        self._noise.feed(orig_rms)
        # F1: track whether the user is speaking RIGHT NOW, against the
        # room's own floor — the same instrument the endpoint uses. A decaying
        # counter so one noise spike cannot hold it up (the counter needs a
        # couple of elevated 160 ms frames). This answers "is the user talking
        # at the pip decision instant", which is what the pip guard needs.
        thr = self._noise.value * self._noise.mult
        self._speech_rms = orig_rms
        if orig_rms >= thr:
            self._speech_run = min(self._speech_run + 1, 8)
        else:
            self._speech_run = max(self._speech_run - 1, 0)

        if now - self._last_rms_log > 2.0:
            self._last_rms_log = now
            logger.info(
                f"[{self.stream_name}] VAD rms={orig_rms:.4f} speech={speech} consec={self._vad_speech_consecutive}"
            )

        return s16, orig_rms, speech, now

    def _collect_utterance(self, chunk, speech, orig_rms, now):
        # Sliding window (6 frames = 480ms): start utterance when >=3 speech frames,
        # tolerate short pauses between syllables instead of requiring 3 consecutive.
        self._vad_window.append(1 if speech else 0)
        if len(self._vad_window) > 6:
            self._vad_window.pop(0)
        win_speech = sum(self._vad_window)

        if speech:
            self._vad_speech_consecutive += 1
            self._last_speech_at = now
            if not self._vad_has_speech:
                if win_speech >= 3 and not self._processing_utterance:
                    # Counted, because "the user started speaking AFTER the
                    # wake word" is what decides whether our acknowledgement
                    # pip may sound at all — see `_play_attention`.
                    self._speech_starts += 1
                    logger.info(
                        f"[{self.stream_name}] VAD SPEECH START rms={orig_rms} "
                        f"(pre-roll {_PREROLL_FRAMES * 0.16:.1f}s)"
                    )
                    self._vad_has_speech = True
                    self._vad_silence_frames = 0
                    if getattr(self, "_endpoint", None) is not None:
                        # A new utterance must not inherit the previous
                        # one's dip run, or it can end before it begins.
                        self._endpoint.reset()
                    # Seed with the audio that arrived BEFORE the VAD
                    # confirmed anything.

                    #
                    # `win_speech >= 3` over a 6-frame window means the
                    # utterance opens up to 0.96 s after the user actually
                    # started speaking, and until now all of that was thrown
                    # away. Measured 05.10.2026: that is the whole of «а
                    # теперь выключи» — the wake-word turns work because the
                    # wake clears the buffer and the command then starts from
                    # silence, but a follow-up spoken right after the answer
                    # arrived with its first word missing and never
                    # transcribed.
                    #
                    # Joined, NOT `extend(self._preroll)`: this is a
                    # bytearray and the pre-roll is a list of chunks, and
                    # bytearray.extend takes an iterable of INTEGERS — so that
                    # line raised `TypeError: 'bytes' object cannot be
                    # interpreted as an integer` and KILLED `_vad_process` at
                    # the first speech onset of every session. It surfaced only
                    # as `Task exception was never retrieved`, which nobody
                    # was reading. The test that was supposed to cover this
                    # only exercised the list, never the seeding, so a green
                    # suite shipped a dead VAD task.
                    self._vad_speech_buf.extend(b"".join(self._preroll))
                    self._vad_speech_buf.extend(chunk)
            else:
                self._vad_speech_buf.extend(chunk)
            self._vad_silence_frames = 0
            # ~1.44s of true floor-level audio commits an utterance.
            # Shorter runs chopped sentences at natural inter-word pauses
            # into 1.3s shards that Whisper could not assemble.
        else:
            if self._vad_has_speech:
                self._vad_silence_frames += 1
                if self._vad_silence_frames >= self._vad_silence_limit:
                    self._end_utterance("silence")
                else:
                    self._vad_speech_buf.extend(chunk)

        # Max duration by accumulated audio length (WebRTC delivers frames in
        # bursts, so wall-clock time is not a reliable cap)
        if self._vad_has_speech and len(self._vad_speech_buf) >= int(
            self._vad_max_duration * 32000
        ):
            self._end_utterance(f"cap {self._vad_max_duration:.0f}s")


    def _maybe_pause_endpoint(self, orig_rms):
        # Level-based endpoint: a pause in the LEVEL, not in Silero's
        # verdict. `speech` is deliberately NOT required to be False — in
        # this room it never is, which is the whole reason this block
        # exists.
        #
        # Gated on an ACTIVE WAKE WINDOW, not merely on "an utterance is
        # open": this room's VAD reports speech=True continuously, so the
        # television opens an utterance every 7 s and fills 7 s of buffer
        # for a transcript that _process_utterance discards one line later
        # (measured 04.10.2026 21:01-21:05: 70 ends in 4 minutes, none of
        # them a command). Endpoints on that audio would make the
        # since-boot tally meaningless — `pause` would mostly count the
        # television, and the one number that decides whether the endpoint
        # works would answer the wrong question.
        # AND NOT while our own audio may be in the room. The attention pip is
        # a loud two-tone beep played the instant the wake fires, i.e. exactly
        # when the user is starting to speak; its own decay is a level dip, and
        # the detector reads a level dip as the end of the sentence. Measured
        # 14.10.2026 17:39 on the corridor: the endpoint closed a 1.44 s
        # utterance on the pip (`ref=0.6123` — the beep is IN the reference
        # window), Whisper was handed `raw_rms=12533 peak=32767` of beep and
        # answered `Whisper empty`, and the command was never in the buffer.
        #
        # Skipped frames can never create a false end, only delay a real one,
        # which is why this window is wider than the mic mute and is separate
        # from it — over-muting costs the user's speech, over-feeding the
        # endpoint costs nothing.
        if (
            getattr(self, "_endpoint", None) is not None
            and self._vad_has_speech
            and self._wake_detected
            and time.time() >= self._tts_playing_until
        ):
            verdict, detail = self._endpoint.feed(orig_rms)
            if verdict == "end":
                self._end_utterance(f"pause ({detail})")


    def _maybe_start_streaming(self, chunk, orig_rms):
        # Streaming STT: feed ONLY while a wake window is open, like the
        # pause endpoint. The Whisper call runs in a task — awaiting it
        # here would stall _vad_process while it holds the VAD lock, i.e.
        # drop the very words we are trying to recognise.
        if (
            self._stream_st is not None
            and self._vad_has_speech
            and self._wake_detected
            and getattr(self, "_stream_task", None) is None
        ):
            task = asyncio.create_task(self._stream_maybe_feed(
                bytes(chunk), orig_rms, self._speech_run >= 3))
            self._stream_task = task

            def _stream_done(t, _self=self):
                if _self._stream_task is t:
                    _self._stream_task = None
                if not t.cancelled() and t.exception():
                    logger.warning(f"[{_self.stream_name}] streaming STT task: {t.exception()!r}")

            task.add_done_callback(_stream_done)

        # vosk wake word (rooms configured with WAKE_VOSK_MODEL_<NAME>).
        # Fed EVERY chunk, with NO VAD gate: the Silero VAD rejects 95 % of
        # chunks in this room (measured on a real 84 s recording where the
        # word was plainly audible — 21 of 419 chunks passed), and the decoder
        # then saw a sparse, discontinuous stream. That is why it fired once
        # in five attempts while the same file decoded «компьютер» four times
        # when fed continuously. The VAD exists to delimit utterances for
        # STT; it has no business discarding audio a streaming decoder needs.
        #
        # ALWAYS fed — the wake word must stay detectable at all times and
        # the decoder costs ~1.8 ms per 200 ms. Gating the FEED on
        # `_wake_detected` (added 04.10.2026) made the room deaf for the
        # whole 60 s post-wake dialogue window: the user said «компьютер»
        # again and nothing happened, which is indistinguishable from a
        # broken detector — the exact confusion `vosk diag` exists to
        # prevent. The guard belongs on the FIRING, not on the feed.

    async def _vosk_wake_step(self, chunk, s16, now) -> bool:
        if self._vosk_wake is not None:
            if not self._vosk_wake.active:
                self._vosk_wake.begin()
            self._vosk_chunks += 1
            self._vosk_last_peak = max(
                self._vosk_last_peak, int(np.abs(s16).max())
            )
            self._vosk_peak_win.append(int(np.abs(s16).max()))
            wake_pcm = self._wake_audio(chunk)
            # Dump the decoder's ACTUAL input, after _wake_audio and before
            # feed(). Everything measured outside this process saw a
            # different signal — on 13.10.2026 an external capture of the
            # same stream clipped at the rail (32768) while the gateway saw
            # 7448-11201 over the same seconds — so no offline reproduction
            # can settle a question about the live feed. These bytes can.
            if self._vosk_dump_fh is not None:
                try:
                    self._vosk_dump_fh.write(wake_pcm)
                    # Flush every chunk, deliberately. The point of this
                    # file is to be `docker cp`'d OUT of a live room, and
                    # Python's buffer would leave it empty on disk for
                    # exactly as long as the question is being asked —
                    # and lose everything on a restart.
                    self._vosk_dump_fh.flush()
                    self._vosk_dump_written += len(wake_pcm)

                    if self._vosk_dump_written >= _VOSK_DUMP_CAP_BYTES:
                        self._vosk_dump_fh.close()
                        backup = self._vosk_dump_path + ".1"
                        try:
                            if os.path.exists(backup):
                                os.remove(backup)
                            os.rename(self._vosk_dump_path, backup)
                        except Exception:
                            pass
                        self._vosk_dump_fh = open(self._vosk_dump_path, "wb")
                        self._vosk_dump_written = 0
                except Exception as e:  # never break audio for a dump
                    logger.warning(
                        f"[{self.stream_name}] vosk dump write failed, "
                        f"stopping: {e!r}"
                    )
                    self._vosk_dump_fh = None
            got_wake = await asyncio.to_thread(
                self._vosk_wake.feed, wake_pcm, is_ringing(self.stream_name)
            )
            # Emergency stop word, checked BEFORE any wake handling: in one
            # breath («компьютер, заткнись») the stop wins — firing the wake
            # first would pip and open the very window being cancelled. Fed
            # on every chunk like the wake matcher (idle and mid-turn alike):
            # while the LLM thinks, this recogniser is the only path that
            # can still hear the word.
            if await self._feed_stop_matcher(wake_pcm):
                return True
            if got_wake:
                # A wake word that HEARD always re-arms the interaction,
                # even in the middle of a dialogue — that is what a wake
                # word is for, and the old `_wake_detected` guard made the
                # room ignore the user for the whole 60 s follow-up window
                # (field case 04.10.2026: two «компьютер» decoded and
                # dropped). The only thing that must not fire twice is the
                # same breath saying the word twice, and that is a
                # sub-second event, not a minute.
                now_w = time.time()
                wake_hyp = getattr(self._vosk_wake, "last_partial", "") or ""
                energy_ok, win_peak, loud_n = self._wake_energy_gate()
                if not self._wake_gate_open(now_w, text=wake_hyp):
                    # Our own playback still in the air, or the same
                    # breath. Do NOT reset the decoder here: reset() zeroes
                    # _wake_hits, so the next chunk of the same word would
                    # fire again — that is the multi-fire measured at
                    # 07:38 and 21.10 08:38, where every fire cleared
                    # _vad_speech_buf and destroyed the command. The
                    # occurrence count in vosk_wake already prevents
                    # re-triggering on the same audio, and _wake_hits is
                    # cleared when the word truly leaves the hypothesis.
                    self._vosk_suppressed += 1
                    logger.info(
                        f"[{self.stream_name}] VOSK wake heard but not "
                        f"fired: {self._wake_gate_reason(now_w)} "
                        f"(suppressed={self._vosk_suppressed})"
                    )
                    got_wake = False
                elif not energy_ok:
                    # A decoder run on near-silence returns its most likely
                    # phrase, and «компьютер» is that phrase. Measured
                    # 06.10.2026 08:55 on the kitchen, whose microphone is
                    # dead (rms 4, -77.8 dB): `VOSK WAKE trig='компьютер'`,
                    # then Whisper given 1.15 s of rms 77 and answering
                    # «Выключи.» — a wake word and a command both invented out
                    # of nothing, and the room spoke the invention.
                    #
                    # The guard is energy, not keywords: the user's own commands
                    # measure 8000-32767 at the rail in the living room, while
                    # this room's peak never exceeds 388. There is no way to
                    # hear a word in a peak of 135.
                    #
                    # **AND THE ENERGY MUST BE SUSTAINED, not a single
                    # transient.** The peak cannot tell them apart: a CLICK
                    # is one sample-wide transient whose peak is on the rail,
                    # so it passes any peak-based bar. Measured 21.10.2026 in
                    # the corridor, on the decoder's own input (12 chunks of
                    # 160 ms = 1.9 s):
                    #
                    #     click   loud=1    peak=32768
                    #     bang    loud=5    peak=10981
                    #     voice   loud=6-8  peak=3396
                    #     WORD    loud=9-10 peak=23830-32767   (the log, 08:38)
                    #
                    # So a word is MANY loud chunks and a click is one, and
                    # the count is the discriminator. The two false wakes on
                    # 20.10.2026 18:48 were exactly the click class: their
                    # window peaks were 26210 and 32767 while the room's own
                    # level was rms 442-535.
                    #
                    # The decision is `max(self._vosk_peak_win)` — the LOUDEST
                    # chunk of the last 1.9 s — NOT the trigger chunk, because
                    # «компьютер» spans ~10 chunks at the 160 ms hop and the
                    # trigger lands at an arbitrary point inside the word.
                    # The `VOSK WAKE` line used to print only the TRIGGER
                    # chunk's peak, so a real wake read as
                    # `peak=997 min_peak=3000` and looked exactly like a gate
                    # that had failed when it had passed on the window. It now
                    # prints `window=<window max>/<threshold>`, so the number in
                    # the log is the number the decision was made on. Read that
                    # line on 07.10.2026 12:18 and it produced a false alarm for
                    # precisely this reason — the instrument was showing a
                    # different number than the one being judged.
                    # Same reasoning as the gate above: never reset the
                    # decoder on a refusal path — that zeroes _wake_hits and
                    # makes the tail of the same word fire again. The energy
                    # gate refuses a near-silence artefact; the next real
                    # word clears _wake_hits when it leaves the hypothesis.
                    self._vosk_suppressed += 1
                    logger.info(
                        f"[{self.stream_name}] VOSK wake heard but not "
                        f"fired: peak={int(np.abs(s16).max())} "
                        f"window={win_peak}/{len(self._vosk_peak_win)} "
                        f"loud={loud_n}"
                        f"/{self._wake_loud_bar()} "
                        f"< {self._wake_min_peak} — that is silence, not a "
                        f"voice (suppressed={self._vosk_suppressed})"
                    )
                    got_wake = False
            if now - self._vosk_last_log > 300.0:
                # Deliberately rare: this is a debug aid for "the room is
                # mute again", not a health line. It reports chunks fed,
                # peak, trigger/decode tallies and the decoder's own live
                # hypothesis — which is what actually settled the last two
                # silent-room investigations. Raise it to log a silent room.
                self._vosk_last_log = now
                # `floor` is the room noise level the pause endpoint tests
                # against, and `thresh` is what that becomes. Both are here
                # because the endpoint's whole behaviour is one number: if the
                # room is louder than the threshold, every frame is speech
                # and every utterance runs the full 7 s cap — which looks
                # exactly like "the endpoint does not work" and is not.
                ep = self._endpoint
                ep_txt = (
                    f" floor={self._noise.value:.4f} "
                    f"thresh={self._noise.value * self._pause_noise_mult:.4f}"
                    if ep is not None
                    else f" floor={self._noise.value:.4f} thresh=n/a"
                )
                # The three places the user's audio can be discarded before
                # anything can recognise it. Read these FIRST when a spoken
                # command does not appear: `muted` climbing means the speaker
                # timer ate it, `echo` means cross-correlation claimed it was
                # our own voice, and both being ~0 with nothing downstream
                # means the utterance never opened.
                drops = (
                    f"drop[muted={self._drop_muted} track={self._drop_track} "
                    f"echo={self._drop_echo} "
                    f"vadq={getattr(self, '_vad_dropped', 0)}]"
                )
                # The near-miss suffix, built first: mixing a conditional
                # expression into a chain of implicitly concatenated f-strings
                # leaves the following literal with no operator, which is a
                # SyntaxError I introduced once already.
                near_txt = (
                    f" near={self._vosk_wake.near_misses}"
                    f"(last {self._vosk_wake.last_near_miss!r})"
                    if self._vosk_wake.near_misses
                    else ""
                )
                _sm = getattr(self, "_stop_wake", None)
                stop_txt = (
                    f" stop_trig={getattr(_sm, 'triggers', 0)}"
                    f" stop_hyp={getattr(_sm, 'last_partial', '')!r}"
                    f" stop_skip={int(getattr(self, '_stop_skipped', 0) or 0)}"
                    f" stop_idle={int(getattr(self, '_stop_skipped_idle', 0) or 0)}"
                    if _sm is not None
                    else " stop=off"
                )
                logger.info(
                    f"[{self.stream_name}] vosk diag: "
                    f"chunks={self._vosk_chunks} suppressed={self._vosk_suppressed} "
                    f"peak_max={self._vosk_last_peak} "
                    f"triggers={self._vosk_wake.triggers} "
                    f"decodes={self._vosk_wake.decodes} "
                    f"blocked={getattr(self._vosk_wake, 'blocked_same', 0)} "
                    f"hyp='{self._vosk_wake.last_partial}' "
                    f"kind={self._vosk_wake.last_kind}"
                    f"{near_txt}{stop_txt} "
                    f"{ep_txt} {drops}"
                )
                self._vosk_last_peak = 0
            if got_wake:
                # `peak` is the raw peak of THIS chunk — the one the decoder
                # confirmed on — and it is the only direct measurement of what
                # the wake word itself sounded like. Without it the energy
                # gate above can only be tuned against ambient statistics
                # (measured: living room 77.8 % of chunks under 3000 peak,
                # median 1393), which says nothing about the word. Logged on
                # every wake so the threshold is set from a measurement and
                # not argued from a plausible story.
                logger.info(
                    f"[{self.stream_name}] VOSK WAKE "
                    f"trig='{self._vosk_wake.last_trigger_text}' "
                    f"conf='{self._vosk_wake.last_text}' "
                    f"peak={int(np.abs(s16).max())} "
                    f"window={int(win_peak)}"
                    f"/{self._wake_min_peak} "
                    f"loud={loud_n}"
                    f"/{len(self._vosk_peak_win)} "
                    f"triggers={self._vosk_wake.triggers} "
                    f"decodes={self._vosk_wake.decodes} "
                    f"kind={self._vosk_wake.last_kind}"
                )
                # **THE RECOGNISER IS NOT RESET HERE.** It used to be, and
                # that is what made ONE word fire five times: a fresh
                # recogniser receives the TAIL of the word that is still
                # arriving (the corridor delivered 08:38's word over 2.6 s of
                # wall time) and decodes it as a new «компьютер».
                # Measured 21.10.2026 08:38-08:39: five fires, and every
                # fire clears `_vad_speech_buf` — so the command the user was
                # saying was destroyed five times and the room answered
                # «Wake with no command — sending greeting».
                #
                # The matcher now decides with the OCCURRENCE COUNT in the
                # hypothesis instead: the tail leaves the count at one, and a
                # word the user says AGAIN raises it to two. The recogniser
                # rolls over on its own (`max_secs` of audio), so the context
                # still refreshes.
                # **Cross-camera arbitration BEFORE anything audible.**
                # Measured 11.10.2026 16:19: the user said «компьютер»
                # between two cameras; both decoded it 0.2 s apart and
                # BOTH played the attention pip:
                #
                #     16:19:09.444 [entrance1]  VOSK WAKE  peak=3613
                #     16:19:09.454 [entrance1]  🔔 attention pip
                #     16:19:09.637 [livingroom] VOSK WAKE  peak=1599
                #     16:19:09.651 [livingroom] 🔔 attention pip
                #
                # There was NO `arbiter[wake]` line anywhere. The wake-level
                # arbiter lived ONLY in the openWakeWord branch (on
                # `_ww_consec`/`_ww_thresh`), and every room here runs vosk —
                # so on this path it was dead code, and `_fire_wake` claimed
                # ownership and beeped unconditionally. The command-level
                # arbiter did its job later (entrance1 ceded at 16:19:17), so
                # only ONE room spoke — **but two beeps is exactly what a
                # person hears, and "answers once" is not what they heard.**
                if await self._claim_wake():
                    await self._fire_wake(
                        reason="vosk", kind=self._vosk_wake.last_kind
                    )
                return True


    async def _oww_wake_step(self, chunk, s16):
        # openWakeWord acoustic wake detector on the live 16k feed. This is
        # the reliable wake for corridor/kitchen, where Whisper transcription
        # of the keyword is unreliable (the word simply isn't in the
        # transcript). Tuned to wake ONLY on a genuine "компьютер":
        # noisy-corridor live attempts score 0.55-0.78, quiet ambient
        # 0.30-0.55. Threshold 0.58 (was 0.65 — missed real attempts at 0.62
        # in bg-noise rms~880) + a 2-chunk debounce kills transient false
        # fires, while the AGC boost still lifts a quiet "компьютер"
        # (peak ~350 -> 4000).
        #
        # SKIPPED ENTIRELY when this room decodes instead. Both detectors
        # running at once cost ~13 ms per chunk (~8 % of a core) for nothing
        # — and the acoustic head is a second, independent source of false
        # wakes, which is exactly what the livingroom must not have.
        if (
            self._vosk_wake is None
            and not self._wake_detected
            and self._engine.oww_model is not None
            and time.time() >= self._wake_suppress_until
            and time.time() - self._audio_epoch > 5.0
        ):
            # Corridor mic lost ~5-10x sensitivity after a majestic
            # restart (voice at the camera reads rms 600-1900 vs 7962
            # before; speaker-loop test confirms the capture path works,
            # just quiet). Boost the chunk BEFORE the VAD gate and AGC:
            # fixed gain preserves dynamics (unlike per-chunk peak
            # normalization, which blinds Silero), and his raw peaks
            # <=4k * 5 stay clear of clipping.
            if self.stream_name in _CORRIDOR_STREAMS:
                # Adaptive: loud speech must NOT be pushed into the rail
                # (a square-wave chunk blinds both Silero and the model —
                # 12:04 trace, raw rms 15500 x5 = clipped).
                pk0 = int(np.max(np.abs(s16)))
                g = min(5.0, 30000.0 / max(pk0, 1))
                s16 = np.clip(s16.astype(np.float32) * g, -32768, 32767).astype(
                    np.int16
                )
            raw_peak = int(np.max(np.abs(s16)))
            s16_w = s16
            # Per-room AGC target for the wake detector: the kitchen cam
            # sits behind a wall / weak WiFi link and its mic hears the
            # user 3-4x quieter than corridor (peak ~2400 vs ~9500). The
            # shared default of 4000 left its boosted chunks still too
            # quiet for openWakeWord, so distant rooms get a higher boost.
            # Normalize BOTH ways: chunks louder than target are scaled
            # DOWN to it. Otherwise a mid-distance speaker (raw peak 5k)
            # reaches the model unamplified while the same sound in a
            # quieter room gets boosted 3x — and the far room's muffled
            # copy out-scores the room the user is actually in (14:03
            # trace: corridor raw 5403 -> no boost, score <0.4; kitchen
            # raw 1973 -> x3.3 boost, score 0.87 and fired).
            # Corridor mic sensitivity dropped after a majestic restart
            # (voice raw peaks fell from ~30k to <4k); compensate with an
            # aggressive per-room target.
            _WW_TARGET_PEAK = (
                6500
                if self.stream_name == "kitchen"
                else 9000 if self.stream_name in _CORRIDOR_STREAMS else 4000
            )
            if 100 <= raw_peak:
                s16_w = np.clip(
                    s16.astype(np.float32) * (_WW_TARGET_PEAK / raw_peak),
                    -32768,
                    32767,
                ).astype(np.int16)
            if raw_peak < 100:
                self._ww_consec = 0
            elif raw_peak < 600:
                # Below the meaningful-audio floor: boosting this 10-40x
                # turns mic noise into plausible model input and scores
                # 0.6-0.8 in empty rooms (16:38/16:53 traces). Real
                # speech — even through a wall — measures >=1000.
                self._ww_consec = 0
                self._ww_recent.clear()
            else:
                # VAD gate on the RAW chunk (before AGC): per-chunk peak
                # normalization flattens amplitude dynamics and Silero
                # cannot see speech in the normalized signal. The verdict
                # is passed INTO check_wakeword so a non-speech chunk just
                # scores 0 through the normal not-wake path.
                vad_ok = await asyncio.to_thread(self._engine._ww_vad_speech, s16)
                await asyncio.to_thread(
                    self._engine.check_wakeword,
                    s16_w,
                    self._ww_thresh,
                    self.stream_name,
                    vad_ok,
                )
                sc = float(getattr(self._engine, "last_score", 0.0))
                # Clipping bang gate: door slams / dropped objects hit the
                # 24k+ peak range and transiently score high (observed
                # 0.80-0.93 at 02:21 on a corridor bang). Speech peaks
                # stay below ~20k raw; treat clipped non-speech as noise
                # unless the score is overwhelming.
                # Speech has a high crest factor (peak >> rms, ratio
                # typically 4-7x); impacts and thumps are dense waves
                # (ratio <2x) yet transiently score 0.55-0.6 on this model.
                rrms = float(np.sqrt((s16.astype(np.int64) ** 2).mean()))
                if (raw_peak > 24000 and sc < 0.85) or (
                    raw_peak > 4000 and rrms * 2 > raw_peak and sc < 0.85
                ):
                    # Clipping bang / dense impact: not speech, kill
                    # debounce state.
                    self._ww_consec = 0
                    self._ww_recent.clear()
                    sc = 0.0
                # A loud, confident detection always passes — the adaptive
                # threshold must never be able to lock the system out.
                wake = sc >= self._ww_thresh or sc >= 0.68

                # --- Debounce counter maintenance -------------------------
                # Two consecutive qualifying chunks are required before the
                # wake fires; ANY non-qualifying chunk resets the counter.
                # This branch ONLY maintains the counter — the actual fire
                # happens further below once BOTH the debounce and the
                # cross-camera ownership checks have passed.
                self._ww_recent.append(sc)
                if len(self._ww_recent) > 3:
                    self._ww_recent.pop(0)
                if not wake:
                    # Sliding window: 2 qualifying chunks out of the last
                    # 3 still count as debounced — the word's score spikes
                    # for a single 80ms chunk then decays, and strict
                    # consecutiveness missed real "компьютер" attempts.
                    if sum(1 for s in self._ww_recent if s >= self._ww_thresh) >= 2:
                        wake = True
                        sc = max(self._ww_recent)
                        if self._ww_consec == 0:
                            self._ww_consec = 1
                    else:
                        self._ww_consec = 0
                elif self._ww_consec >= 1 or sc >= 0.68:
                    # Fire is imminent (this is at least the second
                    # qualifying chunk) or the score bypasses the debounce
                    # entirely: settle cross-camera ownership NOW.
                    #
                    # Arbitration deliberately runs only at this moment,
                    # never per-chunk: _arbiter_submit sleeps through its
                    # grace window while this coroutine holds the session
                    # VAD lock, so earlier calls would stall the whole
                    # audio pipeline.
                    w_ok = await self._claim_wake()
                    if not w_ok:
                        # A closer camera claimed the same wake — abandon
                        # our candidacy entirely (no pip, no state change).
                        self._ww_consec = 0
                    elif sc >= 0.68:
                        # Loud-confident single chunk counts as fully
                        # debounced (bypass path, see `wake` above).
                        self._ww_consec = 2
                    else:
                        self._ww_consec += 1
                else:
                    # First qualifying chunk: remember it but do not
                    # arbitrate yet — single-chunk scores are too noisy
                    # to start a cross-camera contest over.
                    self._ww_consec = 1

                # --- Fire -------------------------------------------------
                # Fires only when fully debounced AND no other camera owns
                # this interaction (its pip / reply are already running);
                # late echo detections must not add a second beep or steal
                # the dialogue.
                if wake and self._ww_consec >= 2:
                    ot = self._out_track
                    speaker_active = ot is not None and (
                        ot.queue_seconds() > 0.3
                        or time.time() < self._speaking_until
                    )
                    my_lvl = self._proximity_level()
                    # Proximity comparisons run on the level relative
                    # to this room's OWN floor: the mics differ ~4x in
                    # gain, so a raw comparison makes a quiet-mic room
                    # unable to steal (5 x its owner's raw level can
                    # exceed the 32767 ceiling) and hands every tie to
                    # a loud-mic room. `my_lvl` itself stays RAW below,
                    # because the quiet-source fire bar thresholds it
                    # against 2000.
                    my_rel = self._relative_level(my_lvl)
                    # Quiet-source fire bar: 0.58 below 2000 raw peak,
                    # 0.55 above it. Computed once so the guard, its log
                    # line and the STT rescue band below cannot drift
                    # apart from each other.
                    q_tier = 0.58 if my_lvl < 2000 else 0.55
                    vetoed = False
                    # Appliance gate: a continuously running appliance
                    # (robot vacuum, hood, AC) keeps the 60s background
                    # median high — speech between words always dips back
                    # toward a quiet floor. A loud motor whine also scores
                    # 0.6-0.9 on this TTS-trained model (14:52 trace:
                    # vacuum rms ~850 -> scores 0.64/0.90 -> double fire).
                    # From inside such noise require an overwhelming score.
                    bg_med = (
                        float(np.median(self._bg_window))
                        if self._bg_window
                        else 0.0
                    )
                    if bg_med > 800 and max(sc, max(self._ww_recent or [0])) < 0.60:
                        logger.info(
                            f"[{self.stream_name}] 🧹 appliance hold — bg {bg_med:.0f} "
                            f"sc {sc:.2f} needs >=0.60"
                        )
                        self._ww_consec = 0
                        top = max(sc, max(self._ww_recent or [0]))
                        self._ww_recent.clear()
                        if top >= 0.55:
                            # Gray zone just under the bar. The bar used to
                            # be 0.92 and the rescue band 0.85-0.92: real
                            # speech over appliance noise reached 0.85-0.99
                            # while the whine topped out ~0.90, so only STT
                            # could tell them apart. When Silero VAD started
                            # gating non-speech the bar dropped to 0.60, and
                            # the same near-miss attempts now land at
                            # 0.55-0.59 — the band the rescue forgot to
                            # follow it into. Anything at or above 0.60
                            # already fires; anything below 0.55 is too weak
                            # to be worth a Whisper call.
                            self._open_stt_confirm(top)
                        vetoed = True
                    if speaker_active:
                        # Speaker is actively playing: any wake-shaped
                        # sound right now IS our own TTS/pip leaking back
                        # through the mic. Never fire on it.
                        self._ww_consec = 0
                        self._ww_recent.clear()
                    elif my_lvl < 3000 and max(sc, max(self._ww_recent or [0])) < q_tier:
                        # Quiet-source confirmation gate: a real user even
                        # at mid-distance produces peaks >3k HERE; faint
                        # through-wall copies stay under it while still
                        # scoring 0.53-0.77 on the TTS-trained model.
                        # Applies regardless of other rooms' noise (13:38
                        # trace: kitchen vacuum noise kept the old
                        # "all rooms quiet" check false and let a 0.71
                        # muffled copy fire in the livingroom).
                        logger.info(
                            f"[{self.stream_name}] 🔈 quiet-source hold — "
                            f"lvl {my_lvl:.0f} sc {sc:.2f} needs >={q_tier}"
                        )
                        self._ww_consec = 0
                        top = max(sc, max(self._ww_recent or [0]))
                        self._ww_recent.clear()
                        if top >= q_tier - 0.05:
                            # Rescue band [tier-0.05, tier): the only scores
                            # this gate can hold that are still plausibly
                            # the user — a genuine attempt landing just under
                            # the bar is exactly what a threshold cannot
                            # separate from a muffled copy. Attempts at or
                            # above the tier already pass and fire; well
                            # below the band they are too faint to be worth
                            # a Whisper call. This band used to sit at
                            # 0.60-0.72/0.85 back when the tier did; the
                            # recalibration to 0.55/0.58 left the rescue
                            # threshold behind, so the branch was dead.
                            self._open_stt_confirm(top)
                        vetoed = True
                    elif my_lvl < 3000:
                        # Ceiling matches the quiet-source hold ceiling;
                        # a gap between the two (old 2500 vs 3000) left a
                        # dead zone where neither gate ran and a muffled
                        # through-wall copy fired freely (17:43 trace).
                        # Distant-source veto: our raw signal is very quiet
                        # (<1600) while another room currently hears the
                        # same sound >=2x louder. The user is THERE; the
                        # muffled through-wall copy of "компьютер" scores
                        # deceptively high on this TTS-trained model.
                        now_ts = time.time()
                        louder = [
                            (s, p)
                            for s, (t, p) in _ROOM_PEAKS.items()
                            if s != self.stream_name
                            and now_ts - t < 3.0
                            and p >= 1.4 * max(my_lvl, 1.0)
                        ]
                        if louder:
                            s, p = max(louder, key=lambda x: x[1])
                            logger.info(
                                f"[{self.stream_name}] 🚫 distant-source "
                                f"veto — '{s}' hears {p:.0f} vs our "
                                f"{my_lvl:.0f}; wake belongs there"
                            )
                            self._ww_consec = 0
                            self._ww_recent.clear()
                            # Sticky: our own level oscillates around the
                            # 2500 ceiling chunk-to-chunk; a one-shot veto
                            # was followed 0.7s later by a fire from the
                            # next chunk (16:56 trace).
                            self._veto_until = time.time() + 5.0
                            vetoed = True
                    # Ambiguous zone: score passed the room threshold but
                    # is not overwhelming and the user is not clearly close.
                    # Rustle/cage noise lands exactly here (LR 20:39-20:45:
                    # six pips on hamster activity, lvl bursts >=3000 kept
                    # the quiet-hold from ever running). Route to Whisper
                    # confirmation instead of beeping; a bare word with no
                    # follow-up is caught by the expiry watcher.
                    qual_top = max(sc, max(self._ww_recent or [0]))
                    # A room that was recently auto-greeted but produced
                    # NO command is almost certainly playing TV/noise:
                    # humans do not re-say 'компьютер' seconds after
                    # ignoring a greeting (22:15 trace: TV burst 0.9012
                    # fired 20s after the greeting). Force such repeats
                    # through STT confirmation for a full minute.
                    recent_unanswered_greet = (
                        time.time() - self._last_auto_greet_ts < 60.0
                    )
                    if (
                        not vetoed
                        and (qual_top < 0.55 or recent_unanswered_greet)
                        and my_lvl < 3000
                        and time.time() >= self._stt_confirm_until
                    ):
                        self._ww_consec = 0
                        self._ww_recent.clear()
                        self._open_stt_confirm(qual_top)
                        vetoed = True
                    if (
                        not speaker_active
                        and not vetoed
                        and time.time() >= self._veto_until
                    ):
                        busy, olvl = _arbiter_owner_active(self.stream_name)
                        # Proximity steal: the user is clearly standing in
                        # OUR room (peak >=5x the owner's) and the owner
                        # has not even dispatched a command yet — the wake
                        # was ours, the far camera just caught the sound
                        # first. Take over so the answer sounds where the
                        # user actually is.
                        if (
                            busy
                            and not _ARB_STATE.get("cmd_sent")
                            and my_rel >= 5.0 * max(olvl, 1.0)
                        ):
                            logger.info(
                                f"[{self.stream_name}] 🥇 stealing ownership "
                                f"(rel {my_rel:.1f}x vs owner {olvl:.1f}x)"
                            )
                            busy = False
                        if busy:
                            logger.info(
                                f"[{self.stream_name}] 🤝 standing down — "
                                f"interaction owned by another room"
                            )
                            self._ww_consec = 0
                        else:
                            logger.info(
                                f"[{self.stream_name}] 🎯 Wake word (openWakeWord)"
                            )
                            await self._fire_wake(reason="oww")

    async def _vad_process(self, chunk: bytes):
        async with self._vad_lock:
            s16, orig_rms, speech, now = await self._vad_score_chunk(chunk)
            self._collect_utterance(chunk, speech, orig_rms, now)
            self._maybe_pause_endpoint(orig_rms)
            self._maybe_start_streaming(chunk, orig_rms)
            if self._vosk_wake is not None:
                if await self._vosk_wake_step(chunk, s16, now):
                    return
            else:
                await self._oww_wake_step(chunk, s16)

    def _wake_gate_open(self, now: float, text: str = "") -> bool:
        """May a wake decoded at `now` actually FIRE?

        Two things close the gate, and neither of them is `_wake_detected`:

        * `echo_tail` — we are still hearing our own playback. This is the only
          part a timer can decide, and it is deliberately short.
        * `rearm` — the same breath said the word twice. A second
          `_fire_wake()` would clear `_vad_speech_buf` and throw away the
          command being collected.

        `_wake_detected` is deliberately NOT consulted. It stays True for the
        whole post-wake dialogue window (`_wake_timeout`, 60 s), and using it
        here is what made the room ignore the user after the first trigger:
        measured 04.10.2026, two «компьютер» 8 s and 11 s after the reply were
        decoded and dropped before the third, 28 s later, got through. A wake
        word exists so that saying it gets attention — always.

        `text` is the decoder's live hypothesis. 25.11.2026 10:20:28 a loud
        «добби выключи свет» (peak 32457) was refused with `echo_tail=+0.3s`,
        only 0.3 s before the blind tail expired and 2.6 s after the previous
        1 s reply ended. Our own speech here is never a command — it is
        «Добби слушает!» (the ack) or «Включаю.» / «Выключаю.» (the reply). A
        hypothesis already carrying a command verb is therefore the user, not
        an echo, and the tail must not swallow it. Bare «добби» inside the tail
        stays refused: that is exactly what our own ack can look like to Vosk.
        """
        if now < self._wake_suppress_until:
            if not any(w in _STREAM_COMMAND_VERBS for w in stt_words(text)):
                return False
        if now - self._last_wake_fired_at < _WAKE_REARM_DEBOUNCE_S:
            return False
        return True

    def _wake_gate_reason(self, now: float) -> str:
        """Which of the two closed the gate — for the log line, so a silent
        room can be told apart from a deaf one."""
        if now < self._wake_suppress_until:
            return f"echo_tail={self._wake_suppress_until - now:+.1f}s"
        return f"same_breath={now - self._last_wake_fired_at:.1f}s"

    async def _claim_wake(self) -> bool:
        """Settle cross-camera ownership for a wake BEFORE anything is audible.

        Returns True if this room won and may beep.

        **Both detectors must go through here.** The arbitration used to live in
        the openWakeWord branch alone, which is why the vosk rooms — every room
        in this deployment — beeped together when a word landed between two
        cameras (measured 11.10.2026 16:19, pips 0.2 s apart, no `arbiter[wake]`
        line at all). A guard that only one of two paths calls is not a guard.

        Deliberately NOT called from `_fire_wake`: the oww detector arbitrates
        on its SECOND qualifying chunk and keeps scoring in between, so it needs
        the verdict before it decides whether it is debounced. Same helper, two
        call sites, one rule.

        The owner veto used to exist ONLY in the openWakeWord branch. On 02.12.2026
        17:59 entrance1 owned a wake (rel 28x, raw peak 32240) and a false corridor
        wake 2.5s later (rel 45x, raw peak 1311) walked straight into the level
        contest, became owner and swallowed entrance1's correct command. The same
        veto+5x steal rule as the oww branch is applied here BEFORE the claim is
        submitted, so a vetoed room never enters the contest.
        """
        my_rel = self._relative_level(self._proximity_level())
        busy, olvl = _arbiter_owner_active(self.stream_name)
        if (
            busy
            and not _ARB_STATE.get("cmd_sent")
            and my_rel >= 5.0 * max(olvl, 1.0)
        ):
            logger.info(
                f"[{self.stream_name}] 🥇 stealing wake ownership "
                f"(rel {my_rel:.1f}x vs owner {olvl:.1f}x)"
            )
            busy = False
        if busy:
            logger.info(
                f"[{self.stream_name}] 🤝 wake ceded — interaction owned elsewhere"
            )
            return False
        w_ok, _key, _winner = await _arbiter_submit(
            "wake",
            self.stream_name,
            my_rel,
        )
        if not w_ok:
            logger.info(f"[{self.stream_name}] 🤝 wake ceded to a closer camera")
        return w_ok

    def _current_honorific(self) -> str:
        """сэр for alexander, мэм for marina/vladislava, "" for anyone else.
        SpeakerID runs at utterance end; when it has not identified anybody,
        Добби drops the address rather than guessing one."""
        # Identity is the source of truth ONLY when it actually answered for
        # this utterance — including an empty honorific set in the UI. After
        # an identity failure the local map decides for the NEW engine uid.
        if getattr(self, "_honorific_from_identity", False):
            return str(getattr(self, "_last_honorific", "") or "")
        uid = str(getattr(self, "_last_uid", "") or "").lower()
        return str((getattr(self, "_honorific_map", None) or {}).get(uid, "") or "")

    def _next_wake_ack_phrase(self) -> str:
        phrase = self._wake_ack_pool[self._wake_ack_idx % len(self._wake_ack_pool)]
        self._wake_ack_idx = (self._wake_ack_idx + 1) % len(self._wake_ack_pool)
        h = self._current_honorific()
        return phrase.format(h=f", {h}" if h else "")

    def _arm_wake_ack(self, delay: float | None = None) -> asyncio.Task | None:
        """Arm ONE spoken acknowledgement for this address.

        A generation counter, NOT task.cancel(): cancelling a task that is
        already inside `_speak_pcm(wait=True)` cuts the audio after the mic mute
        and echo guards have been extended, leaving a half-said phrase and a
        deaf room. Superseded tasks simply wake up and see a stale generation.

        `delay` lets the bare-address path answer sooner than the 2 s used when
        the wake first fires: by then the transcript already proved no command
        followed, so there is no need to keep waiting.
        """
        self._wake_ack_gen += 1
        wait = self._wake_ack_delay if delay is None else delay
        self._wake_ack_task = asyncio.create_task(
            self._wake_ack_after_pause(self._wake_ack_gen, wait)
        )
        return self._wake_ack_task

    async def _wake_ack_after_pause(self, gen: int | None = None,
                                    delay: float | None = None) -> None:
        """Answer the address word ONLY if nobody spoke after it.

        `_speech_run` is the level-vs-room-floor counter (see _vad_process), not
        the VAD: in these rooms the VAD reports speech on television alone, so
        a VAD gate would make this phrase silent in practice. Speaking suppresses
        the acknowledgement — the command must never be talked over.

        Conditions are re-checked after synthesis too: TTS can take seconds on
        this host, and the answer may be dispatched while it runs.
        """
        if gen is None:
            gen = self._wake_ack_gen
        wait = self._wake_ack_delay if delay is None else delay
        try:
            await asyncio.sleep(wait)
            if (
                gen != self._wake_ack_gen
                or not self._wake_ack_enabled
                or not self._awaiting_command
                or self._speech_run > 0
                or time.time() - self._last_speech_at < 3.0
                or time.time() - self._last_wake_ack_at < self._wake_ack_min_gap_s
            ):
                return
            phrase = self._next_wake_ack_phrase()
            pcm = await self._tts_fetch(phrase)
            if not pcm or gen != self._wake_ack_gen or not self._awaiting_command:
                return
            await self._speak_pcm(pcm, phrase, wait=True)
            self._last_wake_ack_at = time.time()
            logger.info(
                f"[{self.stream_name}] 🎧 wake ack: '{phrase}' "
                f"after {wait:g}s of silence"
            )
        except asyncio.CancelledError:
            return

    def _announce_wake_to_nvr(self) -> None:
        """Publish this fired wake as an NVR audio event, fire-and-forget.

        The NVR is the house's event journal and a wake IS an audio event,
        but the NVR cannot detect it: its YAMNet classifier has no
        wake-word class and fires generic `speech` on any speech, the
        television included. This gateway is the authoritative detector, so
        the event travels from here into the NVR's own audio-event channel
        (see nvr_events.py).

        Called from `_fire_wake`, i.e. after arbitration -- only the room
        that actually fired announces. It must never delay or break the
        wake: the publish is a TASK, and it answers False instead of raising
        when the NVR is off or unreachable.
        """
        try:
            peak = (
                int(max(self._vosk_peak_win))
                if self._vosk_peak_win
                else int(self._proximity_level())
            )
            task = asyncio.create_task(
                nvr_events.publish_wake(
                    self.stream_name, wake=self._wake_kind, peak=peak
                )
            )
            # Keep a strong reference: the loop holds only weak ones, and a
            # collected task would silently drop the event.
            tasks = getattr(self, "_nvr_tasks", None)
            if tasks is None:
                tasks = self._nvr_tasks = set()
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        except Exception as e:  # never into the audio path
            logger.warning(
                f"[{self.stream_name}] NVR wake event not scheduled: {e!r}"
            )

    async def _fire_wake(self, reason: str, score: float = 1.0,
                         kind: str = "computer"):
        """Enter the post-wake state and announce the wake.

        Shared by both detectors so the arbitration, pip, greeting and VAD reset
        cannot drift apart between them. `kind` is the address word the decoder
        heard: «компьютер» keeps the house-standard beep and no spoken ack,
        «добби» keeps the old living-room pilot (no beep, one short spoken line
        after a real pause). Everything else about the turn is shared.
        """
        self._wake_kind = kind or "computer"
        # The address word, not the room, owns the confirmation style. The old
        # per-room flags are deliberately NOT consulted: «компьютер» must sound
        # the same in every room (beep, no spoken line), and «добби» is the
        # living-room pilot everywhere it is enabled (no beep, one short line
        # after a real pause). Keeping the flags as a second source of truth is
        # how the pilot leaked into the normal path in the first place.
        use_pip = self._wake_kind != "dobbi"
        use_ack = self._wake_kind == "dobbi"
        # The task armed below RE-CHECKS this flag after the pause, so leaving
        # the stale per-room env value here would arm an ack that can never
        # sound — no pip and no voice for «добби». The word is the source of
        # truth; keep the runtime flag in step with it.
        self._wake_ack_enabled = use_ack
        # A turn gets the address's own acknowledgement vocabulary: Добби
        # speaks with the house-elf's lines, «компьютер» keeps the neutral pool.
        # An explicit per-room override wins over BOTH address defaults — it
        # was configured precisely to replace them, and __init__ built it once.
        configured = getattr(self, "_wake_ack_configured_pool", None)
        if configured:
            self._wake_ack_pool = list(configured)
        else:
            self._wake_ack_pool = list(
                DOBBI_ACK_PHRASES if self._wake_kind == "dobbi" else _WAKE_ACK_PHRASES
            )
        self._wake_ack_idx = 0
        if self._alt_wake_tokens:
            logger.info(
                f"[{self.stream_name}] wake kind={self._wake_kind} "
                f"pip={int(use_pip)} ack={int(use_ack)}"
            )
        # Claim global interaction ownership so other rooms' detectors stand
        # down for this exchange.
        _arbiter_set_owner(self.stream_name, self._relative_level(self._proximity_level()))
        self._wake_cmd_sent = False
        self._last_fire_ts = time.time()
        self._last_wake_fired_at = time.time()
        self._wake_detected = True
        self._wake_expires = time.time() + self._wake_timeout
        self._followup_is_question = False
        # A real wake word was HEARD, so the next utterance is the user's whatever
        # it sounds like. The follow-up window opened by our own reply is the
        # opposite case and says so here — see _handle_wake_or_command.
        self._followup_only = False
        # The wake word is the only unambiguous reset of the cascade breaker:
        # it is what proves a person is present, not our own voice.
        self._followup_chain = 0
        # A NEW wake starts a NEW command: any prefix committed from the old
        # utterance must not be dispatched as the answer to this one.
        self._stream_cancel()
        self._stream_forced_text = ""
        self._ww_consec = 0
        self._ww_recent.clear()
        # F2: a late wake (we are already awaiting a command) must NOT clear the
        # command buffer — the user's command is in flight and must survive.
        # Measured 12:27 and 21.10 08:38: a second fire of one spoken word wiped
        # _vad_speech_buf, and Whisper got 7 s of room noise instead of the
        # command. Only the FIRST wake clears the slate.
        if not self._awaiting_command:
            # Reset VAD collection: corridor's permanent noise floor keeps
            # _vad_has_speech=True indefinitely (consec>100 observed), so the
            # post-wake command would otherwise be drowned inside a noise buffer
            # that never hits the silence limit. Start the command utterance from a
            # clean slate.
            self._vad_has_speech = False
            # KEEP a bounded tail of what the user already spoke. The comment
            # below used to justify clearing everything ("audio from BEFORE the
            # wake word is not part of the command") — that is only true when
            # there is a pause after the address. Spoken in one breath, the
            # command IS in this buffer, and clearing it is what sent «кан» to
            # L2 for a minute on 24.11.2026. The VAD still restarts from a clean
            # slate; a new onset appends to the kept tail rather than replacing
            # it. Old noise is capped at _WAKE_KEEP_BEFORE_S seconds.
            _keep_bytes = int(_WAKE_KEEP_BEFORE_S * 32000)
            if len(self._vad_speech_buf) > _keep_bytes:
                del self._vad_speech_buf[:-_keep_bytes]
            # How many times the VAD has opened an utterance. The wake word is
            # remembered here, so the acknowledgement pip can tell "the user is
            # ALREADY speaking" from "the room is quiet" — the pip must not land on
            # the command. Measured 20.10.2026 17:03, `camera-corridor1`:
            #
            #     17:03:38.358  VOSK WAKE 'компьютер'
            #     17:03:39.074  🔔 attention pip (vosk)
            #     17:03:39.082  VAD SPEECH START        <- the command, 8 ms later
            #     17:03:41.192  Whisper IN: 2.48s raw_rms=11144 peak=32767
            #     17:03:41.814  Whisper OK: 'выключи'
            #
            # The buffer held the PIP (988 Hz then 1319 Hz, at the rail) and no
            # speech at all: the user's sentence was never recorded, and Whisper
            # turned a two-tone beep into a one-word command. The bare verb then
            # borrowed the previous turn's device — the coffee maker — and the room
            # answered «На кухне уже выключено».
            self._speech_starts_at_wake = self._speech_starts
            # Drop the pre-roll separately: the bounded tail of the speech
            # buffer kept above already carries the pre-wake audio, so keeping
            # this too would append the same bytes twice at the next onset.
            #
            # For a follow-up nothing is cleared: that window has no wake word
            # to cut at, and its whole point is to start where the speech did.
            self._preroll.clear()
            self._vad_speech_consecutive = 0
            # How many utterances the VAD has opened SINCE THE WAKE WORD. It is
            # reset here, so the acknowledgement pip can tell "the user is ALREADY
            # speaking" from "the room is quiet" — see `_play_attention`.
            self._speech_starts = 0
            # The wake word's own frames are not command speech: reset the
            # clock the ack gate reads, so a bare address still gets its short
            # confirmation while a command spoken afterwards suppresses it.
            self._last_speech_at = 0.0
            if getattr(self, "_endpoint", None) is not None:
                self._endpoint.reset()
            self._vad_silence_frames = 0
        # Whether we cleared or not, we are now awaiting a command. A late wake
        # must not undo the buffer the command is being collected into.
        self._awaiting_command = True
        if use_pip:
            asyncio.create_task(self._play_attention(reason, guard_speech=True))
        # A bare address used to be confirmed by the beep. In a room that has
        # swapped the beep for a voice (pilot: livingroom only), a real pause
        # gets ONE short spoken line; a command in the same breath suppresses
        # it. Other rooms keep their beep and stay completely silent here.
        if use_ack:
            self._arm_wake_ack()
        self._wake_expires = min(self._wake_expires, time.time() + 14.0)
        # The NVR's event journal gets the wake too -- it is an audio event
        # that the NVR's own classifier could never detect. Fire-and-forget:
        # a dead NVR costs a log line, never this wake.
        self._announce_wake_to_nvr()

    async def _confirm_expiry_watch(self):
        """Confirm window closed with ZERO utterances: that pattern is a bare
        'компьютер' spoken into an otherwise quiet room (the word triggered
        oww, the user then waits). Greet them. Noise sources (hamster cage,
        vacuum) never stay silent — they keep feeding garbage transcripts,
        which drop without a pip."""
        try:
            await asyncio.sleep(11.5)
        except asyncio.CancelledError:
            return
        if (
            time.time() >= self._stt_confirm_until
            and not self._confirm_saw_text
            and not self._wake_detected
        ):
            logger.info(f"[{self.stream_name}] 🔎 confirm window silent — bare wake")

    def _open_stt_confirm(self, sc: float) -> None:
        """Gates held a decent oww score (appliance/quiet-source). Do not pip;
        open a short window during which the next VAD utterance goes to
        Whisper. A live «компьютер» in the transcript then fires the real
        wake; garbage transcripts just expire silently. This rescues strong
        attempts that threshold gates cannot separate from noise (kitchen
        trace: real 0.91 vs vacuum 0.90 — only STT tells them apart)."""
        if time.time() < self._stt_confirm_until:
            # A window is already open. Two gates in the same cascade can hit
            # their rescue bands on one chunk (appliance holds first and clears
            # the score ring, the quiet-source gate then re-reads the bare
            # chunk score) — stacking a second expiry watcher would greet the
            # same silent room twice, and the refreshed deadline would keep
            # Whisper listening longer than a single window should.
            return
        self._stt_confirm_until = time.time() + 10.0
        self._confirm_saw_text = False
        asyncio.create_task(self._confirm_expiry_watch())
        logger.info(
            f"[{self.stream_name}] 🔎 oww {sc:.2f} held — waiting for STT "
            f"confirmation utterance"
        )

    def _apply_ns(self, audio_f: np.ndarray):
        """SpeexDSP noise suppression — strips stationary noise (distant speech)."""
        try:
            from speexdsp_ns import NoiseSuppression

            ns = NoiseSuppression.create(frame_size=256, sample_rate=16000)
            clean = []
            for i in range(0, len(audio_f) - 255, 256):
                clean.append(
                    ns.process(audio_f[i : i + 256].astype(np.int16).tobytes())
                )
            return (
                np.frombuffer(b"".join(clean), dtype=np.int16).astype(np.float32),
                True,
            )
        except Exception as exc:
            logger.warning(f"[{self.stream_name}] NS error: {exc}")
            return audio_f, False

    def _preprocess_audio(
        self, buf: bytes
    ) -> tuple[bytes | None, bytes | None, float, dict]:
        samples = np.frombuffer(buf, dtype=np.int16)
        duration_s = len(samples) / 16000.0
        rms_raw = float(np.sqrt(np.mean(np.square(samples.astype(np.float32)))))
        peak_raw = int(np.max(np.abs(samples)))
        rms_dB = 20 * np.log10(max(rms_raw, 1) / 32768)

        # Minimum duration gate — very short utterances produce garbage
        if duration_s < 0.5:
            logger.info(
                f"[{self.stream_name}] ⏩ Too short ({duration_s:.2f}s rms={rms_raw:.0f} peak={peak_raw})"
            )
            return None, None, duration_s, {}

        # Minimum energy gate vs adaptive background floor.
        # Corridor noise sits at rms 500-1400; distant speech (3m) ~950-2500.
        bg = float(np.median(self._bg_window)) if self._bg_window else 0.0
        min_rms = max(350, 1.15 * bg)
        if rms_raw < min_rms and not self._wake_detected:
            # NS rescue: distant speech sits inside the noise floor — try
            # cleaning first. Only keep the cleaned signal if it is still
            # strong speech (rms >= 400); otherwise the utterance is just
            # noise and must be dropped, not forwarded to Whisper as garbage.
            cleaned, ns_ok = self._apply_ns(samples.astype(np.float32))
            rms_clean = float(np.sqrt(np.mean(np.square(cleaned))))
            if ns_ok and rms_clean >= 400:
                logger.info(
                    f"[{self.stream_name}] 🛟 NS rescue: rms {rms_raw:.0f} -> clean {rms_clean:.0f} (bg={bg:.0f})"
                )
                samples = cleaned.astype(np.int16)
                rms_raw = rms_clean
            else:
                logger.info(
                    f"[{self.stream_name}] ⏩ Too quiet (rms={rms_raw:.0f} peak={peak_raw} dB={rms_dB:.1f} bg={bg:.0f} min={min_rms:.0f})"
                )
                return None, None, duration_s, {}

        # Speech-energy ratio gate — count chunks with real energy.
        # Background noise ~190-500 int16 (AGC), speech chunks ~800+,
        # distant speech (3m) chunks ~400-900.
        chunk_samples = 1280  # 80ms at 16kHz
        total_chunks = len(samples) // chunk_samples
        if total_chunks > 0:
            reshaped_samples = samples[: total_chunks * chunk_samples].reshape(
                total_chunks, chunk_samples
            ).astype(np.float32)
            chunk_rms = np.sqrt(np.mean(np.square(reshaped_samples), axis=1))
            speech_chunks = int(np.sum(chunk_rms >= 400))
        else:
            speech_chunks = 0
        speech_ratio = speech_chunks / max(total_chunks, 1)
        # Post-wake commands must always reach STT: the user is talking to
        # the device and short words (e.g. «свет») yield a low ratio
        # because of the silence tail the VAD appends.
        if speech_ratio < 0.35 and not self._wake_detected:
            logger.info(
                f"[{self.stream_name}] ⏩ Low speech ratio ({speech_ratio:.0%}={speech_chunks}/{total_chunks} rms={rms_raw:.0f} dB={rms_dB:.1f})"
            )
            return None, None, duration_s, {}

        # Adaptive peak normalization (max 20x gain for distant speech)
        audio_f = samples.astype(np.float32)

        # Noise suppression is ONLY for clearly distant/quiet speech. In a
        # busy corridor (other people talking) the noise is non-stationary
        # speech, which SpeexDSP cannot separate — applying NS there just
        # mutilates the user's own voice. So near-field commands pass through
        # untouched and Whisper gets the original (user-dominant) spectrum.
        ns_applied = False
        # Kitchen's permanent appliance hum (fridge/vent, ~600 rms, 30-400Hz)
        # sits above the generic quiet-speech threshold and drowns its distant
        # mic — Whisper returns "взвввв" garbage for that room. Give kitchen
        # NS at a higher rms cutoff so its hum is stripped before STT.
        # Noise-suppression cutoff, per room and identical across rooms by ENV.
        #
        # It used to be hardcoded `800 if kitchen else 400`, because the kitchen's
        # mic AGC lifts its hum and SpeexDSP on that hum returned «взвввв» garbage.
        # That is a per-room calibration baked into shared code, so no room could
        # be retuned without editing the module — and it cannot be re-measured
        # now: the kitchen's microphone is dead (rms 4, -77.8 dB), so the floor
        # that justified 800 no longer exists to measure. 0 => 400.
        ns_rms_gate = self._ns_rms_gate or 400
        if rms_raw < ns_rms_gate and len(audio_f) >= 256:
            audio_f, ns_applied = self._apply_ns(audio_f)

        peak = np.max(np.abs(audio_f))
        gain_applied = 1.0
        if peak > 0:
            gain = min(32767.0 / peak, 20.0)
            if gain > 1.5:
                audio_f = np.clip(audio_f * gain, -32768, 32767)
                gain_applied = gain
        buf_processed = audio_f.astype(np.int16).tobytes()
        buf_raw = samples.astype(np.int16).tobytes()

        stats = {
            "rms_raw": rms_raw,
            "peak_raw": peak_raw,
            "rms_dB": rms_dB,
            "gain_applied": gain_applied,
            "ns_applied": ns_applied,
        }
        return buf_processed, buf_raw, duration_s, stats

    async def _process_stt(
        self, buf_processed: bytes, buf_raw: bytes, duration_s: float,
        stats: dict, forced_text: str = "",
    ) -> str | None:
        wav = await asyncio.to_thread(self._encode_wav, buf_processed)

        # Best-effort dump. Two destinations, and the reason is 15.10.2026:
        # `/tmp/utterances/` inside the container is a tmpfs, it is wiped by every
        # restart, and that is exactly why the STT level threshold could not be
        # derived — the silence samples were gone before they were measured.
        # `CAMERA_UTTERANCE_DUMP` points at a HOST directory that survives, and
        # each file is accompanied by a manifest line written once the transcript
        # is known, so a sample carries its own verdict and the two classes
        # (usable transcript / noise) can be told apart without re-reading logs.
        dump_path = ""
        dump_dir = self._utterance_dump
        if dump_dir:
            try:
                import os

                os.makedirs(dump_dir, exist_ok=True)
                dump_path = os.path.join(
                    dump_dir, f"{self.stream_name}_{int(time.time())}.wav"
                )

                def _write(data, path=dump_path):
                    with open(path, "wb") as f:
                        f.write(data)

                await asyncio.to_thread(_write, wav)
                # Bounded retention (13.12.2026 wave 2.7): prune this room's
                # oldest samples every 20 writes so the host dump dir cannot
                # grow forever (it reached ~160 MB / 1088 files in 2 weeks).
                self._dump_writes = getattr(self, "_dump_writes", 0) + 1
                if self._dump_writes % 20 == 0:
                    self._prune_utterance_dump(dump_dir)
            except Exception as exc:                                    # noqa: BLE001
                dump_path = ""
                logger.warning(
                    f"[{self.stream_name}] utterance dump failed: "
                    f"{exc or type(exc).__name__}"
                )
        else:
            # Keep the old tmpfs dump: it is free and it does not survive a
            # restart, but it costs nothing and is useful inside a live session.
            try:
                import os

                os.makedirs("/tmp/utterances", exist_ok=True)

                def _save_debug_wav(wav_data, ts):
                    with open(f"/tmp/utterances/u_{ts}.wav", "wb") as f:
                        f.write(wav_data)

                await asyncio.to_thread(_save_debug_wav, wav, int(time.time()))
            except Exception:
                pass

        logger.info(
            f"[{self.stream_name}] 🎤 Whisper IN: {duration_s:.2f}s "
            f"raw_rms={stats['rms_raw']:.0f} peak={stats['peak_raw']} "
            f"dB={stats['rms_dB']:.1f} gain={stats['gain_applied']:.1f}x "
            f"ns={int(stats['ns_applied'])} wav={len(wav)}B"
        )
        # Speaker ID now runs in _process_utterance for ALL utterances,
        # not just post-wake ones. Here we only do Whisper transcription.
        txt = (forced_text.strip() if forced_text else await self._fetch_transcription(
            wav, rms_raw=float(stats.get("rms_raw") or 0.0)))
        if forced_text:
            logger.info(f"[{self.stream_name}] ⚡ using confirmed streaming prefix "
                        f"(no full-buffer Whisper call): {txt[:60]!r}")

        def _manifest(verdict: str) -> None:
            """Append one self-describing line per utterance.

            Written here rather than before the transcript because the verdict IS
            the thing the threshold has to be derived from: on 15.10.2026 the
            only "garbage" class available was three log lines, and every attempt
            to classify them by eye produced a threshold that had to be removed
            again the same day.
            """
            if not dump_path:
                return
            import json
            import os

            row = {
                "ts": int(os.path.basename(dump_path).rsplit("_", 1)[-1][:-4]),
                "room": self.stream_name,
                "dur_s": round(float(duration_s), 3),
                "raw_rms": int(stats.get("rms_raw") or 0),
                "peak_raw": int(stats.get("peak_raw") or 0),
                "rms_dB": round(float(stats.get("rms_dB") or 0.0), 1),
                "gain": round(float(stats.get("gain_applied") or 0.0), 2),
                "ns": int(stats.get("ns_applied") or 0),
                "wav": os.path.basename(dump_path),
                "text": (txt or "")[:120],
                "verdict": verdict,
                # `verdict` is WHISPER'S OUTCOME and is NOT the class an STT level
                # gate needs. Measured 19.10.2026 over 48 labelled samples: the
                # "transcript" side contained «какаякакаякакая» at raw_rms=1090,
                # which is the room floor with nothing in it, and the "empty" side
                # contained three buffers at rms 7483-10264 with peak 32768, which
                # is loud clipped speech the recogniser failed on.
                #
                # So the two sides overlap on every statistic tried: buffer peak
                # (40 of 40 transcripts sit inside the empty range) and the
                # fraction of frames above the sample's own floor (transcripts
                # 0.000..0.703 against empties 0.000..0.300). That is the second
                # time a threshold has been removed for this reason (15.10.2026)
                # and the cause is identical: the criterion was "did Whisper
                # return something", which is a fact about a MODEL, not about
                # the room.
                #
                # `label` is for a human: "speech" / "silence" / "" (unknown).
                # Empty by default, and anything deriving a threshold from this
                # file must refuse to substitute `verdict` for it — that
                # substitution is the mistake, twice.
                "label": "",
            }
            with open(os.path.join(dump_dir, "manifest.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        try:
            await asyncio.to_thread(_manifest, "empty" if not txt else "transcript")
        except Exception:                                                # noqa: BLE001
            pass

        self._last_utt_peak = int(stats.get("peak_raw") or 0)
        # How long this utterance was, and when it ended. Both are needed to tell
        # the wake word's OWN audio from a command that followed it, by TIME
        # rather than by what Whisper happened to write — see _is_wake_word_alone.
        self._last_utt_dur = float(duration_s)
        self._last_utt_end_ts = time.time()
        if (not txt or not is_valid_text(txt)) and self._wake_detected:
            # Post-wake rescue: NS may have eaten the consonants of a
            # distant command — retry the unprocessed signal.
            logger.info(
                f"[{self.stream_name}] 🔁 Post-wake retry raw signal (wake={self._wake_detected})"
            )
            txt = await self._fetch_transcription(
                await asyncio.to_thread(self._encode_wav, buf_raw),
                temperature="0.0",
                rms_raw=float(stats.get("rms_raw") or 0.0),
            )
        if not txt or not is_valid_text(txt):
            if not txt:
                logger.info(
                    f"[{self.stream_name}] ❌ Whisper empty for {len(buf_processed)}-byte ({duration_s:.2f}s)"
                )
            else:
                logger.info(f"[{self.stream_name}] ❌ Rejected: '{txt[:60]}'")
                try:
                    await asyncio.to_thread(_manifest, "rejected")
                except Exception:                                        # noqa: BLE001
                    pass
            return None

        logger.info(f"[{self.stream_name}] ✅ Whisper OK: '{txt[:60]}'")
        return txt

    async def _handle_stt_result(self, txt: str, uid: str | None,
                                 env: list[float] | None = None) -> None:
        # --- Gray-zone STT confirmation ------------------------------------
        # A gate held a decent oww score and opened a confirmation window.
        # The utterance just transcribed decides: live «компьютер» -> full
        # wake (pip, ownership, command window); anything else -> drop.
        if not self._wake_detected and time.time() < self._stt_confirm_until:
            self._stt_confirm_until = 0.0
            self._confirm_saw_text = True
            # The oww detector ALREADY matched the wake sound (that is why
            # this window is open). The confirming utterance is the COMMAND
            # that follows the word — it does NOT contain «компьютер» again.
            # So confirmation = Whisper produced real speech, not silence/
            # hallucination; the text itself becomes the command.
            # Never confirm on an echo of our own last reply: delayed RTSP
            # return of TTS audio is LOUD (passes any raw-energy gate) and
            # transcribes into valid text -> camera would interview itself.
            norm_c = txt.lower().strip(" .,!?-")
            if self._last_tts_reply and _echo_of_reply(norm_c, self._last_tts_reply):
                logger.info(f"[{self.stream_name}] ❌ stt-confirm: echo of own reply")
                return
            sane = (
                bool(txt.strip())
                and is_valid_text(txt)
                and getattr(self, "_last_utt_rms_raw", 0.0) >= 750.0
            )
            if not sane and txt.strip():
                logger.info(
                    f"[{self.stream_name}] ❌ stt-confirm dropped: raw rms "
                    f"{getattr(self, '_last_utt_rms_raw', 0):.0f} < 750 "
                    f"(amplified ambient noise)"
                )
                return
            if sane:
                # Whisper hallucinates fluent garbage over ambient noise
                # ('и пей девочка, ой, блядь...' passed is_valid_text;
                # 'короче к лицо если придать мне ничего больше не рассыпать'
                # had all-unique words). SpeakerID also reports 0.97 on such
                # amplified noise. The only honest discriminator left: RAW
                # capture energy — real commands measure rms >=1100 even
                # through a wall; hamster rustle boosted 6x sits at ~640.
                words = re.findall(r"[а-яёa-z0-9]+", txt.lower())
                top = max((words.count(w) for w in set(words)), default=0)
                if len(words) < 2 or top > 2:
                    logger.info(
                        f"[{self.stream_name}] ❌ stt-confirm looks like "
                        f"hallucination ({len(words)}w, maxrep {top})"
                    )
                    return
            if sane:
                logger.info(
                    f"[{self.stream_name}] ✅ STT confirmed wake via command: "
                    f"'{txt[:60]}'"
                )
                won, _, winner = await _arbiter_submit(
                    "wake",
            self.stream_name,
            self._relative_level(self._proximity_level()),
                )
                if not won:
                    logger.info(
                        f"[{self.stream_name}] 🤝 stt-confirm ceded to '{winner}'"
                    )
                    return
                _arbiter_set_owner(self.stream_name, self._relative_level(self._proximity_level()))
                self._wake_cmd_sent = False
                self._last_fire_ts = time.time()
                self._wake_detected = True
                self._wake_expires = time.time() + self._wake_timeout
                asyncio.create_task(self._play_attention("oww", guard_speech=True))
            else:
                logger.info(
                    f"[{self.stream_name}] ❌ stt-confirm dropped: '{txt[:50]}'"
                )
                return
        norm = txt.lower().strip().strip(".,!? -")
        if norm in (
            "готов",
            "да",
            "го",
            "начинаем",
            "начали",
            "готово",
            "ок",
            "окей",
            "давай",
        ):
            logger.info(f"[{self.stream_name}] ✅ Acknowledge: '{txt[:60]}'")
            await self._play_attention("ack")
            self._back_to_wake()
            return
        # Anti-loop and the reply-overlap backstop, both behind ONE horizon. Extracted
        # into a method so they can be CALLED: grepping the source for the guard
        # is the wrong instrument, because both rules are written in these very
        # comments as the mistakes they are, so a search finds the counter-example
        # it is trying to prove absent. Returns which guard fired, so the log
        # line names it instead of both reading "echo".
        echo = self._transcript_is_echo(norm)
        if echo == "repeat":
            logger.info(f"[{self.stream_name}] ❌ Echo repeat, ignoring: '{txt[:60]}'")
            return
        if echo == "reply":
            logger.info(
                f"[{self.stream_name}] ❌ Echo of TTS reply, ignoring: '{txt[:60]}'"
            )
            return
        self._last_transcript = norm
        self._last_transcript_at = time.time()
        if uid and uid != "unknown":
            logger.info(f"[{self.stream_name}] 👤 Speaker: {uid} | '{txt[:60]}'")
        logger.info(
            f"[{self.stream_name}] 🔍 _handle_stt_result -> _handle_wake_or_command: "
            f"wake_detected={self._wake_detected}, txt={txt[:60]!r}"
        )
        await self._handle_wake_or_command(txt, uid or "camera", env=env)

    def _strip_wake_words(self, text: str) -> str:
        """Remove EVERY configured address word from a transcript.

        The old strip knew only the hard-coded `wake_keyword` («компьютер»), so
        a repeated address survived intact, went to the router and bought an L2
        monologue (24.11.2026 12:33). Tokens are matched as WHOLE WORDS: the
        allowlist contains the short form «комп», and an unanchored replace
        would turn «компот» into «от». Glued repeats of one token are collapsed
        first, which preserves the earlier «компьютеркомпьютер» behaviour.
        Since 26.11.2026 the alternate address is «домовой» (already in
        `self._wake_tokens`) plus the two Whisper spellings in
        `DOBBI_STRIP_VARIANTS`, applied only on an alternate-address turn.
        """
        if not text:
            return text
        extra = (
            DOBBI_STRIP_VARIANTS
            if getattr(self, "_wake_kind", "") == "dobbi"
            else frozenset()
        )
        toks = sorted(
            (t for t in self._wake_tokens | WAKE_STRIP_VARIANTS | extra if t),
            key=len, reverse=True,
        )
        if not toks:
            return text
        t = text
        word_toks = [tok for tok in toks if " " not in tok]
        for tok in word_toks:
            t = re.sub(rf"(?:{re.escape(tok)}){{2,}}", tok, t, flags=re.IGNORECASE)
        if not word_toks:
            return t.strip(" .,!?-")
        pattern = r"(?:хей\s+)?\b(?:" + "|".join(re.escape(tok) for tok in word_toks) + r")\b"
        return re.sub(pattern, " ", t, flags=re.IGNORECASE).strip(" .,!?-")

    def _transcript_is_echo(self, norm: str) -> str | None:
        """Which echo guard claims this transcript, if any. "repeat" | "reply" | None.

        Both rules answer the same physical question — is this our own voice
        coming back through the microphone? — so both are bounded by the same
        horizon, and neither is allowed to answer on text alone.

        * **"repeat"** — identical to the previous transcript. Its own comment put
          the speaker's return delay at 15-25 s, but the check carried NO timer,
          so `_last_transcript` lived for the life of the process and the guard
          became «the user already said that». Both firings in the log were real
          commands: «включи свет» in the living room 923 s after the reply and in
          the corridor 543 s after it (measured 14.10.2026). It caught no echo.
        * **"reply"** — `_echo_of_reply`, the containment+Jaccard backstop for the
          waveform guard `_is_echo`. Also had no time input, so a sentence that
          happened to share vocabulary with a reply from any point in the session
          would be dropped. `_is_echo` was fixed to respect `_ECHO_HORIZON_S` on
          07.10.2026; this half of the same question never was.

        The horizon here is deliberately wider than `_is_echo`'s 8 s: that guard
        works on a chunk as it arrives, while this one works on a TRANSCRIPT
        assembled over seconds and arriving after the audio it contains.
        """
        if not norm:
            return None
        # Wake word is never an echo of itself — the user may say «компьютер»
        # repeatedly and each instance must be treated as a new wake attempt,
        # not dropped as «Echo repeat».
        if transcript_has_wake(norm, self._wake_tokens):
            return None
        now = time.time()
        horizon = self._echo_repeat_horizon
        if (
            norm == self._last_transcript
            and _echo_replies_this_soon(
                now, self._last_transcript_at, _REPEAT_DEBOUNCE_S
            )
        ):
            return "repeat"
        if (
            self._last_tts_reply
            and self._wake_detected
            and _echo_replies_this_soon(now, self._last_tts_reply_at, horizon)
            and _echo_of_reply(norm, self._last_tts_reply)
        ):
            return "reply"
        return None

    def _is_wake_word_alone(self, txt: str = "") -> bool:
        """Is this utterance the wake word's OWN audio rather than a command?

        Asked by TIME, not by transcript, because the transcript is not reliable
        here. Measured 06.10.2026 12:39 on the living room: the wake fired at
        12:39:56.340 and the utterance that followed was 1.12 s long and ended
        1.85 s after the wake — Whisper wrote the wake word out as «1000 свят»,
        which contains no «компьютер» for the strip to remove, so it was
        DISPATCHED as a command and the router answered «Включила».

        Both halves are measured, and the margins are on opposite sides:
          * wake word alone : onset 0.73 s after the wake, duration 1.12 s
          * a real command  : «включи кофеварку» 1.68 s, «Выключить свет» 1.84 s

        **The error this can make is safe in the direction it can make it.** If a
        real short command is mistaken for the wake word, the utterance is
        re-opened rather than dispatched — the next pause then commits «компьютер
        <command>» together and the strip removes the wake word, so the command
        still runs, one pause later. The reverse error (dispatching the wake word)
        is what sent garbage to the router today. So these bounds are set to
        catch the wake word, not to be clever about the command.
        """
        if self._last_wake_fired_at <= 0.0 or self._last_utt_end_ts <= 0.0:
            return False
        # A device noun is never a spelling of «компьютер». 12:06 MSK, Whisper
        # dropped the verb from «выключи свет» and left «свет» in a short buffer
        # whose timing matched the wake word exactly — the time-only guard
        # swallowed a real command. 03.12.2026 12:50 MSK, kitchen, the same guard
        # threw away «приварку» (the observed tail of «кофеварку» spoken in the
        # same breath as the wake word). Only observed spellings go here: an
        # unmeasured word would turn this exception into a blanket bypass.
        if txt and re.search(
            r"\b(?:свет|ламп\w*|светильник\w*|кофеварк\w*|приварк\w*"
            r"|пылесос\w*|чайник\w*|телевизор\w*|музык\w*|штор\w*|розетк\w*)\b",
            txt, re.IGNORECASE,
        ):
            return False
        dur = self._last_utt_dur
        if dur <= 0.0:
            return False
        # How long after the wake did this utterance STOP? An utterance that ran
        # for seconds is a command plus whatever followed it.
        since_wake = self._last_utt_end_ts - self._last_wake_fired_at
        onset = since_wake - dur
        return (
            onset <= _WAKE_ALONE_MAX_ONSET_S
            and since_wake <= _WAKE_ALONE_MAX_SINCE_S
            and dur <= _WAKE_ALONE_MAX_DUR_S
        )

    def _wake_tail_only_envelope(self, env: list[float] | None = None) -> bool:
        """True when the only loud audio was at the very start of the buffer.

        The wake word is still in the air when `_fire_wake` clears the buffer,
        so a 7 s cap can close on the word's tail plus six seconds of room floor
        (24.11.2026 07:34: rms 5155 for 0.5 s, then ~700). That is not a command.
        A real one spoken after the word lands later in the buffer.
        """
        env = self._last_utt_env if env is None else (env or [])
        # Only a cap-length buffer proves the point: in a short one the whole
        # command sits in the first frames (11:56 MSK, «Ключи свет.»), so the
        # same envelope shape is a real command, not a wake tail. 25 frames =
        # 4 s at the 160 ms hop.
        if len(env) < 25:
            return False
        thr = self._noise.value * self._noise.mult
        if not any(x >= thr for x in env[:8]):
            return False  # pure silence — not the wake word's tail either
        return not any(x >= thr for x in env[8:])

    def _reopen_utterance(self) -> None:
        """Re-open the utterance after a wake-word-only transcript.

        Restores the state an onset would have created, so the command that
        follows lands in the SAME utterance as the wake word and the next pause
        ends the pair. The pre-roll is restored with it: without it the utterance
        would resume at the moment of the reopen and could still lose the first
        syllable of the command.
        """
        self._vad_has_speech = True
        self._vad_silence_frames = 0
        self._vad_speech_consecutive = 0
        self._vad_speech_buf = bytearray(b"".join(self._preroll))
        if getattr(self, "_endpoint", None) is not None:
            self._endpoint.reset()

    def _end_utterance(self, reason: str) -> None:
        """Close the current utterance and hand its audio to Whisper.

        ONE path for all three terminators — VAD silence, a level-based pause
        and the duration cap. Each used to inline its own copy of this block,
        which is exactly how a third terminator could be added with a subtly
        different reset set and quietly break the wake path.

        The reason is logged with the numbers that produced it, and tallied per
        boot, so "is the endpoint working or is everything still hitting the
        7 s cap?" is one `grep UTTERANCE END` away.
        """
        buf = bytes(self._vad_speech_buf)
        dur = len(buf) / 32.0
        # A compact 160 ms energy envelope: enough to tell the wake word's tail
        # (loud only at the start) from a command spoken a second later, without
        # keeping another copy of the whole audio buffer.
        env: list[float] = []
        for i in range(0, len(buf) - 2560 + 1, 2560):
            frame = np.frombuffer(buf[i:i + 2560], dtype=np.int16).astype(np.float32)
            env.append(float(np.sqrt(np.mean(frame * frame)) / 32768.0))
        self._last_utt_env = env
        self._vad_speech_buf.clear()
        self._vad_has_speech = False
        self._vad_speech_consecutive = 0
        self._vad_silence_frames = 0
        self._vad_window.clear()
        if getattr(self, "_endpoint", None) is not None:
            self._endpoint.reset()
        # Tally and log ONLY for utterances a transcript could actually use.
        # This room's VAD reports speech=True continuously, so a
        # television-only utterance opens every ~7 s and is discarded by
        # _process_utterance for want of a wake window. Counting those made the
        # tally useless — measured 04.10.2026 21:01-21:05: 70 "via cap 7s" in
        # four minutes, not one of them a command — and put one INFO line every
        # 7 s into the log, i.e. ~12000 a day.
        if self._wake_detected:
            key = reason.split(" ", 1)[0].split("(", 1)[0]
            self._end_reason[key] = self._end_reason.get(key, 0) + 1
            logger.info(
                f"[{self.stream_name}] VAD UTTERANCE END dur={dur:.0f}ms "
                f"via {reason} (awake ends: {self._end_reason})"
            )
        else:
            logger.debug(
                f"[{self.stream_name}] ambient utterance ended after "
                f"{dur:.0f}ms via {reason} — no wake window, discarded"
            )
        # Carry THIS utterance's envelope with the buffer. The field below is
        # overwritten by every later (ambient) utterance, including while this
        # one is still in Whisper — the wake-tail guard must judge the buffer
        # that produced the transcript, not whichever end wrote last.
        _utt = asyncio.create_task(self._process_utterance(buf, env=env))
        # Kept so the emergency stop can cancel the turn that is thinking or
        # speaking, not just the one that has not been dispatched yet.
        self._utt_task = _utt
        _utt.add_done_callback(lambda t: self._clear_ref("_utt_task", t))
        # Speaker ID on the FULL utterance buffer (not a single onset chunk),
        # same as the ESP32 path: pack_ogg of the whole phrase, not 160 ms.
        # Works for ambient speech too — identifies who is speaking in the room
        # even without a wake word.
        if len(buf) >= 3200:  # ≥100 ms of audio
            asyncio.create_task(self._log_speaker_id_full_utterance(buf))

    async def _process_utterance(self, buf: bytes,
                                 env: list[float] | None = None):
        if self._processing_utterance:
            return

        # Trim trailing silence: the corridor noise floor keeps VAD "speech"
        # alive, so buffers routinely run to the max-duration cap with ~1s of
        # dead tail — that tail inflates Whisper time and adds nothing.
        s16 = np.frombuffer(buf, dtype=np.int16)
        if s16.size > 3200:
            loud = np.nonzero(np.abs(s16.astype(np.int32)) > 300)[0]
            if loud.size:
                cut = min(s16.size, int(loud[-1]) + 1600)  # keep 100ms tail
                buf = s16[:cut].tobytes()
        self._processing_utterance = True
        try:
            buf_processed, buf_raw, duration_s, stats = self._preprocess_audio(buf)
            if not buf_processed or not buf_raw:
                return

            # Whisper only after a wake or inside an STT-confirm window.
            # Everything else is background noise — do not feed Whisper.
            if not self._wake_detected and time.time() >= self._stt_confirm_until:
                return

            forced = getattr(self, "_stream_forced_text", "") or ""
            self._stream_forced_text = ""
            stop_gen0 = int(getattr(self, "_stop_gen", 0) or 0)
            txt = await self._process_stt(
                buf_processed, buf_raw, duration_s, stats, forced_text=forced
            )
            if not txt:
                return
            if int(getattr(self, "_stop_gen", 0) or 0) != stop_gen0:
                # «заткнись» landed while Whisper was running: this text
                # belongs to the dialogue that was just cancelled.
                logger.info(
                    f"[{self.stream_name}] 🛑 transcript dropped after a stop"
                )
                return

            self._last_utt_rms_raw = float((stats or {}).get("rms_raw", 0.0))
            await self._handle_stt_result(
                txt, self._last_uid or "camera", env=env
            )
            if self._wake_only_pending:
                # Keep the utterance open across the gap between «компьютер» and
                # the command, so the next pause commits them together and the
                # television cannot take the empty slot in between.
                self._wake_only_pending = False
                self._reopen_utterance()
                logger.info(
                    f"[{self.stream_name}] 🔁 utterance kept open after the wake "
                    f"word alone — awaiting the command"
                )
        finally:
            self._processing_utterance = False

    async def _set_timer(self, seconds: int, text: str) -> None:
        """Set a kitchen timer for `seconds` and speak a confirmation.

        Runs in the background so the camera can keep listening. When the timer
        expires, speaks "Таймер истек" back to the room with an attention pip.
        """
        logger.info(f"[{self.stream_name}] ⏱ setting timer for {seconds}s: {text!r}")
        # Speak confirmation immediately so the user knows the timer was set.
        spoken = f"Таймер на {seconds} секунд"
        try:
            pcm = await self._tts_fetch(spoken)
            if pcm:
                await self._speak_pcm(pcm, spoken)
                logger.info(f"[{self.stream_name}] ⏱ timer set: {seconds}s")
            else:
                logger.warning(f"[{self.stream_name}] ⏱ timer TTS failed (confirm): {text!r}")
        except Exception as e:
            logger.error(f"[{self.stream_name}] ⏱ timer confirm TTS failed: {e!r}")
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            logger.info(f"[{self.stream_name}] ⏱ timer cancelled ({seconds}s)")
            return
        # Timer expired — speak "Таймер истек" with an attention pip first.
        # Use the TTS pipeline so it goes through the normal playback path
        # (echo guards, speaker mute, etc.).
        try:
            pcm = await self._tts_fetch("Таймер истек")
            if pcm:
                await self._play_attention("timer", guard_speech=False)
                await self._speak_pcm(pcm, "Таймер истек")
                logger.info(f"[{self.stream_name}] ⏱ timer finished and spoken")
            else:
                logger.warning(f"[{self.stream_name}] ⏱ timer TTS failed: {text!r}")
        except Exception as e:
            logger.error(f"[{self.stream_name}] ⏱ timer speak failed: {e!r}")

    def _signal_wake_only(self) -> None:
        """A bare address (or a repeated one) must not be met with silence.

        Without this the room just waits, the user repeats the word, and the
        second fire can destroy the command being collected. The 0.8 s ack is
        short enough to answer before the user speaks again; `_last_wake_ack_at`
        keeps a second bare address from stacking two phrases.
        """
        self._wake_only_pending = True
        if self._wake_ack_enabled:
            self._arm_wake_ack(delay=0.8)

    async def _handle_wake_or_command(self, txt: str, uid: str = "camera",
                                      env: list[float] | None = None):
        """Handle an utterance that Whisper transcribed AFTER the acoustic
        wake fired. The oww detector is the ONLY wake path now — this method
        never wakes on transcript content, it only extracts and dispatches
        the command that followed a live oww detection."""
        logger.info(
            f"[{self.stream_name}] 🔍 _handle_wake_or_command called: "
            f"wake_detected={self._wake_detected}, "
            f"followup_only={self._followup_only}, "
            f"txt={txt[:60]!r}, "
            f"since_wake={time.time() - self._last_wake_fired_at:.1f}s"
        )
        if not self._wake_detected:
            # No active wake window: nothing to do. (Reached only via stale
            # queued utterances — live utterances are gated earlier.)
            return

        # Emergency stop word — checked FIRST, before the follow-up peak
        # gate and before the wake-tail envelope below. Both would happily
        # swallow a quiet «заткнись» (too quiet to be the user / mistaken
        # for the wake word's own tail) and leave the dialogue running.
        # The strip runs here so the same `cmd` serves the whole handler.
        cmd = self._strip_wake_words(txt)
        if _is_stop_command(cmd):
            _emergency_stop_all(self, "transcript")
            return

        # A follow-up window was opened by our own REPLY, so nobody has said the
        # wake word and this audio has not been identified as the user. In a room
        # with a television that is the whole ball game: measured 05.10.2026
        # 19:24-19:26, the living room dispatched the television to itself SIX
        # times in two minutes — «музыкант» (peak 16074), «Мама, ты что? Да,
        # ха-ха-ха.» (4625), «Это вот сейчас и не родит, не хранит стресс.»
        # (4130), «распаковываешь» (12348), «Добро пожаловать!» (5626),
        # «Другая, пожалуйста...» (10792) — while the user's own two commands both
        # hit the rail at peak 32767. Every one of those cost 4-13 s of L2 and
        # then spoke, which is what "the camera talks nonsense on its own" is.
        #
        # The peak separates the two with room to spare (32767 vs <=16074), so
        # the gate is the USER'S VOICE, not a keyword: saying «а теперь выключи»
        # works because you are close, and the television does not because it is
        # across the room. Below the gate the room does NOT answer — it goes back
        # to waiting for the wake word, which is the only unambiguous signal.
        #
        # EXCEPT after we asked a QUESTION. Then there is nothing to gate: the
        # room asked, so whatever is said next is meant for us, and refusing it
        # leaves the question hanging forever. Measured 05.10.2026 20:29 — the
        # camera asked, the user answered «звисит», and the answer was DISCARDED
        # with `follow-up ignored, peak=3145 < 24000`. And no threshold fixes it:
        # in that same session the television produced peaks of 1694 and 10760,
        # so the user's 3145 sits inside the television's range. A dead dialogue
        # is worse than the occasional answer to the telly, and an answer that
        # does not resolve to anything is refused downstream anyway.
        if self._followup_only:
            self._followup_chain += 1
        if self._followup_only and self._followup_is_question:
            logger.info(
                f"[{self.stream_name}] 💬 follow-up answer accepted after our "
                f"question, peak={int(self._last_utt_peak or 0)} — '{txt[:50]}'"
            )
        elif self._followup_only:
            peak = int(self._last_utt_peak or 0)
            if peak < self._followup_min_peak:
                logger.info(
                    f"[{self.stream_name}] 🔇 follow-up ignored, peak={peak} "
                    f"< {self._followup_min_peak}: not the user (waiting for the "
                    f"wake word) — '{txt[:50]}'"
                )
                self._back_to_wake()
                return
        logger.info(
            f"[{self.stream_name}] 🔍 after followup check: wake_detected={self._wake_detected}, "
            f"followup_only={self._followup_only}, txt={txt[:60]!r}"
        )

        # Never forward an address word itself — only the command after it.
        # Both words (and their observed spellings) are stripped; glued repeats
        # like «компьютеркомпьютер» or «на фаняна фаня» collapse to one first.
        # (`cmd` was computed above, before the follow-up gate.)
        if not cmd or not is_valid_text(cmd):
            logger.info(
                f"[{self.stream_name}] 🎯 Wake-only utterance, awaiting command"
            )
            # The command is still coming, so the utterance must NOT be closed.
            #
            # Measured 06.10.2026 13:25 on the living room: the pause endpoint
            # committed a 2.56 s utterance containing only «компьютер» — the wake
            # word's own frames satisfied `min_speech_frames` (speech=7) and the
            # natural gap after it read as a pause. The command was orphaned into
            # the NEXT utterance, and that one ran to the 7 s cap with television
            # in it: «Числят.», «Часок на один. Это дождь.», «Что ты думаешь, что
            # я не ехать ночью?» — each dispatched as a command and each answered
            # aloud. That is the "strangely reacts to a command" report, and it is
            # caused by closing on the wake word rather than by the wake word.
            self._signal_wake_only()
            return
        if self._is_wake_word_alone(cmd):
            # The transcript carries no «компьютер», so the strip above could not
            # see it — but the AUDIO is the wake word's own. Measured 06.10.2026
            # 12:39: Whisper wrote it as «1000 свят», it was dispatched as a
            # command, and the router answered «Включила» to a wake word.
            logger.info(
                f"[{self.stream_name}] 🎯 that was the wake word itself "
                f"({self._last_utt_dur:.2f}s ending "
                f"{self._last_utt_end_ts - self._last_wake_fired_at:.2f}s after the "
                f"wake) — not a command"
            )
            self._signal_wake_only()
            return
        if self._awaiting_command and self._wake_tail_only_envelope(env):
            # 24.11.2026 07:34: the wake tail alone filled the first 0.5 s of a
            # 7 s buffer; Whisper wrote «чет» and L2 burned 39 s. The user's
            # actual command arrived ~10 s after the wake. Keep listening.
            logger.info(
                f"[{self.stream_name}] 🎯 wake-tail-only buffer — waiting for "
                f"the command (not dispatching {cmd[:30]!r})"
            )
            self._signal_wake_only()
            return
        logger.info(f"[{self.stream_name}] 🗣 Post-wake command: '{cmd[:60]}'")
        # Timer command: «поставь таймер на 5 минут», etc. Handled locally,
        # not sent to Nanobot.
        timer_secs = _parse_timer_seconds(cmd)
        if timer_secs is not None:
            asyncio.create_task(self._set_timer(timer_secs, cmd))
            self._wake_only_pending = False
            self._wake_detected = False
            return
        # Overlapping wake windows: several cameras hear the same answer —
        # only the closest one talks to Nanobot.
        qual = float(len(cmd)) if is_valid_text(cmd) else 0.0
        won, gk, winner = await _arbiter_submit(
            "cmd",
            self.stream_name,
            self._relative_level(self._last_utt_peak or 0),
            0.6,
            quality=qual,
            respect_owner=True,
        )
        if not won:
            logger.info(
                f"[{self.stream_name}] 🤝 post-wake command ceded to '{winner}' — "
                f"will take over if it stays silent"
            )
            asyncio.create_task(self._cmd_fallback(cmd, uid, gk, winner))
            return
        _arbiter_mark_sent(gk, self.stream_name)
        self._awaiting_command = False
        await self._call_nanobot(cmd, uid)

    async def _cmd_fallback(self, cmd: str, uid: str, gk: tuple, winner: str):
        """Take over a lost command arbitration if the winner never dispatches.

        Covers the race where BOTH cameras transcribed the same command but
        only one received a usable Whisper result: this loser waits ~2.2s and
        dispatches only if the winner stayed completely silent (nothing was
        ever sent to Nanobot under its name).
        """
        if gk == ("owned", 0) or winner == "owner":
            # We lost to the OWNERSHIP veto, not to a level contest with a
            # peer claim. Another camera is mid-dialogue and WILL answer;
            # taking the command over here would fire a duplicate reply
            # ~2.2s later. No fallback in this case.
            return
        await asyncio.sleep(2.2)
        if _arbiter_sent_recently(gk, winner):
            # Winner dispatched in time — nothing to rescue.
            return
        logger.warning(
            f"[{self.stream_name}] 🥈 winner '{winner}' silent — taking over command"
        )
        await self._call_nanobot(cmd, uid)

    async def _call_backend(self, txt: str, uid: str = "camera"):
        """Universal path: stream LLM reply from self.backend into the speaker
        queue via the same player task used by the Nanobot path."""
        if not txt:
            return
        self._wake_cmd_sent = True
        _ARB_STATE["cmd_sent"] = time.time()
        base_thresh = self._ww_base_thresh
        if self._ww_thresh > base_thresh:
            self._ww_thresh = base_thresh
        if time.time() < GLOBAL_TTS_UNTIL:
            logger.info(
                f"[{self.stream_name}] Ignoring '{txt[:40]}' — TTS playback active "
                f"(echo guard), {GLOBAL_TTS_UNTIL - time.time():.1f}s left, "
                f"set by {_GLOBAL_TTS_BY}"
            )
            return
        try:
            q: asyncio.Queue = asyncio.Queue()
            player_task = asyncio.create_task(self._nanobot_player_task(q))
            self._player_task = player_task
            player_task.add_done_callback(
                lambda t: self._clear_ref("_player_task", t)
            )
            backend = (
                self.dev_backend
                if self._wake_kind == "dobbi" and self.dev_backend is not None
                else self.backend
            )
            if backend is not self.backend:
                logger.info(
                    f"[{self.stream_name}] dev backend for wake kind="
                    f"{self._wake_kind}: {type(backend).__name__}"
                )
            try:
                # Backstop (13.12.2026 wave 2.2): the backend's own wire
                # timeouts are the primary bound; this wait_for is what
                # guarantees the turn — and _processing_utterance — always
                # unwedges even if a backend hangs past them.
                _budget = (
                    float(getattr(backend, "total_timeout", 300.0))
                    + _BACKEND_CALL_MARGIN_S
                )
                await asyncio.wait_for(
                    backend.generate_response(
                        text=txt,
                        session_id=self.chat_id,
                        stream_name=self.stream_name,
                        response_queue=q,
                        persona=self._wake_kind if self._wake_kind == "dobbi" else "",
                        honorific=self._current_honorific() if self._wake_kind == "dobbi" else "",
                    ),
                    timeout=_budget,
                )
            except (asyncio.TimeoutError, TimeoutError):
                logger.warning(
                    f"[{self.stream_name}] backend call timed out after "
                    f"{_budget:.0f}s — ending the turn"
                )
            finally:
                # A cancelled backend cannot send its None sentinel; put
                # one ourselves so the player drains and exits instead of
                # hanging until its own 120 s cap.
                try:
                    q.put_nowait(None)
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(player_task, timeout=120.0)
                except asyncio.TimeoutError:
                    player_task.cancel()
        except Exception as e:
            logger.warning(f"[{self.stream_name}] Backend error: {e}")

    async def _call_nanobot(self, txt: str, uid: str = "camera"):
        if not txt:
            return
        _stop_gen0 = int(getattr(self, "_stop_gen", 0) or 0)
        # Backend dispatch: Hermes (or any BaseLLMBackend) instead of Nanobot
        if self.backend is not None:
            await self._call_backend(txt, uid)
            return
        self._wake_cmd_sent = True
        _ARB_STATE["cmd_sent"] = time.time()
        base_thresh = self._ww_base_thresh
        if self._ww_thresh > base_thresh:
            logger.info(
                f"[{self.stream_name}] ✅ real command — wake threshold reset to {base_thresh}"
            )
            self._ww_thresh = base_thresh
        if time.time() < GLOBAL_TTS_UNTIL:
            logger.info(
                f"[{self.stream_name}] Ignoring '{txt[:40]}' — TTS playback active "
                f"(echo guard), {GLOBAL_TTS_UNTIL - time.time():.1f}s left, "
                f"set by {_GLOBAL_TTS_BY}"
            )
            return
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    f"{self._nanobot_url}?token={self._device_token}&chat_id={self.chat_id}"
                ) as ws:
                    await ws.send_json(
                        {
                            "type": "message",
                            "chat_id": self.chat_id,
                            "content": txt,
                            "user_id": uid,
                            "user_name": self.stream_name,
                            "voice_reply": True,
                        }
                    )
                    # Stream sentences to the speaker as they arrive instead of
                    # waiting for the full LLM reply — cuts perceived latency
                    # from (full LLM completion + TTS) to (first sentence + TTS).
                    q: asyncio.Queue = asyncio.Queue()
                    player_task = asyncio.create_task(self._nanobot_player_task(q))
                    self._player_task = player_task
                    player_task.add_done_callback(
                        lambda t: self._clear_ref("_player_task", t)
                    )
                    _n_sent = 0
                    try:
                        _n_sent = await self._nanobot_read_loop(ws, q)
                    finally:
                        try:
                            await asyncio.wait_for(player_task, timeout=120.0)
                        except asyncio.TimeoutError:
                            player_task.cancel()

                        if _n_sent == 0 and int(getattr(self, "_stop_gen", 0) or 0) == _stop_gen0:
                            # (generation guard: an emergency stop that landed
                            # mid-turn must not be answered with an apology)
                            # Nanobot hung (idle-timeout) or answered empty —
                            # the camera would go silent forever. Speak the
                            # same fallback the ESP32 watchdog uses.
                            logger.warning(
                                f"[{self.stream_name}] 🕐 nanobot silent — fallback TTS"
                            )
                            fb = "Простите, я задумалась. Повторите пожалуйста."
                            try:
                                pcm_fb = await self._tts_fetch(fb)
                                if pcm_fb:
                                    await self._speak_pcm(pcm_fb, fb)
                            except Exception as e:
                                logger.warning(f"fallback TTS failed: {e}")
        except Exception as e:
            logger.warning(f"[{self.stream_name}] Nanobot error: {e}")

    async def _nanobot_read_loop(
        self, ws: aiohttp.ClientWebSocketResponse, q: asyncio.Queue
    ) -> int:
        _t0 = time.time()
        _t_first = None
        _n_sent = 0
        _seen_ev: set = set()

        def speakable(s: str) -> str:
            s = re.sub(r"\[[a-z]{2,30}\]", "", s)
            return re.sub(r"\s+", " ", s).strip()

        buf = ""
        spoke_any = False

        def flush(final: bool) -> None:
            nonlocal buf, spoke_any, _n_sent
            # Hold back an unterminated [thinking block or any
            # dangling "[tag" so its inner text never leaks to TTS.
            m = re.search(r"\[thinking\]", buf)
            if m and not re.search(r"\[/thinking\]", buf[m.start() :]):
                part, holder = (
                    (buf[: m.start()], buf[m.start() :]) if not final else (buf, "")
                )
            else:
                idx = buf.rfind("[")
                if idx != -1 and not re.search(r"\]", buf[idx:]):
                    part, holder = buf[:idx], buf[idx:]
                else:
                    part, holder = buf, ""
            while True:
                mm = re.search(r"\[thinking\](.*?)\[/thinking\]", part, flags=re.S)
                if not mm:
                    break
                part = part[: mm.start()] + part[mm.end() :]
            mm = re.search(r"^(.*[.!?…])([^.!?…]*)$", part, flags=re.S)
            if mm:
                done = [mm.group(1)] if mm.group(1).strip() else []
                tail = mm.group(2)
            else:
                done, tail = [], part
            if final and tail.strip():
                done.append(tail)
                tail = ""
            for s in done:
                s2 = speakable(s)
                if s2:
                    spoke_any = True
                    _n_sent += 1
                    logger.info(
                        f"[{self.stream_name}] ⏱ nanobot sentence #{_n_sent} "
                        f"@ +{time.time()-_t0:.1f}s: '{s2[:40]}'"
                    )
                    q.put_nowait(s2)
            buf = (tail + " " + holder).strip()

        try:
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=45.0)
                except asyncio.TimeoutError:
                    logger.warning(f"[{self.stream_name}] Nanobot stream idle 45s")
                    break
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.ERROR,
                ):
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                ev = data.get("event")
                evk = str(data.get("type")) + "/" + str(ev)
                if evk not in _seen_ev:
                    _seen_ev.add(evk)
                    logger.info(
                        f"[{self.stream_name}] ⏱ nanobot ev: {evk} "
                        f"+{time.time()-_t0:.1f}s data_keys={list(data.keys())[:6]}"
                    )
                if ev in ("done", "error", "final"):
                    break
                if ev == "stream_end":
                    if data.get("resuming") and not buf and not spoke_any:
                        continue  # end of a PREVIOUS resumed stream
                    break
                delta = None
                if (
                    "text" in data
                    and data.get("type") not in ("stt", "listen")
                    and ev not in ("reasoning_delta", "thinking", "ready")
                ):
                    delta = str(data["text"])
                elif "parts" in data:
                    delta = str(data["parts"])
                if delta is None:
                    continue
                if _t_first is None:
                    _t_first = time.time()
                    logger.info(
                        f"[{self.stream_name}] ⏱ nanobot first token +{_t_first-_t0:.1f}s"
                    )
                buf += delta
                got = buf and (
                    re.search(r"[.!?…](\s|$)", buf) or "\n" in buf or len(buf) > 400
                )
                if got or len(buf) > 900:
                    flush(final=False)
        finally:
            flush(final=True)
            await q.put(None)
            logger.info(
                f"[{self.stream_name}] ⏱ nanobot done: sentences={_n_sent} "
                f"leftover={buf[:80]!r}"
            )
        return _n_sent

    async def _prefetch_next(self, q: asyncio.Queue):
        """Wait for the NEXT sentence and synthesise it, concurrently with the
        playback of the current one.

        Returns (sentence, pcm), or None at the end-of-stream sentinel.

        This exists because playback used to be gated on the NEXT sentence
        arriving. Measured 05.10.2026 with a producer that emits a sentence
        every 1.5 s (an L2 turn does exactly this): the reply played at
        t=0.00, the next sentence at t=1.50 — a 1.50 s hole — and the
        following one at t=1.50 as well. The gap equalled the LLM's think
        time, because `nxt = await q.get()` sat BEFORE `_speak_pcm`.

        Words that do not exist yet cannot be spoken, so part of that gap is
        irreducible — but the CURRENT sentence never has to wait for the next
        one, and the next one's synthesis can overlap this one's playback
        instead of starting after it. That is what this coroutine buys: the
        text is picked up the moment the model emits it and Edge-TTS runs
        while the speaker is still busy.
        """
        while True:
            nxt = await q.get()
            if nxt is None:
                return None
            if not isinstance(nxt, str):
                # Not speech: a SIP call request/action or an image meant for
                # a screen. Handled out of band, never synthesised.
                if SIDE_ITEM_HOOK is not None:
                    await SIDE_ITEM_HOOK(self, nxt)
                else:
                    logger.warning(
                        f"[{self.stream_name}] dropped side item {type(nxt).__name__}"
                    )
                continue
            break
        # A long sentence under streaming is deliberately NOT synthesised
        # here: `_speak_streamed` will pull it from the streaming endpoint
        # when its turn comes. Paying whole-file synthesis (RTF 1.14, no
        # first sound until done) for a sentence that will never use it
        # would be the very latency this path exists to remove.
        if getattr(self, "tts_stream_url", "") and self._sentence_is_long(nxt):
            return nxt, None
        # Speed travels on the sentence itself (TTSentence.speed); plain str
        # queue items (acks, apologies) default to neutral via getattr.
        return nxt, await self._tts_fetch(nxt, getattr(nxt, "speed", 1.0))

    async def _nanobot_player_task(self, q: asyncio.Queue) -> None:
        # Per turn: a window opened by an EARLIER turn must not make this
        # turn's finally block believe it may leave the mic open forever.
        self._followup_open = False
        # Emergency-stop generation at turn start: if «заткнись» landed
        # mid-turn, this player must neither speak the next sentence nor
        # open a follow-up window on its way out.
        _stop_gen0 = int(getattr(self, "_stop_gen", 0) or 0)
        pending: asyncio.Task | None = None  # (sentence, pcm) for the NEXT turn
        # Whether this turn has produced audible output yet. Guards the apology so
        # a three-sentence reply that fails synthesis wholesale speaks once, not
        # three times.
        spoke_anything = False
        # Whole-turn question flag: a reply is a question if ANY of its sentences is.
        turn_is_q = False
        sent: str | None = None
        pcm: bytes | None = None
        # Streaming is a per-session capability: a session without the stream
        # URL behaves exactly as before, sentence by sentence.
        streaming = bool(getattr(self, "tts_stream_url", ""))
        # Whether the CURRENT sentence goes through the streamed path. Reset
        # per iteration after `sent` is known; the pre-loop value only covers
        # the defensive `elif pcm is None` branch.
        stream_this = False
        try:
            while True:
                if int(getattr(self, "_stop_gen", 0) or 0) != _stop_gen0:
                    break
                if sent is None:
                    if pending is None:
                        pending = asyncio.create_task(self._prefetch_next(q))
                    got = await pending
                    pending = None
                    if got is None:
                        # End of stream: the sentinel, consumed where it is seen.
                        #
                        # It used to be read as the "next sentence" by a loop
                        # whose only end-of-stream test sat at the TOP, so the
                        # sentinel went into `nxt`, `sent = nxt` made sent None,
                        # and the next pass blocked on `q.get()` for a write
                        # that would never come. `_call_backend` then sat on
                        # `wait_for(player_task, 120.0)` and, because the
                        # utterance onset requires `not _processing_utterance`,
                        # the room was deaf for 120 s after every reply —
                        # measured 09:54:46 -> 09:56:45, and the reason «Да?»
                        # appears at all.
                        break
                    sent, pcm = got
                elif pcm is None and not stream_this:
                    pcm = await self._tts_fetch(sent, getattr(sent, "speed", 1.0))

                # A long sentence under streaming is NOT a synthesis failure:
                # `_prefetch_next` deliberately returned it with pcm=None for
                # the streamed path. Short sentences keep the whole-file path.
                stream_this = (
                    streaming and pcm is None and self._sentence_is_long(sent)
                )

                # OUTSIDE the branch above, on purpose. This was an `elif` on
                # `if pending is not None`, so it only ran when there was NO
                # prefetch — but the prefetch is the common case and it is what
                # returns `(sentence, None)` when synthesis fails. The check
                # therefore never fired on the path it was written for: measured
                # 10.10.2026 13:29:53, the kitchen queued two sentences, both
                # prefetched, both unplayable, and the room said nothing at all.
                if sent is not None and pcm is None and not stream_this:
                    # A sentence that cannot be synthesised must not become
                    # SILENCE. The backend guarantees `SORRY` when a stream ends
                    # empty, and that guarantee is worthless if the very next stage
                    # drops it on the floor: the user hears a room that woke for the
                    # wake word, took the command, and then said nothing at all.
                    # Measured 10.10.2026 13:29:53 on the kitchen — two sentences
                    # queued, both lost here, zero `tts pcm` lines to show for it.
                    logger.warning(
                        f"[{self.stream_name}] TTS produced no audio for "
                        f"{sent[:60]!r}"
                    )
                    if not spoke_anything:
                        # One per turn: a three-sentence reply whose synthesis all
                        # failed must not become three identical apologies.
                        # TTS being down will usually fail inside too, but the
                        # attempt is one line and free when it succeeds — and the
                        # case it covers is real: a single bad sentence, a rate
                        # limit, a transient 5xx.
                        spoke_anything = await self._speak_apology_once()

                # Ask the queue for the following sentence BEFORE speaking this
                # one, so its synthesis overlaps this one's playback.
                if pending is None:
                    pending = asyncio.create_task(self._prefetch_next(q))

                try:
                    self._wake_expires = time.time() + self._wake_timeout
                    if pcm:
                        is_q = await asyncio.wait_for(
                            self._speak_pcm(pcm, sent), timeout=90.0
                        )
                    elif stream_this:
                        # Long sentence: stream it, first sound ~7.3 s instead
                        # of ~9.8 s (measured 10.11.2026). Nothing reaching the
                        # speaker (stream never started) falls back to the
                        # whole-file path; a mid-stream death does NOT — the
                        # audio already played and a fallback would speak the
                        # reply twice.
                        is_q, streamed_ok = await asyncio.wait_for(
                            self._speak_streamed(sent), timeout=600.0
                        )
                        if not streamed_ok and not spoke_anything:
                            pcm = await self._tts_fetch(
                                sent, getattr(sent, "speed", 1.0)
                            )
                            if pcm:
                                is_q = await self._speak_pcm(pcm, sent)
                            else:
                                await self._speak_apology_once()
                    else:
                        is_q = False
                    # The POST is in the background now, so `_last_play_ok` is
                    # only real once it comes back. Settling here — after this
                    # sentence started and before anything reads the flag — keeps
                    # the overlap AND the apology decision honest. The flag has
                    # been read to suppress a second apology on top of a turn
                    # that already spoke, and getting it wrong in either
                    # direction has already shipped once.
                    await self._settle_play_posts()
                    if self._last_play_ok:
                        # Something really reached the speaker, so a later failed
                        # sentence must not add an apology on top of it.
                        spoke_anything = True
                    # The follow-up window opens when the reply actually
                    # FINISHES sounding, not when it was merely queued — a long
                    # reply played long past the old queue-time expiry.
                    #
                    # BOTH branches open it, and that is the whole point: a
                    # camera that closes the mic the instant it has answered
                    # cannot hear "а теперь выключи", so the user must repeat
                    # the wake word for every follow-up. main.py's
                    # `_finalize_turn_followup()` does exactly this for
                    # satellites (status LISTENING in both branches) and the
                    # windows are its numbers: 30 s after a question, 10 s
                    # after a statement.
                    window = (
                        self._dialogue_question_s
                        if is_q
                        else self._dialogue_statement_s
                    )
                    # A QUESTION window is opened by default; a statement window
                    # is not, and the mode says which.
                    want_window = window > 0 and (
                        self._followup_mode == "all"
                        or (self._followup_mode == "question" and is_q)
                    )
                    if want_window and self._followup_chain >= _FOLLOWUP_CHAIN_MAX:
                        # Circuit breaker. Measured 13.10.2026 16:22-16:26 in
                        # `entrance1`: a turn in one room, then EIGHT consecutive
                        # turns in the other that no one spoke for — «А ну, блядь,
                        # блядь…», «Я долго», «давайте всем» — each answered, each
                        # answer re-opening the window that let the next one in.
                        #
                        # `_is_echo` could not stop it and that is not a tuning
                        # miss: the guard only correlates within `_ECHO_HORIZON_S`
                        # (8 s) of `_tts_play_end`, while the reply sounds for up
                        # to 19 s and the next utterance is captured 20-30 s after
                        # the window opened. The echo is simply outside the
                        # horizon by the time it arrives, so `_is_echo` correctly
                        # answers "that is not us" and the audio is dispatched.
                        #
                        # The breaker is deliberately one-directional: it can only
                        # cost a wake word, never a wrong action. Reset by the wake
                        # word, which is the only unambiguous signal there is.
                        want_window = False
                        logger.info(
                            f"[{self.stream_name}] 🔗 follow-up chain cut at "
                            f"{self._followup_chain} turns without the wake word; "
                            f"the wake word is required again"
                        )
                    if want_window and int(getattr(self, "_stop_gen", 0) or 0) != _stop_gen0:
                        want_window = False
                    # The negative decision is NOT logged here. `is_q` is a property
                    # of THIS sentence (it is what `_speak_pcm` returns for the text it
                    # just spoke), so a reply whose question sits in the third
                    # sentence logged "the wake word is required again" for the first
                    # two and then opened the window anyway — measured 13.10.2026
                    # living room: `no free-form window` at 15:21:29, `Follow-up
                    # open (question)` at 15:21:53, twenty-four seconds of the log
                    # asserting the opposite of what happened. It is now said once,
                    # in the `finally` block, only if the whole turn was not a
                    # question.
                    turn_is_q = turn_is_q or bool(is_q)
                    if want_window:
                        await self._wait_playback_drain()
                        self._wake_detected = True
                        self._wake_expires = time.time() + window
                        self._followup_open = True
                        # Marked as a follow-up: nobody said the wake word, so this
                        # window must not treat the room as the user.
                        self._followup_only = True
                        self._followup_is_question = bool(is_q)
                        logger.info(
                            f"[{self.stream_name}] 💬 Follow-up open "
                            f"({'question' if is_q else 'answer'}) "
                            f"{window:.0f}s until {self._wake_expires:.1f} "
                            f"(no wake word: needs peak>={self._followup_min_peak})"
                        )
                except Exception:
                    # One bad sentence must not truncate the reply: log the
                    # traceback and continue with the next queued sentence
                    # (13.12.2026 wave 2.5; was `break`, dropping sentences
                    # 2..N of a fully generated answer). sent/pcm reset so
                    # the loop top prefetches instead of retrying this one.
                    logger.exception(
                        f"[{self.stream_name}] TTS sentence failed; continuing"
                    )
                    sent, pcm = None, None
                    continue
                # Consumed: the next pass must take its sentence from `pending`.
                sent, pcm = None, None
        finally:
            if pending is not None:
                pending.cancel()
            # Close the window only when we did NOT open one. Deciding from
            # `last_q` alone is what made the camera deaf after every answer: a
            # statement set last_q False and the window was torn down even
            # though the utterance it belonged to had just been dispatched.
            if not self._followup_open:
                if not turn_is_q and self._dialogue_statement_s > 0:
                    logger.info(
                        f"[{self.stream_name}] 💬 no free-form window: the wake "
                        f"word is required again after our reply "
                        f"(CAMERA_FOLLOWUP={self._followup_mode})"
                    )
                self._back_to_wake()

    def _prune_utterance_dump(self, dump_dir: str) -> None:
        """Delete this room's oldest utterance wavs over the retention cap.

        Cap: CAMERA_UTTERANCE_DUMP_MAX_MB (default 512 MB per room, 0 =
        unlimited). Only files named ``<stream_name>_*.wav`` are touched —
        the dump dir is shared across rooms. The manifest.jsonl is left
        alone: it is the labelled corpus, and its lines are small next to
        the audio. Failures are silent by design here (called from the
        dump path): a prune that cannot list the dir must never break STT.
        """
        cap_mb = env_float("CAMERA_UTTERANCE_DUMP_MAX_MB", 512.0)
        if cap_mb <= 0:
            return
        prefix = f"{self.stream_name}_"
        try:
            names = [n for n in os.listdir(dump_dir)
                     if n.startswith(prefix) and n.endswith(".wav")]
            sized = []
            for n in names:
                p = os.path.join(dump_dir, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                sized.append((st.st_mtime, st.st_size, p))
        except OSError:
            return
        sized.sort()
        total = sum(sz for _mt, sz, _p in sized)
        cap = int(cap_mb * 1024 * 1024)
        for _mt, sz, p in sized:
            if total <= cap:
                break
            try:
                os.unlink(p)
                total -= sz
            except OSError:
                pass

    def _encode_wav(self, pcm_16k: bytes) -> bytes:
        """Prepend a 44-byte canonical WAV header to raw s16le 16 kHz mono PCM.

        Hand-rolled (no `wave` module) because this runs in a worker thread
        and the format is fixed — header + payload, nothing else.
        """
        sample_rate = 16000
        bits = 16
        channels = 1
        data_size = len(pcm_16k)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            channels,
            sample_rate,
            sample_rate * channels * bits // 8,
            channels * bits // 8,
            bits,
            b"data",
            data_size,
        )
        return header + pcm_16k

    async def _fetch_transcription_one(
        self,
        wav: bytes,
        temperature: str | None = None,
        rms_raw: float = 0.0,
        url: str | None = None,
    ) -> str:
        for temp in (temperature, "0.0", "0.5"):
            if not temp:
                continue
            form = aiohttp.FormData()
            form.add_field("file", wav, filename="a.wav")
            form.add_field("model", self.whisper_model)
            form.add_field("language", "ru")
            form.add_field("temperature", temp)
            # Domain prompt ONLY for loud captures: it recovers phonemes
            # destroyed by ADC clipping ('включи кофеварку' case), but on
            # quiet ambient noise it actively HALLUCINATES command words
            # straight from the prompt itself ('чайник телевизор' at
            # raw_rms=801 -> pip -> nanobot).
            if rms_raw >= 2000.0:
                form.add_field(
                    "prompt",
                    "Команда умному дому: включи выключи кофеварку стиралку "
                    "свет чайник телевизор музыку пожалуйста",
                )
            try:
                async with self.http_session.post(
                    url or self.whisper_url,
                    data=form,
                    # 30 s for a clip that is at most 7 s long. Nothing here waits
                    # on the audio. This is NOT the /play_audio endpoint, whose
                    # measured latency (3-12x the audio length, sometimes no answer
                    # at all) is a separate problem, handled in _play_audio_http.
                    #
                    # A per-clip budget was once written HERE by mistake: `pcm` is
                    # not in scope in this function — the argument is `wav` — so the
                    # expression raised NameError on EVERY call, the `except
                    # Exception: pass` below swallowed it, and every camera command
                    # returned an empty transcript, which the caller logs as
                    # `Whisper empty`: exactly what a silent room produces. Measured
                    # 07.10.2026, 0 successful transcriptions in either room over
                    # ~2 h, caught only because the room's own levels (rms 2326,
                    # -23 dB) made the silence explanation wrong. See
                    # test_the_whisper_post_carries_no_name_out_of_scope.
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as r:
                    if r.status == 200:
                        data = await r.json()
                        text = (data.get("text") or "").strip()
                        if text:
                            return text
            except Exception as e:
                # Logged, not swallowed. A bare `pass` here makes a PROGRAMMING
                # error indistinguishable from a quiet room — the caller logs the
                # empty return as `Whisper empty`, which is exactly what silence
                # produces. That ambiguity is what hid a NameError in this very
                # function for two hours on 07.10.2026: 0 successful transcriptions
                # in either room, and no line anywhere saying a request had failed.
                logger.warning(
                    f"[{self.stream_name}] whisper call failed: {e!r}"
                )
        return ""

    async def _fetch_transcription(
        self, wav: bytes, temperature: str | None = None, rms_raw: float = 0.0,
    ) -> str:
        """Whisper with an optional fallback endpoint and a visible downgrade.

        No fallback URL => the exact old behaviour, byte for byte. With one, a
        dead or empty primary serves the turn from the backup and the log says
        WHICH endpoint answered — 'Whisper empty' must never again be an
        ambiguity between a quiet room and a broken service.
        """
        url = getattr(self, "whisper_fallback_url", "") or ""
        if not url:
            return await self._fetch_transcription_one(wav, temperature, rms_raw)
        # Persistent per-session chain (13.12.2026 wave 2.3): built once so
        # breaker state survives across turns. getattr-lazy because test
        # sessions are built with __new__ and never see __init__.
        chain = getattr(self, "_whisper_chain", None)
        if chain is None:
            from providers import Provider, ProviderChain

            async def primary(w, t, r):
                return await self._fetch_transcription_one(w, t, r, self.whisper_url)

            async def backup(w, t, r):
                fb = getattr(self, "whisper_fallback_url", "") or ""
                return await self._fetch_transcription_one(w, t, r, fb)

            chain = ProviderChain(
                "whisper",
                [Provider("primary", primary), Provider("fallback", backup)],
                # A silent room is an empty transcript — not a failure.
                # Counting it as one paid for the fallback on every quiet
                # utterance and tripped the breaker on healthy primaries.
                empty_is_failure=False,
            )
            self._whisper_chain = chain

        try:
            res = await chain.call(wav, temperature, rms_raw)
            return res.value
        except Exception as exc:                                   # noqa: BLE001
            logger.warning(f"[{self.stream_name}] whisper chain failed: {exc!r}")
            return ""

    async def _fetch_speaker_id(self, wav: bytes) -> str:
        """Identify the speaker: WAV -> Opus/Ogg -> SpeakerID POST.

        ffmpeg re-encodes to Ogg/Opus in a pipe (the service rejects raw
        WAV), then the multipart POST returns user_id+confidence. Returns
        "unknown" on any failure or when confidence <= 0.1 — speaker ID
        only annotates logs and must never gate or fail the reply.
        """
        uid, conf = "unknown", 0.0
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-c:a",
                "libopus",
                "-f",
                "ogg",
                "pipe:1",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            ogg, _ = await asyncio.wait_for(proc.communicate(wav), timeout=10)
            if not ogg:
                return "unknown"
            ident = identity_client.IDENTITY
            if ident is not None:
                try:
                    person, honorific, conf = await ident.identify(ogg)
                    if person and person != "unknown" and conf <= 0.1:
                        # Same floor the direct SpeakerID path applies below:
                        # a 0.05-confidence name is a guess, not a person, and
                        # must not leave a stale address for the next speaker.
                        logger.info(
                            f"[{self.stream_name}] 👤 [Identity] Rejected low "
                            f"confidence: {person} ({conf:.2f})"
                        )
                        self._last_honorific = ""
                        self._honorific_from_identity = False
                        return "unknown"
                    self._last_honorific = honorific or ""
                    self._honorific_from_identity = True
                    if person and person != "unknown":
                        logger.info(
                            f"[{self.stream_name}] 👤 [Identity] {person} "
                            f"(honorific={honorific or '—'}, conf={conf:.2f})"
                        )
                    return person or "unknown"
                except Exception as e:
                    # Never silence the room because the identity service is
                    # down: log it once and use the direct SpeakerID path. The
                    # previous identity answer must NOT address this new uid.
                    self._last_honorific = ""
                    self._honorific_from_identity = False
                    if getattr(e, "status", None) == 429:
                        # The ENGINE is rate-limiting, so a direct call would
                        # hit the same wall — doubling the load we already have.
                        logger.warning(
                            f"[{self.stream_name}] identity rate-limited (429); "
                            "not retrying SpeakerID directly"
                        )
                        return "unknown"
                    logger.warning(
                        f"[{self.stream_name}] identity lookup failed, using "
                        f"SpeakerID directly: {e!r}"
                    )
            else:
                self._honorific_from_identity = False
            form = aiohttp.FormData()
            form.add_field("file", ogg, filename="audio.ogg", content_type="audio/ogg")
            async with self.http_session.post(
                self._speaker_id_url, data=form, timeout=10
            ) as r:
                if r.status == 200:
                    j = await r.json()
                    uid, conf = j.get("user_id", "unknown"), j.get("confidence", 0.0)
                    if uid != "unknown" and conf > 0.1:
                        return uid
        except Exception as e:
            logger.warning(f"[{self.stream_name}] ⚠️ [SpeakerID] Request failed: {e}")
        logger.info(
            f"[{self.stream_name}] 👤 [SpeakerID] result='{uid}' conf={conf:.2f}"
        )
        return "unknown"

    async def _log_speaker_id_full_utterance(self, buf: bytes) -> None:
        """Run SpeakerID on the full utterance buffer and log «от кого обращение» (who spoke).

        Same as the ESP32 path: pack_ogg of the whole phrase, not 160 ms.
        Called from _end_utterance with the complete buffer so CAMPPlus has
        enough audio to compare against enrolled speakers.
        """
        # Only a real command needs an identity: the reply's honorific. Doing
        # this on every ambient TV utterance called speaker-id ~50x/min across
        # five rooms, past its 10/60s limit (1491 warnings in one hour, 25.11).
        if not (getattr(self, "_wake_detected", False)
                or time.time() < getattr(self, "_wake_expires", 0.0)):
            return
        try:
            wav = await asyncio.to_thread(self._encode_wav, buf)
            uid = await self._fetch_speaker_id(wav)
            self._last_uid = uid
            self._last_uid_ts = time.time()
            if uid and uid != "unknown":
                logger.info(
                    f"[{self.stream_name}] 👤 [SpeakerID] Recognized: {uid}"
                )
            else:
                logger.info(f"[{self.stream_name}] 👤 [SpeakerID] {uid}")
        except Exception as e:
            logger.warning(
                f"[{self.stream_name}] 👤 [SpeakerID] full-utterance failed: {e!r}"
            )

    def _back_to_wake(self):
        self._wake_detected = False
        # A recogniser left holding the previous address word can silently
        # swallow the next one: `hits <= _wake_hits` returns False with no log
        # line at all. The turn is over now, far beyond the same-breath window,
        # so give the next word a clean context.
        matcher = getattr(self, "_vosk_wake", None)
        if matcher is not None:
            try:
                matcher.reset()
                matcher.begin()
            except Exception as e:
                logger.warning(f"[{self.stream_name}] wake decoder re-arm failed: {e!r}")
        # A turn started by «добби» must not lend its dev backend to a later
        # follow-up or fallback turn that had no address word.
        self._wake_kind = "computer"
        self._followup_only = False
        self._followup_is_question = False
        self._stream_cancel()
        self._stream_forced_text = ""
        # Consecutive turns answered WITHOUT the wake word. Circuit breaker
        # for an echo cascade; see _followup_chain_note for the measurement.
        self._followup_chain = 0
        # The wake window is closed: we are no longer awaiting a command.
        self._awaiting_command = False
        _arbiter_clear_owner(self.stream_name)
        # No threshold bump on empty wake windows: the old +0.07 "false-fire
        # penalty" compounded after every missed/empty command (Whisper glitch,
        # user silence) and eventually locked wake detection out entirely.
        # Thresholds now come from measured score distributions and stay put.
        # The stop matcher gets the same fresh segment the wake matcher
        # just got — see `_reset_stop_matcher` for the measured reason.
        self._reset_stop_matcher_soon()

    def _clear_ref(self, attr: str, task) -> None:
        """Done-callback filler: drop a finished task reference, but only the
        one it belongs to — a newer turn may already have replaced it."""
        if getattr(self, attr, None) is task:
            setattr(self, attr, None)

    def _emergency_stop(self, reason: str) -> bool:
        """Cancel this room's current dialogue. Returns True when there was
        one to cancel (drives who speaks the confirmation).

        Synchronous by design: the matcher trigger reaches here from the
        VAD consumer holding `_vad_lock`, and the transcript trigger from an
        in-flight utterance — neither may await. `cancel()` only: the
        targets unwind at their next await, and every place a cancelled
        turn could still make noise afterwards is fenced by `_stop_gen`
        (follow-up window in the player, apology, legacy fallback).
        """
        now = time.time()
        try:
            cur = asyncio.current_task()
        except RuntimeError:
            cur = None
        tasks = []
        for attr in ("_player_task", "_utt_task"):
            t = getattr(self, attr, None)
            if t is not None and t is not cur and not t.done():
                tasks.append(t)
        for t in list(getattr(self, "_play_tasks", ()) or ()):
            if t is not cur and not t.done():
                tasks.append(t)
        had = bool(
            tasks
            or getattr(self, "_wake_detected", False)
            or getattr(self, "_awaiting_command", False)
            or getattr(self, "_followup_open", False)
        )
        # Cooldown LAST, and only when there is nothing to cancel. The
        # first version returned before `had` was computed, so a dialogue
        # started INSIDE the 3 s window after a global stop could not be
        # stopped again (review finding, 13.12.2026). A duplicate fire on
        # the same shout still no-ops: by then the first stop has taken
        # `had` away, which is exactly the case the cooldown exists for.
        if not had and now < float(getattr(self, "_stop_cooldown_until", 0.0) or 0.0):
            logger.debug(
                f"[{self.stream_name}] 🛑 emergency stop suppressed "
                f"(cooldown, nothing to cancel, via {reason})"
            )
            return False
        self._stop_cooldown_until = now + _STOP_COOLDOWN_S
        # Captured BEFORE `_back_to_wake()` resets the kind to "computer":
        # a stopped «добби» turn still gets the masculine confirmation.
        self._stop_kind = getattr(self, "_wake_kind", "") or "computer"
        self._stop_gen = int(getattr(self, "_stop_gen", 0) or 0) + 1
        # Same generation trick as the wake ack: a pending spoken ack wakes
        # up, sees a stale generation and stays silent. NOT a task cancel —
        # `_arm_wake_ack` documents why cancelling that one cuts audio.
        self._wake_ack_gen = int(getattr(self, "_wake_ack_gen", 0) or 0) + 1
        for t in tasks:
            t.cancel()
        # Whatever speech was being collected dies with the dialogue: the
        # tail of «заткнись» must not become the next command.
        buf = getattr(self, "_vad_speech_buf", None)
        if buf is not None:
            buf.clear()
        self._vad_has_speech = False
        self._vad_speech_consecutive = 0
        self._vad_silence_frames = 0
        ep = getattr(self, "_endpoint", None)
        if ep is not None:
            ep.reset()
        self._wake_only_pending = False
        self._speaking = False
        for attr in ("_speaking_until", "_tts_playing_until"):
            if float(getattr(self, attr, 0.0) or 0.0) > now:
                setattr(self, attr, now)
        global GLOBAL_TTS_UNTIL
        if (
            _GLOBAL_TTS_BY.startswith(getattr(self, "stream_name", ""))
            and GLOBAL_TTS_UNTIL > now
        ):
            GLOBAL_TTS_UNTIL = now
        logger.info(
            f"[{self.stream_name}] 🛑 EMERGENCY STOP via {reason}: "
            f"dialogue={'active' if had else 'none'} "
            f"tasks_cancelled={len(tasks)}"
        )
        # Last, and deliberately: `_back_to_wake` re-arms the wake decoder
        # and clears arbiter ownership. The player task cancelled above
        # lands in its own finally, which calls it again — idempotent.
        self._back_to_wake()
        return had

    def _schedule_stop_confirmation(self) -> None:
        """Speak «Поняла. Умолкаю.» as its own task — never inline: this is
        reached from the VAD consumer, and a TTS fetch there would stall
        every chunk behind the VAD lock."""
        if not getattr(self, "_stop_confirm", True):
            return
        prev = getattr(self, "_confirm_task", None)
        if prev is not None and not prev.done():
            prev.cancel()
        try:
            task = asyncio.create_task(
                self._speak_stop_confirmation(
                    int(getattr(self, "_stop_gen", 0) or 0),
                    getattr(self, "_stop_kind", "computer") or "computer",
                )
            )
        except RuntimeError:
            return
        self._confirm_task = task
        task.add_done_callback(lambda t: self._clear_ref("_confirm_task", t))

    async def _speak_stop_confirmation(self, gen: int, kind: str) -> None:
        """The offended line, after the stop. Generation-checked before the
        fetch and again before speaking (the wake-ack pattern): if a new
        wake opened a dialogue in between, the room stays silent instead of
        talking over the user's next command. `_speak_pcm(wait=True)` waits
        for the previous clip's end (`prev_end`) internally, so the line
        lands right after the interrupted sentence, never on top of it."""
        gen = int(gen)
        # While the confirmation is being fetched/spoken the stop matcher
        # must not re-fire on its echo. The phrase carries no trigger word,
        # but the detector stays suppressed regardless — belt and braces,
        # and the window is cleared in the finally when nothing superseded.
        self._stop_suppress_until = max(
            float(getattr(self, "_stop_suppress_until", 0.0) or 0.0),
            time.time() + 20.0,
        )
        acted = False
        try:
            if gen != int(getattr(self, "_stop_gen", 0) or 0):
                return
            if getattr(self, "_wake_detected", False):
                return
            phrase = (
                _STOP_CONFIRM_PHRASE_DOBBI if kind == "dobbi" else _STOP_CONFIRM_PHRASE
            )
            pcm = await self._tts_fetch(phrase)
            if not pcm:
                logger.warning(
                    f"[{self.stream_name}] stop confirmation TTS produced "
                    f"no audio: {phrase!r}"
                )
                return
            if gen != int(getattr(self, "_stop_gen", 0) or 0):
                return
            if getattr(self, "_wake_detected", False):
                return
            acted = True
            await self._speak_pcm(pcm, phrase, wait=True)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception(f"[{self.stream_name}] stop confirmation failed")
        finally:
            if gen == int(getattr(self, "_stop_gen", 0) or 0):
                self._stop_suppress_until = 0.0
                if acted:
                    # `_speak_pcm` re-armed the playback guards; end in the
                    # same clean standby the stop itself established.
                    self._back_to_wake()

    def _stop_energy_ok(self, matcher) -> bool:
        """The wake energy gate, judged on the STOP matcher's own peaks: a
        decoder on near-silence returns its most likely phrase, and a click
        is one loud chunk however the word is spelled. A FINAL is judged on
        its whole segment (the short-address lesson), a partial on the
        trailing window — the same split as `_wake_energy_gate`."""
        bar_peak = int(getattr(self, "_wake_min_peak", 0) or 3000)
        peak = 0
        loud = 0
        if getattr(matcher, "last_from_final", False):
            try:
                peak = max(peak, int(matcher.wake_evidence_peak()))
            except Exception:
                pass
            try:
                loud = max(loud, int(matcher.wake_evidence_loud(bar_peak)))
            except Exception:
                pass
        win = getattr(matcher, "_peak_win", ()) or ()
        try:
            if win:
                peak = max(peak, int(max(win)))
                loud = max(loud, sum(1 for p in win if int(p) >= bar_peak))
        except Exception:
            pass
        bar = int(getattr(self, "_wake_loud_bar_override", 0) or 0) or _WAKE_MIN_LOUD_CHUNKS
        return peak >= bar_peak and loud >= bar

    async def _feed_stop_matcher(self, pcm16: bytes, reason: str = "matcher") -> bool:
        """Feed one 16 kHz chunk to the stop matcher. True when «заткнись»
        fired with real energy — the caller then treats the chunk as
        consumed (no wake fire, no VAD collection gets to keep it).

        The matcher fires on the token ANYWHERE in its hypothesis, unlike
        the transcript path's exact-command match. Deliberate asymmetry
        (review, 13.12.2026): a partial hypothesis mid-word has no command
        shape to match exactly, and the only error this direction can make
        is cancelling a dialogue — the safe side for an emergency word.

        Serialised by a lock of its own: the VAD consumer feeds it from
        `_vosk_wake_step`, the barge path from `_feed_audio`, and a
        KaldiRecognizer is not thread-safe."""
        matcher = getattr(self, "_stop_wake", None)
        if matcher is None or not pcm16:
            return False
        # Idle skip (14.12.2026 CPU): measured component costs per 80 ms
        # chunk across six rooms put EACH Vosk feed at ~39% of a core —
        # the stop recogniser is half the decoder bill. With no dialogue
        # in any room (checked per chunk, registry-wide) a stop cancels
        # nothing, so do not feed it; the first wake anywhere resumes
        # feeding house-wide on the next chunk. The wake feed above this
        # call site is never skipped.
        if not _any_dialogue_active(self):
            self._stop_skipped_idle = int(getattr(self, "_stop_skipped_idle", 0) or 0) + 1
            return False
        _q = getattr(self, "_vad_queue", None)
        if _q is not None and _q.qsize() > _STOP_FEED_MAX_QSIZE:
            self._stop_skipped = int(getattr(self, "_stop_skipped", 0) or 0) + 1
            if self._stop_skipped % 200 == 1:
                logger.warning(
                    f"[{self.stream_name}] stop matcher feed skipped "
                    f"x{self._stop_skipped} (vad backlog {_q.qsize()}) — "
                    f"wake feed has priority"
                )
            return False
        lock = getattr(self, "_stop_feed_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._stop_feed_lock = lock
        try:
            async with lock:
                # Inside the lock: the VAD consumer and the barge path feed
                # from different tasks, and two concurrent begin() calls
                # would leak one recogniser (review finding, 13.12.2026).
                if not getattr(matcher, "active", False):
                    matcher.begin()
                fired = await asyncio.to_thread(matcher.feed, pcm16)
        except Exception:
            logger.warning(
                f"[{self.stream_name}] stop matcher feed failed", exc_info=True
            )
            return False
        if not fired:
            return False
        # What the matcher heard, on every fire — the stop matcher's
        # hypothesis was invisible in prod logs, which is what made the
        # 14.12.2026 barge miss (matcher lost to the transcript path)
        # undiagnosable without an offline dump replay.
        logger.info(
            f"[{self.stream_name}] 🛑 stop matcher heard ({reason}): "
            f"hyp={getattr(matcher, 'last_partial', '')!r}"
        )
        if time.time() < float(getattr(self, "_stop_suppress_until", 0.0) or 0.0):
            logger.debug(
                f"[{self.stream_name}] 🛑 stop word suppressed "
                f"(confirmation playing)"
            )
            return False
        if not self._stop_energy_ok(matcher):
            self._vosk_suppressed = int(getattr(self, "_vosk_suppressed", 0) or 0) + 1
            logger.info(
                f"[{self.stream_name}] 🛑 stop word heard but not fired: "
                f"energy gate (silence/click, suppressed={self._vosk_suppressed})"
            )
            return False
        _emergency_stop_all(self, reason)
        return True

    async def _feed_stop_barge(self, pcm16: bytes) -> bool:
        """Barge-in feed, used only from the muted branch of `_feed_audio`
        and only when the room opted in (`CAMERA_STOP_BARGE`). The distinct
        reason in the log is what proves a live word was caught over our
        own playback rather than in a gap between sentences."""
        if not getattr(self, "_stop_barge", False):
            return False
        return await self._feed_stop_matcher(pcm16, reason="barge")

    async def _reset_stop_matcher(self) -> None:
        """Start the stop matcher on a clean segment, under its feed lock.

        Why resets exist at all (measured 14.12.2026 01:07 MSK): fed
        continuously — room audio in the VAD path, loud TTS in the barge
        path — the recogniser's segment fills with the reply's words, and a
        shouted «заткнись» appended to that segment decoded late or not at
        all, while the same shout replayed offline through a clean matcher
        fired («да заткнись»). The wake matcher never had this problem
        because `_back_to_wake` resets it at every turn end; the stop
        matcher now resets at the same boundaries: turn end
        (`_back_to_wake`), clip start (`_arm_tts_inflight`) and clip end
        (`_close_tts_inflight`), so a segment holds at most one clip.
        """
        matcher = getattr(self, "_stop_wake", None)
        if matcher is None:
            return
        lock = getattr(self, "_stop_feed_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._stop_feed_lock = lock
        async with lock:
            try:
                matcher.reset()
                matcher.begin()
            except Exception:
                logger.warning(
                    f"[{self.stream_name}] stop matcher reset failed",
                    exc_info=True,
                )

    def _reset_stop_matcher_soon(self) -> None:
        """Schedule `_reset_stop_matcher`: callers are synchronous
        (`_back_to_wake`, `_arm_tts_inflight`, `_close_tts_inflight`) and
        feed threads must not race the reset."""
        if getattr(self, "_stop_wake", None) is None:
            return
        try:
            asyncio.create_task(self._reset_stop_matcher())
        except RuntimeError:
            pass

    async def _delayed_attention(self):
        try:
            await asyncio.sleep(5)
            if self._attention_played:
                return
            self._attention_played = True
            await self._play_attention("connect")
        except Exception:
            pass

    def _arm_tts_inflight(self, sent_at: float, duration: float) -> None:
        """Record that the camera may be making noise, from BEFORE the POST.

        One function for all three playback paths, because two of them had this
        inline and DRIFTED: on 07.10.2026 the three mic-mute timestamps were found
        computing from `time.time()` *after* the response returned, and the fix was
        applied to the reply path alone. The two cue paths kept it.

        Measured 14.10.2026 17:39, on the attention pip: a POST that took 2.18 s for
        0.4 s of audio (x5.5) left the microphone fully live for the whole of it.
        The camera played a loud two-tone beep, the pause endpoint read the beep's
        own decay as the end of the sentence and closed a 1.44 s utterance, and
        Whisper was handed the beep — `raw_rms=12533, peak=32767`, then
        `Whisper empty`. The user's command was never in the buffer at all.

        **This window is deliberately wider than `_speaking_until` and is used for a
        different purpose, because the two have opposite costs:**
          * `_speaking_until` is a hard `return` in `_feed_audio`. Over-extending it
            throws the user's speech away — measured 13.10.2026, where a 0.4 s pip
            whose POST took 6 s muted the room for 6 s.
          * Here, the only consumer is the pause endpoint, and a frame it never sees
            CANNOT create a false end; it can only delay a real one by a few frames.
            So the window is opened at `sent_at` (audio cannot start before the body
            starts arriving) and widened to cover the entire response, which is
            where the unknown lives.
        """
        self._tts_playing_until = max(
            getattr(self, "_tts_playing_until", 0.0), sent_at + _TTS_START_GUARD_S
        )
        # The window above stops the endpoint from DECIDING on our own audio, but
        # it does not stop its EVIDENCE from being stale: the detector is not fed
        # while the window is open, so a dip run counted before the playback
        # started simply waits and completes on the first quiet frame afterwards.
        # Measured 16.10.2026 08:22, the kitchen attention pip — the utterance
        # ended 22 ms after the window expired, i.e. on zero new frames, and the
        # buffer was two-thirds our own pip at the rail. See `_PauseEndpoint.
        # forget_dip` for the full trace.
        #
        # `getattr` because every test helper that builds a session by hand must
        # not need updating for a new method, and a missing one must not take the
        # live audio path down.
        forget = getattr(self._endpoint, "forget_dip", None) if getattr(self, "_endpoint", None) else None
        if callable(forget):
            forget()
        # Clip start is a segment boundary for the stop matcher: the shout
        # that interrupts THIS clip must not compete with the previous
        # clip's words still sitting in its hypothesis.
        self._reset_stop_matcher_soon()

    def _close_tts_inflight(self, duration: float) -> None:
        """Called once the response is in: the camera may still be finishing."""
        self._tts_playing_until = max(
            getattr(self, "_tts_playing_until", 0.0),
            time.time() + duration + _SPEAKER_SETTLE_S,
        )
        # Clip end is the other segment boundary: whatever the recogniser
        # accumulated from this clip must not carry into the follow-up
        # window, where the next thing heard should start clean.
        self._reset_stop_matcher_soon()

    def _arm_playback_timing(
        self, sent_at: float, duration: float, *, audible: bool = True,
        played_until: float = 0.0,
    ) -> None:
        """Describe WHEN OUR OWN AUDIO SOUNDS, from when it was SENT.

        One definition for all three playback paths, for the reason
        `_arm_tts_inflight` is one: the 07.10.2026 timing fix reached
        `_speaking_until`, `GLOBAL_TTS_UNTIL` and `_wake_suppress_until` and
        MISSED `_tts_play_end` and both cue paths, because there were four more
        inline copies computing the same thing from a different clock.

        What this fixes, measured 19.10.2026 on the entrance hall from
        `utterance_samples/manifest.jsonl` and the log together:

            08:09:41  VOSK WAKE trig='компьютер'
            08:09:44  play_audio 0.40s audio in 2.47s (x6.2)     <- the pip
            08:09:48  VAD UTTERANCE END dur=7040ms via cap 7s
            08:09:49  Whisper OK: 'компьютер компьютер'

        The pip is 0.4 s of audio. The response took 2.47 s. The cue computed
        `_speaking_until` from `time.time()` AFTER the POST, so the microphone —
        a hard `return` in `_feed_audio`, checked BEFORE `_is_echo` — was closed
        for 3.7 s from the wake. The utterance opened at 08:09:48, one frame
        after the mute expired, and its first second was the room floor
        (rms 1036) before the user's speech arrived; Whisper had two copies of
        the wake word and no command. `drop[muted=73]` on the room that hour.

        **A cue whose upload takes 3 s of the room's hearing is not a cue, and
        the cost is asymmetric.** Over-muting discards the user; under-muting
        leaks a beep into the buffer. Both are real, so the error is not hidden
        by making the window longer.

        `audible=False` means nothing was played at all — the POST failed and
        there is no backchannel. That case is not rare and it was the worse one:
        `play_audio failed: TimeoutError()` on the same room at 08:10:13 meant
        the cue still computed `time.time() + 0.7` from twenty seconds later, so
        a reply that was never spoken muted the room for twenty seconds.

        A late return is no longer this function's problem, and that is not a
        guess. `_is_echo` runs on the mic feed and drops our own audio by
        cross-correlation; the horizon it checks is `_ECHO_HORIZON_S` = 8 s past
        `_tts_play_end`, which is more than any POST latency measured here
        (2.47 s the slow end). Shrinking the blind window therefore hands the
        late return to the layer that can identify it, instead of paying for it
        with the user's speech.
        """
        end = sent_at + duration
        if played_until > end:
            # The camera plays the body AS IT ARRIVES, so the sound can outlast
            # the clip's own duration: measured 20.10.2026 17:03, a 0.40 s pip
            # took 0.88 s to upload and was STILL PLAYING at 1.2 s after the
            # send (the endpoint stretches it). The mute was sized by the clip
            # (0.40 s) and the last 0.45 s of the beep reached the microphone
            # at the rail, straight into the STT buffer.
            #
            # `played_until` is the POST's return: the camera cannot have
            # finished playing before it has received everything, so that is a
            # sound lower bound on the end of the sound. Only the pip passes it,
            # because the pip is the one that plays over the user's speech — and
            # it only plays into a quiet room now (see `_play_attention`), so a
            # long mute costs nothing.
            end = played_until
        # Always recorded, even when silent: `_is_echo` decides whether it may
        # believe a correlation by how long ago playback ENDED, and a room that
        # played nothing still needs that clock to say so.
        self._tts_play_end = max(getattr(self, "_tts_play_end", 0.0), end)
        if not audible:
            return
        stop = end + _SPEAKER_SETTLE_S
        if stop > self._speaking_until:
            self._speaking_until = stop

    async def _play_attention(self, reason: str = "", *, guard_speech: bool = False):
        """The acknowledgement pip.

        `guard_speech` is set ONLY where the pip acknowledges a WAKE WORD, i.e.
        where the user is about to say the command. The other cues answer a
        finished utterance («готов» -> the room acknowledges) or a session
        event, and they must sound.
        """
        now = time.time()
        # THE PIP MUST NOT LAND ON THE COMMAND.
        #
        # The pip is an acknowledgement of the WAKE WORD, and the user says the
        # command right after the wake word — so the pip is scheduled exactly
        # when the command is being spoken. Measured 20.10.2026 17:03 on
        # `camera-corridor1`: the pip was requested at 17:03:39.074 and the
        # user's command started 8 ms later; the pip's own sound (988 Hz then
        # 1319 Hz, at the rail) filled the 2.48 s buffer, the user's speech was
        # not in it AT ALL, and Whisper returned «выключи» — a hallucination
        # from a two-tone beep. The bare verb then borrowed the previous turn's
        # device and the room answered about the coffee maker.
        #
        # Two rules, and the second one only works because of the first:
        #   * the pip waits `_ATTENTION_SPEECH_GUARD_S` before deciding, so a
        #     command that starts right after the wake is VISIBLE;
        #   * if the user started speaking in the meantime, the pip is DROPPED.
        #     The room stays silent until the answer, and the answer is the only
        #     thing the user needed anyway.
        if guard_speech:
            await asyncio.sleep(_ATTENTION_SPEECH_GUARD_S)
            # F1: measure the level against the room's own floor instead of
            # counting utterance opens — the wake itself opens an utterance on
            # room noise ~0.7 s after it fires, so the old counter always
            # tripped and the pip never sounded.
            thr = self._noise.value * self._noise.mult
            if self._speech_run > 0:
                logger.info(
                    f"[{self.stream_name}] 🔇 attention pip skipped ({reason}): "
                    f"user is speaking — rms={self._speech_rms:.4f} vs "
                    f"floor={self._noise.value:.4f} x{self._noise.mult:.1f}="
                    f"{thr:.4f} (run={self._speech_run}). Пип лёг бы на команду "
                    "(20.10.2026 17:03)."
                )
                return
        now = time.time()
        if now - self._last_attention < _ATTENTION_MIN_GAP_S:
            # Was silent, and that is user-visible: the wake fires, the camera
            # answers nothing, and there is no line anywhere explaining it.
            # Measured 06.10.2026 14:36: a wake at 14:36:48.964 produced NO pip
            # because the previous one was at 14:36:37.847, 11.1 s earlier.
            logger.info(
                f"[{self.stream_name}] 🔇 attention pip skipped: "
                f"{_ATTENTION_MIN_GAP_S - (now - self._last_attention):.1f}s left "
                f"of the {_ATTENTION_MIN_GAP_S:g}s limit (a wake fired anyway — "
                f"the user gets silence, and silence makes them repeat)"
            )
            return
        self._last_attention = now
        logger.info(f"[{self.stream_name}] 🔔 attention pip ({reason})")
        try:
            sr = TTS_PLAY_RATE
            pcm = attention_pcm(sr)
            # Keep the confirmation pip short: the full 1.8 s melody would mute
            # the room for ~2 s (_speaking_until -> _feed_audio drops every mic
            # chunk) and its echo reference could suppress the next «компьютер».
            max_samples = int(sr * _ATTENTION_PIP_MAX_S)
            if len(pcm) > max_samples:
                pcm = pcm[:max_samples]
            duration = len(pcm) / (sr * 2)
            # The pip's own echo returns through the speaker seconds later;
            # register it in the reference ring so _is_echo recognizes (and
            # suppresses wake on) the distorted return signal.
            self._store_tts_echo(pcm)
            # BEFORE the POST: the camera can start sounding as soon as the body
            # starts arriving, which on a slow endpoint is seconds before the
            # response — measured 14.10.2026, 2.18 s for 0.4 s of audio.
            #
            # `sent_at`, kept, because everything below describes the AUDIO from
            # the moment it left. It used to be read again as `time.time()` after
            # the response, and that one re-read cost the room 2.47 s of hearing
            # on 19.10.2026 — see `_arm_playback_timing`.
            sent_at = time.time()
            self._arm_tts_inflight(sent_at, duration)
            if self._out_track:
                self._out_track._last_play_duration = duration
            played = await self._play_audio_http(pcm)
            if not played and self._out_track:
                await self._out_track.queue_frame(pcm, sr)
            # The pip's own acoustic echo returns via the mic seconds later and
            # can re-trigger the decoder — but `_is_echo` already drops it by
            # CROSS-CORRELATION in `_feed_audio`, before the chunk ever reaches
            # vosk, and it is the pip's own pcm that was registered as the
            # reference. A flat 16 s wall-clock ban on top of that only
            # swallowed the user: measured 04.10.2026, «компьютер» spoken 8 s
            # and 11 s after the reply was HEARD and dropped twice
            # (`suppressed=1,2`), and only the third attempt 28 s later
            # answered. Keep a short tail for the direct return, and let the
            # correlation own the delayed one.
            self._wake_suppress_until = max(
                self._wake_suppress_until, time.time() + _ECHO_TAIL_S
            )
            # Mute the mic for the WHOLE pip, measured from when it was SENT.
            #
            # It used to add a 3 s echo tail on top of the clip, and that is what
            # swallowed the start of a natural follow-up. Measured 05.10.2026
            # 21:06: the last frames of our own pip leaked into the mic at the rail
            # (32767), the VAD read that as speech and opened an utterance, and the
            # buffer it built was [silence, PIP, silence] — Whisper transcribed the
            # beep as «пап», the router escalated a 1-word turn to L2 and spent 8 s
            # on it, and the user's actual command was not in the buffer at all.
            # So the room did not "fail to try": it was handed a beep.
            #
            # And it used to be measured from the RESPONSE, not from the send.
            # `now + 0.35` captured at function entry was the first version of
            # that mistake; `played_at = time.time()` after the POST was the
            # correction, and on a camera that answers in 0.08 s the two are the
            # same line. They stopped being the same line on 19.10.2026, when the
            # entrance hall answered a 0.4 s pip in 2.47 s and the difference
            # between "sized to the beep" and "sized to the HTTP" became 3.7 s of
            # a deaf room. `_arm_playback_timing` carries the measurement.
            #
            # `audible` is False when the POST failed with no backchannel to fall
            # back on: nothing sounded, so the microphone must stay open. It used
            # to be muted anyway, from twenty seconds after a timed-out POST.
            played_until = time.time()
            self._arm_playback_timing(
                sent_at, duration, audible=played or bool(self._out_track),
                played_until=played_until,
            )
            # The pip is an acknowledgement, not speech: the room is muted only
            # for the settle tail after the sound really ends (the camera plays
            # the body as it arrives, so the sound can outlast the clip — see
            # `_arm_playback_timing`). _is_echo owns the pip's own echo
            # afterward (cross-correlation on the pip's registered pcm). Only
            # when something actually sounded.
            if played or bool(self._out_track):
                self._speaking_until = max(sent_at + duration, played_until) + _SPEAKER_SETTLE_S
            self._close_tts_inflight(duration)
        except Exception as exc:
            logger.warning(f"[{self.stream_name}] attention error: {exc}")

    async def _play_activation_sound(self):
        """Queue the short "I'm listening" cue on the camera speaker.

        The wav is normalised to 48 kHz mono s16le (the track's contract,
        TTS_PLAY_RATE) and its duration is registered so the echo guard stays
        closed for exactly as long as the cue sounds.

        It registered the duration on the track but NEVER opened the mic guard —
        so this cue had exactly the failure the pip had, and worse: it played with
        no mute at all while the room was listening for a command.
        """
        try:
            seg = AudioSegment.from_file(self._activation_wav_path)
            seg = seg.set_frame_rate(TTS_PLAY_RATE).set_channels(1).set_sample_width(2)
            pcm = seg.raw_data
            duration = len(pcm) / (2 * TTS_PLAY_RATE)
            if self._out_track:
                self._out_track._last_play_duration = duration
            # One clock for this function, taken before the POST and used for
            # everything below. It was read twice — once here for the inflight
            # guard and once again after the response for the mute — so the two
            # halves of ONE cue disagreed by however long the camera took to
            # answer. Same defect as the pip, and fixed by the same helper.
            sent_at = time.time()
            self._arm_tts_inflight(sent_at, duration)
            played = await self._play_audio_http(pcm)
            if not played and self._out_track:
                await self._out_track.queue_frame(pcm, TTS_PLAY_RATE)
            self._arm_playback_timing(
                sent_at, duration, audible=played or bool(self._out_track)
            )
            self._close_tts_inflight(duration)
        except Exception as exc:
            # Was `except Exception: pass`, which made this path untestable and
            # hid a real failure: a missing cue file left the mic open with no
            # trace at all. A cue that cannot play must be visible, not silent.
            logger.warning(
                f"[{self.stream_name}] activation cue failed: {exc or type(exc).__name__}"
            )

    async def _wait_playback_drain(self) -> None:
        """Block until the reply has actually STOPPED sounding.

        Used before opening the dialogue follow-up window: the window must start
        when the answer ends, not when it was queued.

        This used to return immediately whenever there was no WebRTC output
        track — and there almost never is one, because the session mostly fails
        to get an answer from go2rtc, so `_out_track` stayed None. The window
        therefore opened while the camera was still playing: measured 05.10.2026,
        `Follow-up open` landed 0.07 s after the TTS fetch while `_speaking_until`
        ran 4.3 s further, so for those 4.3 s the window was "open" and the mic
        was hard-muted — anything the user said was discarded. That is the room
        being deaf straight after it answers, and it is why the 10 s statement
        window felt like it never arrived.

        Without a track the playback end is known exactly: `_tts_play_end` is
        written from the clip's own length after the POST returns — which is when
        the camera starts playing — so it is the moment the sound stops. It is
        only honoured when it is still in the future, so a stale value from the
        previous turn cannot park the player for the length of a whole reply.

        `_speaking_until` is deliberately NOT used as the bound: it adds the
        echo tail on top of the audio, and the window should open when the answer
        is over, not 3 s into the quiet that follows it.
        """
        ot = self._out_track
        if not ot:
            now = time.time()
            end = getattr(self, "_tts_play_end", 0.0)
            if end <= now:
                return
            while not self._stopped.is_set() and time.time() < end:
                await asyncio.sleep(0.1)
            return
        while not self._stopped.is_set():
            if ot.queue_seconds() < 0.1 and time.time() >= self._speaking_until - 1.6:
                return
            await asyncio.sleep(0.2)

    def _tts_voice_for_turn(self) -> str:
        """The address word may carry its own speaker, but only on Silero.

        «Добби» speaks with `TTS_VOICE_DOBBI` while its turn is open; the next
        «компьютер» turn goes back to the normal voice. The backend check is
        load-bearing: aidar/kseniya/... are Silero speakers and a 400 from
        Coqui or edge would cost the whole sentence (the 10.11 man's-voice
        incident was the opposite failure, a silent fallback).
        """
        if (
            self._wake_kind == "dobbi"
            and self._tts_voice_dobbi
            and (self.tts_backend == "silero"
                 or ":5053" in self.tts_url or ":5054" in self.tts_url)
        ):
            return self._tts_voice_dobbi
        return self.tts_voice

    def _decode_and_normalise_mp3(self, mp3: bytes, speed: float = 1.0) -> bytes:
        """Sync MP3 decode + peak normalisation (the back half of _tts_fetch).

        pydub shells out to ffmpeg, so this MUST run via asyncio.to_thread:
        inline it froze the shared event loop — every room, Telegram and the
        stall monitor — for the decode duration of every sentence
        (13.12.2026 wave 2.1).
        """
        seg = AudioSegment.from_file(io.BytesIO(mp3), format="mp3")
        sr = TTS_PLAY_RATE
        seg = seg.set_frame_rate(sr).set_channels(1).set_sample_width(2)
        pcm = seg.raw_data
        pcm_arr = np.frombuffer(pcm, dtype=np.int16)
        peak = float(np.max(np.abs(pcm_arr))) if len(pcm_arr) else 0.0
        target = self._tts_target_peak
        gain = min(target / peak, 4.0) if peak > 0 else 1.0
        # Apply the gain in BOTH directions. The condition used to be
        # `gain > 1.2`, which can only ever BOOST: set the target below
        # the TTS's natural peak and the gain drops to e.g. 0.70, the
        # branch does not run, and the lever does NOTHING — which reads
        # from the field as "lowering the level did not fix the crackle"
        # rather than "the knob is broken". Half a percent of nothing is
        # the worst possible outcome for a diagnostic control.
        #
        # The dead band is 0.85..1.2, so behaviour at the default target is
        # bit-identical to before: measured 05.10.2026 peak 17091,
        # gain 1.17 => untouched, the TTS already sat at 52 % of full scale.
        applied = peak > 0 and (gain > 1.2 or gain < 0.85)
        if applied:
            pcm_arr = np.clip(pcm_arr * gain, -32768, 32767).astype(np.int16)
            pcm = pcm_arr.tobytes()
        # Log the numbers, not the decision: whether the crackle is
        # overdrive has to be settled by ear, so the log's job is to say
        # what was ACTUALLY sent.
        #
        # INFO, not DEBUG, and this used to be DEBUG — which made the whole
        # lever unreadable in the field. The logger runs at INFO (see the
        # `logger.setLevel(logging.INFO)` at the top of this module), so a
        # DEBUG line is not emitted at all. The entire point of an ENV knob
        # is that it is tuned from what the log actually prints; hiding its
        # numbers behind a level nobody enables is the same bug as shipping
        # the knob with no output. One line per synthesised sentence, which
        # is a handful per voice command.
        logger.info(
            f"[{self.stream_name}] tts pcm peak={peak:.0f} target={target} "
            f"gain={gain:.2f} applied={applied}"
            + (f" speed={speed}" if speed and speed != 1.0 else "")
            + f" out_peak={int(np.max(np.abs(np.frombuffer(pcm, dtype=np.int16)))) if len(pcm) else 0}"
        )
        return pcm

    async def _tts_fetch(self, text: str, speed: float = 1.0) -> bytes | None:
        """Synthesize one sentence to PCM (48kHz mono s16le, the camera
        speaker's native rate — see TTS_PLAY_RATE). Split out of _speak so the
        player can prefetch the NEXT sentence while the current one is still
        playing — without that overlap the playback queue runs dry between
        sentences and the speaker stutters with silence gaps.

        `speed` comes from the sentence itself (TTSentence.speed, the
        emotion -> speed map in backends.py); 1.0 is the neutral default.
        The key is added to the payload ONLY when it differs from 1.0 —
        edge_tts, the fallback endpoint, must keep the exact payload it
        always got, and Coqui synthesises bit-identically at 1.0 either way.

        **RETRIED ONCE, because the upstream fails ~3% of the time and every
        failure costs a whole sentence.** Measured 11.10.2026 across the TTS
        container's life: **25 HTTP 500 out of 776 requests (3.2%)** — so roughly
        one reply in thirty lost its text, and the user heard the apology
        instead of the answer. The cause is upstream, not ours: `edge-tts` fails
        the websocket handshake to Microsoft with `WSServerHandshakeError: 403`
        and its handler turns that into a 500. The NEXT request, ~0.5 s later,
        succeeded in every case checked — which is what makes a single retry the
        right instrument rather than a bigger change.

        **A 4xx is NOT retried.** A request the service rejected on its merits
        will be rejected identically, and retrying only delays the apology the
        user is waiting for. Only 5xx and transport errors are worth a second
        attempt.
        """
        headers = {}
        if self.tts_api_key:
            headers["Authorization"] = f"Bearer {self.tts_api_key}"
        payload = {
            "model": "tts-1",
            "input": text,
            "voice": self._tts_voice_for_turn(),
            "response_format": "mp3",
        }
        if speed and speed != 1.0:
            payload["speed"] = speed
        mp3 = None
        for attempt in range(1, _TTS_ATTEMPTS + 1):
            if attempt > 1:
                await asyncio.sleep(_TTS_RETRY_S)
            try:
                async with self.http_session.post(
                    self.tts_url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as r:
                    if r.status != 200:
                        # Logged because this path is SILENT, and silence here is
                        # what the user hears. Measured 10.10.2026 13:29:53, kitchen:
                        # the player ran twice and spoke nothing — no `tts pcm`, no
                        # warning, no apology — because synthesis returned None here
                        # and `if pcm else False` moved on. The room had an answer
                        # («Кофеварка уже включена.») and never said it.
                        logger.warning(
                            f"[{self.stream_name}] tts HTTP {r.status} "
                            f"(attempt {attempt}/{_TTS_ATTEMPTS}) for "
                            f"{text[:60]!r}"
                        )
                        if 400 <= r.status < 500:
                            return None      # rejected on its merits: retrying is pointless
                        continue
                    mp3 = await r.read()
                break
            except Exception as e:
                logger.warning(
                    f"[{self.stream_name}] tts request failed "
                    f"(attempt {attempt}/{_TTS_ATTEMPTS}) for {text[:60]!r}: {e!r}"
                )
                continue
        if not mp3:
            return None
        try:
            return await asyncio.to_thread(
                self._decode_and_normalise_mp3, mp3, speed
            )
        except Exception as e:
            logger.warning(f"[{self.stream_name}] TTS decode failed: {e}")
            return None

    async def _speak(self, text: str, reply: str = "") -> bool:
        """Synthesise `text` and play it; False when TTS produced nothing."""
        if _TIME_RE.search(text):
            logger.info(
                f"[{self.stream_name}] [TIME] TTS: {text!r} "
                f"(reply={reply!r})"
            )
        pcm = await self._tts_fetch(text)
        if not pcm:
            return False
        return await self._speak_pcm(pcm, reply)

    async def _play_audio_http(self, pcm: bytes) -> bool:
        """POST raw PCM to the camera's OpenIPC /play_audio endpoint.

        The rate travels in the Content-Type (`;rate=48000`), which is how
        majestic knows how to feed its 48 kHz speaker. Returns False when the
        endpoint is not configured or the POST failed, so the caller can fall
        back to the go2rtc backchannel.
        """
        if not self._play_audio_url:
            return False
        # Local on purpose. `_speak_pcm` keeps its own `sent_at` for the playback
        # guards, but that is a DIFFERENT frame: reusing the name here without
        # assigning it is exactly the NameError that silenced Whisper for two hours
        # on 07.10.2026, so the timer is taken here and `test_play_audio_logs_a_ratio
        # _on_success` drives the real function so an unbound name fails a test
        # instead of a live camera.
        sent_at = time.time()
        headers = dict(self._play_audio_headers)
        headers["Content-Type"] = f"application/octet-stream;rate={TTS_PLAY_RATE}"
        try:
            async with self.http_session.post(
                self._play_audio_url,
                data=pcm,
                headers=headers,
                # Generous, because the measurement says a slow camera is not a
                # dead one: 07.10.2026, HTTP 200 every time, 1 s of audio took
                # 3.5 s on the kitchen and 21.4 s once on the living room, 3 s took
                # 8.7 s and 37.0 s, and a 6 s clip got no answer at all within 60 s.
                # A flat 30 s is below several of those samples. The floor (20 s)
                # sits above every sample measured on a 1 s clip; the cap bounds a
                # genuinely silent camera.
                #
                # Nothing downstream waits on this response — the playback guards
                # read `sent_at`, captured before the POST — so this only bounds how
                # long a dead camera occupies the playback loop.
                timeout=aiohttp.ClientTimeout(total=min(
                    90.0, max(20.0, 8.0 * (len(pcm) / (TTS_PLAY_RATE * 2))))),
            ) as r:
                if r.status == 200:
                    # TIMED ON SUCCESS — the instrument this path did not have.
                    # Measured 08.10.2026: 1 s of audio answered in 0.060 s on the
                    # living room and 0.106 s on the kitchen, while a wedged
                    # `majestic` took 3-17x the audio length for the same 200. A
                    # response time several times the audio length is the only
                    # non-invasive evidence that the camera is playing stretched,
                    # and it is the ONLY evidence, because:
                    #   - the microphone cannot measure it (input is saturated:
                    #     input peaks of 20000/10000/4000 all capture as rms ~26300),
                    #   - a "normal" answer and a 3x-slow one are indistinguishable
                    #     by ear until it is bad enough to notice, and the report
                    #     then arrives as «писк ненормальный» with nothing in the
                    #     log to act on — this function was silent on success, so the
                    #     one case that mattered produced no line at all.
                    # Costs nothing: the POST is already made and the audio length
                    # is already known. Read by scripts/camera_watchdog.sh as
                    # `playback-slow`, symmetric with its `audio-starved` state —
                    # same fault (a wedged majestic), opposite direction (output
                    # instead of input), and the same cheap lever to clear it.
                    took = time.time() - sent_at
                    dur = len(pcm) / (TTS_PLAY_RATE * 2)
                    ratio = took / dur if dur > 0 else 0.0
                    logger.info(
                        f"[{self.stream_name}] play_audio {dur:.2f}s audio in "
                        f"{took:.2f}s (x{ratio:.1f})"
                    )
                    self._play_slow_ratio = ratio
                    return True
                logger.warning(
                    f"[{self.stream_name}] play_audio HTTP {r.status}"
                )
                return False
        except Exception as e:
            # `repr`, not `str`: `asyncio.TimeoutError` stringifies to the EMPTY
            # STRING, so this line read `play_audio failed: ` with nothing after the
            # colon — measured 14.10.2026 17:40:02, the room's «Да?» never played
            # and the one line that could have said why was blank. The same mistake
            # was fixed for Whisper on 10.10.2026 and missed here.
            logger.warning(f"[{self.stream_name}] play_audio failed: {e!r}")
            return False

    async def _settle_play_posts(self) -> None:
        """Wait for every outstanding `/play_audio` POST and fold in its result.

        Called before anything reads `_last_play_ok`. That flag is what decides
        whether a failed sentence gets an apology on top of a turn that already
        spoke, so it has to be real when it is read — and with the POSTs running
        in the background (see `_MAX_OUTSTANDING_PLAY_POSTS`) it is only real
        once they have come back.
        """
        tasks = list(getattr(self, "_play_tasks", ()))
        if not tasks:
            return
        self._play_tasks.clear()
        for t in tasks:
            try:
                # `shield`, because being cancelled while draining must not tear
                # down the uploads we are waiting to hear the verdict of.
                ok = await asyncio.shield(t)
            except asyncio.CancelledError:
                # A cancelled upload is a DEAD upload, not a cancelled turn.
                # `except Exception` does not catch this one — CancelledError
                # derives from BaseException since 3.8 — so without this line a
                # single cancelled task propagates out of the player loop and
                # aborts the whole turn mid-reply.
                ok = False
            except Exception:                                            # noqa: BLE001
                ok = False
            if ok:
                self._last_play_ok = True

    async def _speak_pcm(
        self, pcm: bytes, reply: str = "", wait: bool | None = None
    ) -> bool:
        """`wait=False` uploads in the background so the next sentence overlaps.

        `wait=None` means "ask the session" (`_play_overlap`). It is NOT the same
        as `wait=True`, and the distinction is deliberate: the player used to call
        this with two positional arguments, and a third keyword broke every test
        helper that mirrors the session by hand — the player's broad `except`
        turned `got an unexpected keyword argument 'wait'` into
        `TTS sentence failed`, i.e. a stub gap that read as a playback fault. That
        has happened twice in this file already.
        """
        if wait is None:
            wait = bool(getattr(self, "_play_overlap", False))
        sr = TTS_PLAY_RATE
        is_question = _is_question_reply(reply)
        self._speaking = True
        # Remember what we said so we can drop the echoed transcript later.
        self._last_tts_reply = reply.lower().strip().strip(".,!? -") if reply else ""
        self._last_tts_reply_at = time.time()

        # Block the mic while the speaker is actually sounding, and for NO longer.
        #
        # It used to add a 3 s echo tail on top of the clip, and that is what
        # swallowed the start of a natural follow-up. Measured 05.10.2026
        # 19:24: the reply «Выключила» finished at 19:24:24.3, the follow-up
        # window opened then, and the mute ran to 19:24:27.3 — so the utterance
        # that was collected STARTED at 19:24:27.2, i.e. the first ~1.3 s of
        # «а теперь выключи» was gone. Whisper got 5.92 s of what was left,
        # raw_rms=522, and returned EMPTY: the follow-up did not work, and the
        # log blamed the user for saying nothing.
        #
        # The return of our own voice is not this timer's job — it is handled by
        # two layers that are actually able to recognise it: `_is_echo`
        # (cross-correlation against the pcm we just stored, applied before the
        # chunk reaches the decoder) and `_echo_of_reply` on the transcript. The
        # wake word keeps its own longer tail (`_wake_suppress_until`), because a
        # decoded «компьютер» out of the speaker really is a false wake.
        # ONE clock for this whole function, taken before anything is sent. It used to
        # be read three times — at the mute, at the inflight guard, and again
        # inside the POST closure for the tails — so three timestamps that are
        # supposed to describe one clip were anchored to three different
        # moments, and only two of them were before the upload. `_post_and_close`
        # is a closure over exactly this variable for that reason.
        sent_at = time.time()
        # When the PREVIOUS clip's sound ends. Two /play_audio POSTs that start
        # 60-75 ms apart (27.11.2026 02:00 MSK, living room) made the camera
        # play one body over another and the reply sounded cut off. Waiting for
        # the HTTP response is not the fix — it is 3 s on a slow link and adds
        # exactly the gap this overlap was introduced to remove. The audio
        # clock is the natural boundary: start the next upload when the last
        # clip is due to finish sounding.
        prev_end = float(getattr(self, "_tts_play_end", 0.0))
        queued = self._out_track.queue_seconds() if self._out_track else (
            len(pcm) / (TTS_PLAY_RATE * 2)
        )
        try:
            # Record the audio we are about to play so the mic feed can later
            # be checked for our own echo (cross-correlation in _is_echo).
            self._store_tts_echo(pcm)

            audio_dur = len(pcm) / (sr * 2)
            # `sent_at` is the one taken at the top of this function, before
            # anything was sent. It used to be re-read HERE, after `_store_tts_echo`
            # and the `queued` computation, so the mute above and the tails inside
            # the POST closure were anchored to two different moments of the same
            # clip. The measurement that forced the original move, 07.10.2026:
            # `/play_audio` returns HTTP 200 but takes 3-5x the audio length on
            # the kitchen and 5x, 12x and >60 s on the living room (1 s -> 5.0 s,
            # 3 s -> 37.0 s, 6 s -> no answer within 60 s). Timing the post-playback
            # guards from the RESPONSE therefore added that whole latency to them:
            # a 30 s response muted the cross-room guard for 30 s AFTER the reply
            # had finished playing. A real report on 07.10.2026 08:50 — the reply
            # POST timed out at 30 s and the room never spoke it.
            played = False
            # Reset first, so an exception below cannot leave the previous turn's
            # `True` standing and suppress the apology for this one.
            self._last_play_ok = False

            async def _post_and_close():
                """Upload this sentence and arm the tails. Runs as a task when the
                caller does not wait.

                Split out of `_speak_pcm` so the SAME code serves both the waiting
                path (cues, single-clip replies, every other caller) and the
                overlapping one — two inline copies of this block is precisely the
                duplication that made the 07.10.2026 timing fix reach only the
                reply path.
                """
                nonlocal sent_at
                delay = prev_end - time.time()
                if delay > 0:
                    # Scheduled gap, NOT a wait for the previous POST's answer.
                    # Rebase all playback clocks to the moment we actually send.
                    await asyncio.sleep(delay)
                    sent_at = time.time()
                self._arm_playback_timing(sent_at, queued)
                # Same clock as the mute: the endpoint must not hear the reply
                # either, and a window anchored to the earlier synthesis moment
                # would end before the sound does.
                self._arm_tts_inflight(sent_at, queued)

                if self._play_audio_url:
                    # Preferred path: straight to the speaker at the right rate.
                    played = await self._play_audio_http(pcm)
                    if not played and self._out_track:
                        # The backchannel is a real fallback when the session exists,
                        # so this branch DID put audio somewhere.
                        self._last_play_ok = True
                        logger.warning(
                            f"[{self.stream_name}] falling back to the go2rtc "
                            f"backchannel — expect a ~6x pitch shift"
                        )
                    elif not played:
                        # Do NOT promise a fallback that does not exist. With
                        # `CAMERA_WEBRTC=false` there is no backchannel, so the reply
                        # is simply not spoken — and the log used to say it would be
                        # replayed, which sent the reader looking for audio that was
                        # never going to arrive. Measured 07.10.2026 08:50 on the
                        # kitchen: `play_audio failed` after 30 s, then exactly this
                        # line, then silence.
                        logger.warning(
                            f"[{self.stream_name}] /play_audio failed and no backchannel "
                            f"exists (CAMERA_WEBRTC off) — the reply was NOT spoken"
                        )

                if not played:
                    # Fallback: the WebRTC sendonly track -> go2rtc -> ONVIF
                    # backchannel. Timed as before, and deliberately NOT switched
                    # to `sent_at` the way every other write of this field now is.
                    # That branch has different physics: the clip is QUEUED onto a
                    # track that paces it, so when it starts sounding is a property
                    # of the queue, not of the moment it was handed over — and the
                    # measured return on this path is 3-40 s late, which is the
                    # whole reason `_ECHO_HORIZON_S` is 8 s wide. Sizing it from
                    # the send would claim the audio finished before it began.
                    # Every other path posts to `/play_audio`, where the body is
                    # the whole clip and it is audible as it arrives.
                    self._tts_play_end = time.time() + audio_dur
                    if self._out_track:
                        self._out_track._last_play_duration = audio_dur
                    chunk_size = sr * 20 // 1000 * 2
                    for i in range(0, len(pcm), chunk_size):
                        c = pcm[i : i + chunk_size]
                        if len(c) < chunk_size:
                            c += b"\x00" * (chunk_size - len(c))
                        if self._out_track:
                            # We just push chunks asynchronously now; the pacing
                            # is enforced inside AIVoiceOutputTrack.recv().
                            await self._out_track.queue_frame(c, sr)
                else:
                    # `/play_audio` returns as soon as the body is uploaded, so
                    # the sound belongs to the SENT moment, not the answered one.
                    #
                    # The comment above this branch used to assert the opposite —
                    # "the playback window starts AFTER the POST" — and that
                    # premise is what made `_tts_play_end` the one field the
                    # 07.10.2026 fix missed, because it looked deliberate. The
                    # consequence is measurable: the entrance hall answers a 0.4 s
                    # pip in 2.47 s (19.10.2026), so every timestamp taken here
                    # sat 2.47 s late — which is what pushed `_is_echo`'s horizon
                    # open long after the sound, and is the shape of the 07.10
                    # "room noise counted as our own echo" fault.
                    self._last_play_ok = True
                    self._arm_playback_timing(sent_at, audio_dur)
                    if self._out_track:
                        self._out_track._last_play_duration = audio_dur

                # Suppress wake detection AND inbound commands only for the direct
                # playback tail. The delayed TTS echo (returns via the mic 8-15s
                # later) is now caught precisely by cross-correlation in _is_echo,
                # so we no longer need a long blind lock that would also swallow
                # the user's answer to a question.
                #
                # THIS is the assignment that actually set the mute, and it carried a
                # 3 s echo tail (`1.5` for a question). Measured 05.10.2026 19:24:
                # that tail is why «а теперь выключи» was lost — the utterance that
                # got collected began at 19:24:27.2 with the mute ending at 19:24:27.3,
                # so its first second was already gone and Whisper returned empty.
                # It now ends with the audio. The WAKE word keeps its own tail
                # (`_wake_suppress_until` below), where a «компьютер» decoded out of
                # the speaker really would be a false wake; inbound AUDIO is
                # recognised by _is_echo and _echo_of_reply, which need no blind
                # window and do not need one to be correct.
                ECHO_TAIL = _SPEAKER_SETTLE_S
                # `sent_at`, not `time.time()`. This one was the last of the three and
                # the worst: `_speaking_until` is the HARD mic mute in `_feed_audio`
                # (`if time.time() < self._speaking_until: return`), so a POST that
                # answers 30 s late did not just delay a timestamp — it muted the
                # microphone for 30 s AFTER the reply had finished playing, which is
                # exactly the "camera stops hearing me" report and it would have broken
                # the question window (07.10.2026) on the very turn it was added for.
                # Caught by measuring it rather than by reading it: a 2 s clip with a
                # 30 s response produced `_speaking_until = 1032.3` against an audio
                # end of 1002.0.
                self._speaking_until = sent_at + audio_dur + ECHO_TAIL
                self._close_tts_inflight(audio_dur)
                global GLOBAL_TTS_UNTIL
                # Was `audio_dur + echo_tail` (up to 3 s), and it is the SECOND place
                # the same 3 s tail bit: it drops the finished transcript outright with
                # "TTS playback active (echo guard)", so even after the mic unmuted a
                # follow-up spoken right after the answer was thrown away. It is a
                # cross-camera guard, so it cannot use _is_echo (which is per session),
                # but the transcript-level `_echo_of_reply` check below identifies our
                # own voice in the text and is what should decide.
                # `sent_at`, not `time.time()`: see the measurement above. The response
                # can arrive many seconds after the speaker started, and the guard has
                # to describe the AUDIO, not the HTTP round trip.
                GLOBAL_TTS_UNTIL = sent_at + audio_dur + ECHO_TAIL
                global _GLOBAL_TTS_BY, _GLOBAL_TTS_DUR
                _GLOBAL_TTS_DUR = audio_dur
                _GLOBAL_TTS_BY = (
                    f"{self.stream_name} '{reply[:40]}' pcm={len(pcm)}B "
                    f"dur={audio_dur:.2f}s sr={sr}"
                )
                # Suppress the decoder for the playback plus a SHORT tail. This used to be
                # `audio_dur + 15.0`, which is the direct cause of "after the first
                # trigger the word stops working": a reply finished at T blocked
                # every «компьютер» until T+18, and the user's next two attempts
                # were decoded and thrown away. The delayed room return is not this
                # timer's job — `_is_echo` drops it by cross-correlation in
                # `_feed_audio` (and extends suppression by up to 20 s when, and
                # only when, a correlation actually matches).
                self._wake_suppress_until = sent_at + audio_dur + _ECHO_TAIL_S
                # The return is the REAL outcome, not a constant True. It used
                # to return True unconditionally, so on the `wait=True` path
                # `_last_play_ok = bool(played)` OVERWROTE the honest flag with
                # True for every room: the chorus verdict then named a room
                # whose POST had TIMED OUT ("the reply was NOT spoken") as
                # played — the third verdict lie in a row (17-18.11.2026,
                # probes #1-#3: first the is_question return value, then the
                # exception check, and under both of them THIS unconditional
                # True was what made the flag read True no matter what).
                # "The audio went out somewhere real" = `/play_audio` said
                # played, or the WebRTC backchannel queued it (the same
                # condition that sets `_last_play_ok` at the backchannel
                # branch above); with neither, nothing sounded.
                return bool(played or self._out_track)

            # Wait, or hand it to the background. The cues and every single-clip
            # caller keep the old behaviour; the player opts into overlapping so
            # the next sentence's bytes reach the camera while this one is still
            # being consumed. On a link carrying the stream at 15-36% of real time
            # the gap between sentences was the whole of the stutter: the log shows
            # a 2.71 s clip taking 7.01 s and the next sentence's POST not starting
            # until that finished (measured 16.10.2026, kitchen).
            if wait:
                played = await _post_and_close()
                self._last_play_ok = bool(played)
            else:
                if len(self._play_tasks) >= _MAX_OUTSTANDING_PLAY_POSTS:
                    # Bounded. Two in flight is enough to keep the speaker fed;
                    # more turns a slow link into a pile-up of audio the camera
                    # is already failing to play.
                    await self._settle_play_posts()
                t = asyncio.create_task(_post_and_close())
                self._play_tasks.add(t)
                t.add_done_callback(self._play_tasks.discard)
        except Exception as e:
            logger.warning(f"[{self.stream_name}] playback error: {e}")

        self._speaking = False
        return is_question

    # ------------------------------------------------------------------
    # Streamed long sentences (10.11.2026, coqui /v1/audio/speech/stream).
    #
    # Whole-file XTTS synthesis is RTF ~1.14 and produces NO sound until the
    # whole sentence is done (measured 46 chars -> 8.63 s audio -> 9.8 s
    # wall). The streaming endpoint emits ~2.74 s chunks every ~3.65 s (RTF
    # 1.33) — chunky, not continuous — so the relay buffers
    # `_TTS_STREAM_LEAD_S` of audio BEFORE the camera POST starts and keeps
    # roughly a second ahead afterwards: the speaker never drains between
    # chunks. First sound ~7.3 s instead of ~9.8 s, gap-free for ~22 s of
    # audio; longer sentences may tail-gap and the log says so instead of
    # hiding it.
    # ------------------------------------------------------------------

    @staticmethod
    def _sentence_is_long(text) -> bool:
        """The streamed path only pays off past the measured crossover.

        Below `_TTS_STREAM_MIN_CHARS` the whole-file path through the prefetch
        overlap is cheaper AND it hits the server-side PCM cache.
        """
        return len(str(text or "").strip()) >= _TTS_STREAM_MIN_CHARS

    def _extend_stream_timing(self, sent_at: float, cum_dur: float) -> None:
        """Extend every playback guard to cover streamed audio, per chunk.

        The whole-file path arms all guards once from a known duration; a
        stream does not know its duration up front, so each relayed chunk
        applies the SAME arithmetic (`sent_at` + audio) incrementally.
        Max-extension is what makes that safe — `_arm_playback_timing` already
        max-extends `_tts_play_end`/`_speaking_until`, and the two inline
        guards here are written the same way, so a later chunk can never
        SHORTEN a window an earlier, longer one opened.

        `sent_at` is the moment the camera POST started (the first byte handed
        to it), because that is when our audio can first sound — function entry
        only knows when coqui was ASKED, and the mute must describe the sound.
        """
        # `_speaking_until` is the hard mic mute in `_feed_audio`;
        # `_tts_play_end` is the `_is_echo` horizon. Both cover the audio END.
        self._arm_playback_timing(sent_at, cum_dur)
        # The pause endpoint must not decide on our own audio either — same
        # shape as `_arm_tts_inflight`, but with the cumulative duration, since
        # the stream keeps sounding well past `sent_at + _TTS_START_GUARD_S`.
        self._tts_playing_until = max(
            getattr(self, "_tts_playing_until", 0.0),
            sent_at + _TTS_START_GUARD_S + cum_dur,
        )
        # Cross-camera echo guard: covers the relayed audio plus the settle.
        global GLOBAL_TTS_UNTIL, _GLOBAL_TTS_BY, _GLOBAL_TTS_DUR
        g = sent_at + cum_dur + _SPEAKER_SETTLE_S
        if g > GLOBAL_TTS_UNTIL:
            GLOBAL_TTS_UNTIL = g
        _GLOBAL_TTS_DUR = cum_dur
        # The wake decoder gets the playback plus the SHORT `_ECHO_TAIL_S`: a
        # «компьютер» decoded out of our own speaker is a false wake, exactly
        # as on the whole-file path.
        self._wake_suppress_until = max(
            getattr(self, "_wake_suppress_until", 0.0),
            sent_at + cum_dur + _ECHO_TAIL_S,
        )

    async def _speak_stream(
        self, text: str, reply: str = "", speed: float = 1.0
    ) -> bool:
        """Stream ONE sentence from the TTS stream endpoint and relay the PCM
        to /play_audio as it is synthesised. Returns is_question, like
        `_speak_pcm`.

        **The contract with coqui**: the answer must be HTTP 200 and carry
        `X-Sample-Rate` BEFORE the first audio byte (the relay reads the rate
        from it). Non-200, a missing header, or a camera that refuses the POST
        before anything was relayed leaves `_stream_fallback_needed` set — the
        player then speaks the sentence through the whole-file path, and
        NOTHING was heard in the room, so the fallback cannot double-speak.
        A stream that dies MID-AUDIO does NOT set it: what was relayed already
        played, a fallback WOULD speak the reply twice, so the honest outcome
        is a truncated reply — logged, not retried.

        The `speed` key travels only when it differs from 1.0, exactly as in
        `_tts_fetch`: the edge_tts fallback payload stays byte-identical and
        coqui synthesises bit-identically at 1.0 either way.
        """
        is_question = _is_question_reply(reply)
        payload = {
            "model": "tts-1",
            "input": text,
            "voice": self._tts_voice_for_turn(),
            "response_format": "pcm",
        }
        if speed and float(speed) != 1.0:
            payload["speed"] = float(speed)
        headers = {}
        if self.tts_api_key:
            headers["Authorization"] = f"Bearer {self.tts_api_key}"

        self._speaking = True
        # Same fields `_speak_pcm` fills: `_echo_of_reply` recognises our own
        # sentence coming back, and it needs to know what we are saying.
        self._last_tts_reply = reply.lower().strip().strip(".,!? -") if reply else ""
        self._last_tts_reply_at = time.time()

        t0 = time.time()
        sent_at: float | None = None
        cum_dur = 0.0
        n_chunks = 0
        posted_any = False
        try:
            async with self.http_session.post(
                self.tts_stream_url,
                json=payload,
                headers=headers,
                # total=None: the stream legitimately lasts as long as the
                # sentence (RTF 1.33). A DEAD stream is caught by sock_read —
                # nothing arriving for `_TTS_STREAM_STALL_S` is a stall, and
                # what was already relayed keeps playing.
                timeout=aiohttp.ClientTimeout(
                    total=None, sock_connect=10, sock_read=_TTS_STREAM_STALL_S
                ),
            ) as r:
                if r.status != 200:
                    logger.warning(
                        f"[{self.stream_name}] TTS stream HTTP {r.status} for "
                        f"{len(text)} chars — falling back to the whole-file path"
                    )
                    return is_question
                src_rate = int(r.headers.get("X-Sample-Rate") or 0)
                if src_rate <= 0:
                    # The rate is not decorable after the fact: the relay has
                    # to resample to TTS_PLAY_RATE, and guessing it would
                    # pitch-shift the reply. Refuse, whole-file, no sound lost.
                    logger.warning(
                        f"[{self.stream_name}] TTS stream answered without "
                        f"X-Sample-Rate — falling back to the whole-file path"
                    )
                    return is_question

                dst_rate = TTS_PLAY_RATE
                lead_bytes = int(_TTS_STREAM_LEAD_S * dst_rate) * 2
                state = None  # audioop.ratecv state: chunk boundaries continuous
                buf = bytearray()
                # A TCP read ends at an arbitrary byte; audioop needs a whole
                # number of frames (width*nchannels = 2 bytes here) and dies
                # with `not a whole number of frames` on an odd fragment —
                # measured on the first live probe 11.11.2026, where the whole
                # relay bailed to the whole-file path. The tail is carried to
                # the next read instead of being fed.
                src_buf = bytearray()
                src_done = False
                stalled = False

                async def relay():
                    """Pull PCM from coqui, convert 22.05k -> 48k, hand it to
                    the camera POST. The lead is buffered before the first
                    yield, so `sent_at` — captured at that first yield — is
                    when the speaker can first sound, not when coqui was
                    asked."""
                    nonlocal sent_at, cum_dur, n_chunks, posted_any
                    nonlocal state, src_done, stalled
                    while True:
                        want = lead_bytes if sent_at is None else dst_rate * 2
                        while len(buf) < want and not src_done:
                            try:
                                raw = await r.content.read(src_rate * 2)
                            except asyncio.TimeoutError:
                                src_done = True
                                stalled = True
                                logger.warning(
                                    f"[{self.stream_name}] TTS stream stalled "
                                    f"(no bytes for {_TTS_STREAM_STALL_S:.0f}s) "
                                    f"after {cum_dur:.2f}s relayed — truncated"
                                )
                                break
                            if not raw:
                                src_done = True
                                break
                            src_buf.extend(raw)
                            whole = len(src_buf) - (len(src_buf) % 2)
                            if whole == 0:
                                continue
                            out, state = audioop.ratecv(
                                bytes(src_buf[:whole]), 2, 1, src_rate, dst_rate,
                                state,
                            )
                            del src_buf[:whole]
                            buf.extend(out)
                        if not buf:
                            return
                        if sent_at is None:
                            # Lead full (or the stream ended short): the camera
                            # POST starts NOW. From the first handoff there is
                            # no fallback — what plays is already on the camera.
                            sent_at = time.time()
                            posted_any = True
                            self._stream_fallback_needed = False
                            self._arm_tts_inflight(sent_at, 0.0)
                            global _GLOBAL_TTS_BY
                            _GLOBAL_TTS_BY = (
                                f"{self.stream_name} 'stream:{(reply or '')[:40]}' "
                                f"lead={_TTS_STREAM_LEAD_S:.1f}s"
                            )
                        chunk = bytes(buf[: dst_rate * 2])
                        del buf[: dst_rate * 2]
                        cum_dur += len(chunk) / (dst_rate * 2)
                        n_chunks += 1
                        self._extend_stream_timing(sent_at, cum_dur)
                        self._store_tts_echo(chunk)
                        yield chunk

                post_headers = dict(getattr(self, "_play_audio_headers", {}))
                post_headers["Content-Type"] = (
                    f"application/octet-stream;rate={TTS_PLAY_RATE}"
                )
                try:
                    async with self.http_session.post(
                        getattr(self, "_play_audio_url", ""),
                        data=relay(),
                        headers=post_headers,
                        # A slow camera is not a dead one (3-21x measured on
                        # whole-file POSTs), but a streaming POST reads from
                        # our generator, so a hang shows as a stalled body.
                        # sock_read bounds that; total stays None for the same
                        # reason as above.
                        timeout=aiohttp.ClientTimeout(
                            total=None, sock_connect=10, sock_read=90
                        ),
                    ):
                        pass
                except asyncio.TimeoutError as e:
                    if not posted_any:
                        self._stream_fallback_needed = True
                    logger.warning(
                        f"[{self.stream_name}] play_audio stream POST timed out "
                        f"after {cum_dur:.2f}s relayed: {e!r}"
                    )
                except Exception as e:
                    if not posted_any:
                        # Connect refused / 4xx / camera gone BEFORE the first
                        # byte: nothing sounded, whole-file fallback is honest.
                        self._stream_fallback_needed = True
                        logger.warning(
                            f"[{self.stream_name}] play_audio stream POST failed "
                            f"before anything was relayed: {e!r}"
                        )
                    else:
                        logger.warning(
                            f"[{self.stream_name}] play_audio stream POST died "
                            f"mid-stream after {cum_dur:.2f}s relayed (truncated): "
                            f"{e!r}"
                        )

                if sent_at is not None:
                    took = time.time() - sent_at
                    # Something really reached the speaker (truncated or not):
                    # the player reads `_last_play_ok` after this sentence to
                    # decide whether a LATER failed sentence may apologise, and
                    # a stale previous-turn value here is exactly the shape the
                    # 10.10.2026 fix guards against.
                    self._last_play_ok = True
                    # Sound lower bound: the camera cannot have finished before
                    # the last byte was delivered. Max-extends, so it can only
                    # push the guards out, never shorten them.
                    self._arm_playback_timing(sent_at, took)
                    self._close_tts_inflight(0)
                    logger.info(
                        f"[{self.stream_name}] play_audio stream {cum_dur:.2f}s in "
                        f"{took:.2f}s (rtf {(took / cum_dur) if cum_dur else 0:.2f}, "
                        f"first +{sent_at - t0:.2f}s, {n_chunks} chunks, "
                        f"{len(text)} chars{', truncated' if stalled else ''})"
                    )
                else:
                    logger.warning(
                        f"[{self.stream_name}] TTS stream produced no audio for "
                        f"{len(text)} chars — falling back to the whole-file path"
                    )
                    self._stream_fallback_needed = True
            return is_question
        except Exception as e:
            # Anything outside the two POSTs (session closed mid-flight, bug in
            # the relay): pre-first-chunk means nothing played, mid-stream means
            # truncated. The flag decides which the player sees.
            if not posted_any:
                self._stream_fallback_needed = True
            logger.warning(
                f"[{self.stream_name}] TTS stream failed after {cum_dur:.2f}s "
                f"relayed: {e!r}"
            )
            return is_question
        finally:
            self._speaking = False

    async def _speak_streamed(self, sent) -> tuple[bool, bool]:
        """Stream one sentence; returns (is_question, streamed_without_bail).

        `streamed_without_bail` is False ONLY when nothing reached the speaker
        (the stream never started) — the player may then fall back to the
        whole-file path without risking a double-speak. A truncated stream
        returns True: the audio already played.
        """
        # Pessimistic until `_speak_stream` proves the camera is playing: an
        # exception before the first handoff must read as "nothing played",
        # not as "carried on".
        self._stream_fallback_needed = True
        speed = getattr(sent, "speed", 1.0) or 1.0
        try:
            is_q = await self._speak_stream(str(sent), reply=str(sent), speed=speed)
        except Exception as e:
            logger.warning(f"[{self.stream_name}] TTS stream crashed: {e!r}")
            is_q = False
        return bool(is_q), not self._stream_fallback_needed

    async def _speak_apology_once(self) -> bool:
        """Speak the apology, if TTS can synthesise it at all.

        Returns whether something was spoken; the caller owns the once-per-turn
        guard. A fully dead TTS cannot speak the apology either — what must
        always survive is the trace, and `_tts_fetch` logs that.
        """
        apol = "Простите, голос сейчас не получился."
        fb_pcm = await self._tts_fetch(apol)
        if fb_pcm:
            await self._speak_pcm(fb_pcm, apol)
            return True
        return False
