"""Tests for vosk_wake.py — the decode-based wake word.

Docker-only like the other ONNX/vosk tests: the real model is 88 MB and only
present in the image. The pure parts (tolerant matching, the streaming protocol,
the state machine) are covered here without loading it, because those are where
the logic lives — a typo in the token matcher would otherwise only show up as a
silent wake word in a noisy room.

The design is a FREE (unconstrained) decoder, and the reason is the whole point
of this file's first test: the grammar-constrained variant had 100 % recall on
isolated bursts and produced ONE hypothesis across 25 s of live room speech. See
`vosk_wake.VoskWakeMatcher`'s docstring.

Numbers this was chosen for, measured on real material: 3/3 detections at 9 dB
SNR planted into live room audio, and 0 false accepts on 99 windows of held-out
television — against 229 false activations/hour for the acoustic head trained on
the same room.
"""
import contextlib
import json

import numpy as np
import pytest

# Deliberately NO sys.path.insert("/app") here. The other test files import their
# modules by bare name so pytest resolves them from the directory under test; this
# one originally pinned /app first, which made it exercise the module baked into
# the image rather than the copy being tested — and reported a NameError from a
# stale file while the source on disk was correct.
vosk_wake = pytest.importorskip("vosk_wake")


# --- the tolerant token matcher ------------------------------------------

def test_transcript_has_wake_matches_stem():
    """vosk spells the word inconsistently on short/noisy audio, so a prefix
    match on a token is required. Equality would report a working detector as
    broken."""
    assert vosk_wake.transcript_has_wake("компьютер")
    assert vosk_wake.transcript_has_wake("Компьютер включи свет")
    assert vosk_wake.transcript_has_wake("комп")                 # clipped
    assert vosk_wake.transcript_has_wake("ну компьютер")
    assert vosk_wake.transcript_has_wake("компьютер.")           # punctuation
    assert vosk_wake.transcript_has_wake("компЬЮТЕР")            # ё -> е


def test_transcript_has_wake_accepts_the_inflected_forms():
    """Vosk wrote «компьютеры» 22 times in a row while the user said
    «компьютер»; the allowlist only had the nominative singular, so the wake
    never fired until shouting produced the exact form (21.12.2026)."""
    for text in ("компьютеры", "нет компьютера", "к компьютеру",
                 "с компьютером", "о компьютере", "два компьютеров"):
        assert vosk_wake.transcript_has_wake(text), text


def test_transcript_has_wake_rejects_everything_else():
    """«компот» and «компания» are the reason this is an allowlist: a prefix
    match on "комп" admitted both, and each occurrence is a false activation."""
    for text in ("", "да", "не", "телевизор", "компания", "компот", "компьютерн",
                 "как дела", "подожди"):
        assert not vosk_wake.transcript_has_wake(text), text


def test_transcript_has_wake_handles_none():
    assert not vosk_wake.transcript_has_wake(None)


# --- streaming protocol --------------------------------------------------

class _FakeRec:
    """Minimal KaldiRecognizer stand-in with a scripted hypothesis sequence."""

    def __init__(self, model, sr, grammar=None):
        self.grammar = grammar
        self.seen = 0
        self.final_calls = 0
        self.hypotheses = list(getattr(_FakeRec, "script", ["да"]))

    def SetWords(self, _):
        pass

    def AcceptWaveform(self, data):
        self.seen += len(data)
        return False

    def PartialResult(self):
        h = self.hypotheses.pop(0) if self.hypotheses else ""
        return json.dumps({"partial": h})

    def FinalResult(self):
        self.final_calls += 1
        return json.dumps({"text": ""})


@contextlib.contextmanager
def fake_recognizer(script=("да",)):
    """Swap vosk.KaldiRecognizer for the duration of a test.

    Must wrap `begin()` too: constructing a real recogniser against the stub
    model raises before any stub of ours is in place.
    """
    _FakeRec.script = list(script)
    import vosk
    orig = getattr(vosk, "KaldiRecognizer", None)
    vosk.KaldiRecognizer = lambda model, sr, grammar=None: _FakeRec(
        model, sr, grammar)
    try:
        yield
    finally:
        if orig is not None:
            vosk.KaldiRecognizer = orig


@pytest.fixture
def matcher():
    """A VoskWakeMatcher whose model is a plain object."""
    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    m.model_path = "fake"
    m.max_secs = 1.0
    m._model = object()
    m.triggers = 0
    m.decodes = 0
    m.reset()
    return m


CHUNK = np.zeros(3200, dtype=np.int16).tobytes()   # 200 ms


def test_feed_is_noop_until_begin(matcher):
    """An utterance must be started explicitly on VAD onset: a fresh recogniser
    per window is what bounds the decoder's context in a room whose VAD never
    reports silence."""
    assert matcher.feed(CHUNK) is False
    assert matcher.triggers == 0


def test_stop_matcher_fires_only_on_its_primary_token(matcher):
    """The emergency-stop matcher shares this class with the wake matcher.
    With `primary_tokens={"заткнись"}` a decoded «компьютер» must NOT fire
    (that would cancel a dialogue on its own wake word) and «заткнись»
    must. The default matcher keeps firing on the wake word only."""
    matcher.primary_tokens = frozenset({"заткнись"})
    with fake_recognizer(("компьютер", "компьютер заткнись")):
        matcher.begin()
        assert matcher.feed(CHUNK) is False, "stop matcher fired on the wake word"
        # Token anywhere in the hypothesis fires (unlike the transcript
        # path's exact match) — pinned so the asymmetry is a decision
        # on record, not an accident of the occurrence counter.
        assert matcher.feed(CHUNK) is True, "stop matcher missed «заткнись»"


def test_feed_survives_a_concurrent_reset(matcher):
    """reset() runs from the event loop while feed() runs in a worker thread
    (asyncio.to_thread). It must not null the recognizer out from under an
    in-flight feed: the live crash was AttributeError: 'NoneType' object has
    no attribute 'PartialResult' (21.12.2026)."""

    class _RacingRec:
        def __init__(self, owner):
            self.owner = owner

        def AcceptWaveform(self, data):
            self.owner._rec = None   # the other thread resets mid-feed
            return False

        def PartialResult(self):
            return json.dumps({"partial": ""})

    with fake_recognizer(("да",)):
        matcher.begin()
        matcher._rec = _RacingRec(matcher)
        assert matcher.feed(CHUNK) is False


def test_matcher_uses_a_free_decoder(matcher):
    """Regression guard for the design decision: passing a grammar to
    KaldiRecognizer makes it reject the wake word on live room audio."""
    seen = {}

    class _GrammarSpy(_FakeRec):
        def __init__(self, model, sr, grammar=None):
            seen["grammar"] = grammar
            super().__init__(model, sr, grammar)

    with fake_recognizer(("да",)):
        import vosk
        orig = vosk.KaldiRecognizer
        vosk.KaldiRecognizer = _GrammarSpy
        try:
            matcher.begin()
            matcher.feed(CHUNK)
        finally:
            vosk.KaldiRecognizer = orig

    assert seen["grammar"] is None, (
        "a grammar-constrained recogniser was requested; on live room audio it "
        "cannot hear «компьютер» (1 hypothesis in 25 s of speech)"
    )


def test_feeds_only_the_new_audio(matcher):
    """AcceptWaveform appends to the decoder's context. Re-feeding an
    accumulated buffer made the live recogniser hear the same window repeatedly
    and its hypothesis collapse to ''. Only the new bytes may be handed over."""
    with fake_recognizer(("да",)):
        matcher.begin()
        for _ in range(5):
            matcher.feed(CHUNK)

    rec_sizes = []

    class _SizeSpy(_FakeRec):
        def AcceptWaveform(self, data):
            rec_sizes.append(len(data))
            return super().AcceptWaveform(data)

    with fake_recognizer(("да",)):
        import vosk
        orig = vosk.KaldiRecognizer
        vosk.KaldiRecognizer = _SizeSpy
        try:
            matcher.begin()
            matcher.max_secs = 3600.0   # keep the window open for 5 chunks
            for _ in range(5):
                matcher.feed(CHUNK)
        finally:
            vosk.KaldiRecognizer = orig

    assert rec_sizes == [len(CHUNK)] * 5, (
        f"recogniser got {rec_sizes} — each call must carry only new audio"
    )


def test_fires_exactly_once_per_window(matcher):
    """The session calls _fire_wake() on every True, so a second True would
    restart the wake."""
    with fake_recognizer(("компьютер", "компьютер", "компьютер")):
        matcher.begin()
        results = [matcher.feed(CHUNK) for _ in range(4)]
    assert results[0] is True
    assert results.count(True) == 1
    assert matcher.triggers == 1
    assert matcher.last_text == "компьютер"


def test_no_wake_while_nothing_matches(matcher):
    with fake_recognizer(("", "да", "включи", "")):
        matcher.begin()
        assert [matcher.feed(CHUNK) for _ in range(4)] == [False] * 4
    assert matcher.triggers == 0
    assert matcher.last_partial == ""


def test_max_secs_bounds_by_audio_not_wall_clock(matcher):
    """The context bound must count AUDIO RECEIVED.

    With a wall-clock bound the recogniser was discarded every 3 s having
    consumed almost nothing (the wake path used to be VAD-gated, so only ~5 % of
    chunks reached it), and its hypothesis never developed — 1 hit in 5 live
    attempts against 4 decodes of the same recording when fed continuously.
    """
    m = matcher
    with fake_recognizer(("да", "да", "да")):
        m.begin()
        m.max_secs = 999.0     # huge in seconds ...
        m._t0 -= 3600.0        # ... and an hour of wall clock later
        assert m.feed(CHUNK) is False
    assert m.active is True, "wall clock must NOT end the window"

    built = []

    class _CountRec(_FakeRec):
        def __init__(self, model, sr, grammar=None):
            built.append(1)
            super().__init__(model, sr, grammar)

    # the window must ROLL OVER, not go dead: a bare reset() left _rec = None
    # and every later feed() returned False until the caller called begin()
    with fake_recognizer(("да", "да")):
        import vosk
        orig = vosk.KaldiRecognizer
        vosk.KaldiRecognizer = _CountRec
        try:
            m.max_secs = 0.1       # 0.1 s of AUDIO
            m.begin()
            for _ in range(6):
                m.feed(CHUNK)      # 6 x 0.2 s
        finally:
            vosk.KaldiRecognizer = orig

    assert m.active is True, "the window must roll over, not go dead"
    assert len(built) > 1, "the recogniser must actually be rebuilt"
    assert m.triggers == 0


def test_default_window_is_long_enough_to_hold_the_word():
    """Regression guard for the measured miss rate.

    On an 84 s livingroom recording with five spoken wake words, a 3 s context
    window detected 2 and an 8 s window detected 4 — the reset was cutting
    through the word itself. 8 s and 30 s score the same, so the default sits
    above both.
    """
    assert vosk_wake.VoskWakeMatcher.__init__.__defaults__[0] >= 8.0


def test_flush_closes_the_window_without_firing(matcher):
    """flush() has nothing to decide — the recogniser reports as it goes — but it
    must still hand a clean window to the next utterance."""
    with fake_recognizer(("да",)):
        matcher.begin()
        assert matcher.flush() is False
    assert matcher.active is False


def test_flush_when_idle(matcher):
    assert matcher.flush() is False


def test_reset_keeps_lifetime_counters(matcher):
    """`triggers` is the "why did it not fire?" evidence in the logs; zeroing it
    on every reset erased exactly the information needed to debug a mute room."""
    matcher.triggers = 5
    matcher.decodes = 3
    matcher.reset()
    assert matcher.triggers == 5
    assert matcher.decodes == 3
    assert matcher.active is False

# --- a second speaker's «компьютер» left no trace at all (06.10.2026) --------
#
# Measured: a second voice said the wake word in the living room and the room
# ignored her for twenty minutes. The log read `suppressed=0` and
# `drop[muted=395 echo=69]` — the gate never refused and the mic never muted — so
# the decoder simply never fired, and BOTH remaining explanations are silent:
# it did not decode the word, or it decoded a spelling outside WAKE_TOKENS and
# transcript_has_wake dropped it. Five spellings are allowed because five were
# observed, so a different voice lands outside the list by construction.


def test_a_near_miss_is_reported_and_never_matched():
    """The distinction that needs different fixes: heard-and-discarded by the
    allowlist, versus not heard at all."""
    from vosk_wake import wake_near_miss, transcript_has_wake, WAKE_TOKENS

    # Outside the list but unmistakably the word. NOT «компьытер» — that one is
    # already allowed, which is exactly how the list got its five entries.
    for spelling in ("компъюта", "компьютэ", "компютера", "компьытеро"):
        assert transcript_has_wake(spelling) is False, (
            f"{spelling!r} must not match — the allowlist is exact on purpose"
        )
    assert wake_near_miss("компъюта") == "компъюта"
    assert wake_near_miss("компьютэ") == "компьютэ"
    assert wake_near_miss("датте включи свет") == "", (
        "ordinary speech must not raise the near-miss alarm"
    )
    # Every allowed spelling stays allowed, and never reports itself.
    for tok in WAKE_TOKENS:
        assert transcript_has_wake(tok) is True
        assert wake_near_miss(tok) == ""


def test_the_near_miss_counter_survives_until_it_is_read():
    """It has to be visible in `vosk diag` as well as in the log, because the log
    is rare and the diag is what gets read after a silent room."""
    import json
    import numpy as np

    # Built the way tests/test_vosk_wake.py builds one — via __new__, so no 88 MB
    # model is loaded — which is also the case the class-level defaults exist for.
    import vosk_wake

    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    m.model_path = "fake"
    m.max_secs = 1.0
    m._model = object()
    m.triggers = 0
    m.decodes = 0
    m.near_misses = 0
    m.last_near_miss = ""
    m.reset()
    # No begin(): it would call vosk.KaldiRecognizer against the fake model. The
    # recogniser is stubbed below, which is the whole point of this test.
    # Drive it with a hypothesis that is close but not allowed: the thing under
    # test is the counter and the report, not the model.
    class _Rec:
        def __init__(self):
            self.n = 0

        def AcceptWaveform(self, pcm):
            self.n += 1
            return self.n > 1

        def Result(self):
            return json.dumps({"text": "компъюта"})

        def PartialResult(self):
            return json.dumps({"partial": ""})

    m._rec = _Rec()
    chunk = np.zeros(2560, dtype=np.int16).tobytes()
    assert m.feed(chunk) is False, "a near miss must not fire the wake"
    assert m.feed(chunk) is False
    assert m.near_misses >= 1
    assert m.last_near_miss == "компъюта"


def test_a_word_fires_once_and_its_tail_does_not(matcher):
    """The SAME word must not fire twice — and a word said AGAIN must.

    Measured 21.10.2026 08:38-08:39, `camera-corridor1`: one spoken
    «компьютер» produced FIVE fires, and every fire clears
    `_vad_speech_buf`, so the command the user was saying was destroyed five
    times over and the room answered «Wake with no command — sending greeting».

    The old code reset the recogniser right after a fire, so the fresh
    recogniser received the TAIL of the word that was still arriving (the
    corridor delivered that word over 2.6 s of wall time) and decoded it as a
    new «компьютер». The recogniser's hypothesis is a growing transcript, so
    the OCCURRENCE COUNT is what tells the tail from a new word.
    """
    class _Rec:
        def __init__(self):
            self.partial = ""

        def AcceptWaveform(self, pcm):
            return False

        def Result(self):
            return json.dumps({"text": self.partial})

        def PartialResult(self):
            return json.dumps({"partial": self.partial})

    rec = _Rec()
    matcher._rec = rec
    chunk = np.zeros(2560, dtype=np.int16).tobytes()

    rec.partial = "компьютер"
    assert matcher.feed(chunk) is True, "the word must fire"
    # The tail of the same word arrives: the hypothesis still holds ONE
    # occurrence, and that is the same word, not a new one.
    assert matcher.feed(chunk) is False, (
        "the tail of the word just heard fired the room again"
    )
    # The user says it AGAIN: the hypothesis grows to two occurrences, and that
    # is a NEW word — a wake word exists so that saying it gets attention.
    rec.partial = "компьютер компьютер"
    assert matcher.feed(chunk) is True, (
        "a word the user says AGAIN must fire — the rule is one fire per SPOKEN "
        "word, not one fire per recogniser context"
    )
    assert matcher.triggers == 2


def test_the_wake_word_leaving_the_hypothesis_re_arms_the_matcher(matcher):
    """After the word is gone from the hypothesis the next one is a new word."""
    class _Rec:
        def __init__(self):
            self.partial = ""

        def AcceptWaveform(self, pcm):
            return False

        def Result(self):
            return json.dumps({"text": self.partial})

        def PartialResult(self):
            return json.dumps({"partial": self.partial})

    rec = _Rec()
    matcher._rec = rec
    chunk = np.zeros(2560, dtype=np.int16).tobytes()

    rec.partial = "компьютер"
    assert matcher.feed(chunk) is True
    rec.partial = ""
    assert matcher.feed(chunk) is False
    rec.partial = "компьютер"
    assert matcher.feed(chunk) is True, (
        "the word left the hypothesis, so this is a new word"
    )


# --- a short word is finalised AFTER the loud audio has gone ---------------
# Measured 25.11.2026 on the living room: «добби включи свет» was decoded in a
# FINAL segment at t=260.32, 1.92 s after the loud 22 887-peak speech at t=258.4.
# The trailing 1.9 s window had already gone quiet (peak 1751, loud 0/2), so the
# gate called a real wake "silence, not a voice". A FINAL segment must be judged
# on the audio that PRODUCED it, not on the silence at the moment it arrived.


def test_final_segment_keeps_the_peak_of_the_whole_segment():
    from collections import deque

    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    # 12 quiet chunks at the trigger + a loud chunk 1.9 s earlier.
    m._peak_win = deque([300] * 11 + [22887], maxlen=50)
    m.last_from_final = True
    peak = getattr(m, "wake_evidence_peak", lambda: 0)()
    loud = getattr(m, "wake_evidence_loud", lambda bar: 0)(3000)
    assert peak == 22887, f"the segment's loud speech was lost: {peak}"
    assert loud == 1, f"the loud chunk was not counted: {loud}"


def test_partial_segment_does_not_lend_old_peak_evidence():
    from collections import deque

    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    m._peak_win = deque([300] * 11 + [22887], maxlen=50)
    m.last_from_final = False
    assert getattr(m, "wake_evidence_peak", lambda: 0)() == 0
    assert getattr(m, "wake_evidence_loud", lambda bar: 0)(3000) == 0


def test_old_segment_loud_chunk_does_not_lend_evidence_to_a_new_final():
    """The 50-chunk peak window spans ~8 s. An unscoped window let a TV burst
    from the PREVIOUS segment satisfy the click guard for a final that contained
    no loud audio at all. The window must be filtered to the segment that
    produced the final — without clearing it on the final (pre-final peaks of
    that same segment are load-bearing)."""
    from collections import deque

    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    m._peak_win = deque([32000] + [300] * 11, maxlen=50)  # old TV burst first
    m._peak_seg = deque([0] + [1] * 11, maxlen=50)
    m._final_seg = 1
    m.last_from_final = True
    assert m.wake_evidence_peak() == 300
    assert m.wake_evidence_loud(3000) == 0


def test_pre_final_peak_in_the_same_segment_is_kept():
    """The loud chunk must still count when it belongs to the final's segment,
    even though it arrived 1.92 s before the word was finalised."""
    from collections import deque

    m = vosk_wake.VoskWakeMatcher.__new__(vosk_wake.VoskWakeMatcher)
    m._peak_win = deque([22887] + [300] * 11, maxlen=50)
    m._peak_seg = deque([1] * 12, maxlen=50)
    m._final_seg = 1
    m.last_from_final = True
    assert m.wake_evidence_peak() == 22887
    assert m.wake_evidence_loud(3000) == 1


def test_feed_tags_each_chunk_with_its_segment():
    """Wire check: a final closes its segment; the loud chunks BEFORE it must
    carry that segment's tag, and chunks fed afterwards the next one's."""
    import numpy as np

    from vosk_wake import VoskWakeMatcher

    m = VoskWakeMatcher.__new__(VoskWakeMatcher)
    m.model_path = "fake"
    m.max_secs = 30.0
    m._model = object()
    m.triggers = m.decodes = 0
    m.alt_word = ""
    m.alt_tokens = frozenset()
    m.reset()          # begin() would import the real vosk module; stub _rec below

    class _Rec:
        def __init__(self):
            self.final = False

        def SetWords(self, v):
            pass

        def AcceptWaveform(self, pcm):
            return self.final

        def Result(self):
            return __import__("json").dumps({"text": ""})

        def PartialResult(self):
            return __import__("json").dumps({"partial": ""})

    m._rec = _Rec()
    loud = np.full(2560, 12000, dtype=np.int16).tobytes()
    quiet = np.zeros(2560, dtype=np.int16).tobytes()
    m.feed(loud)
    first = m._final_seg if hasattr(m, "_final_seg") else None
    assert list(m._peak_seg) == [0]
    m._rec.final = True
    m.feed(quiet)                      # final closes segment 0
    assert m._final_seg == 0
    assert m.wake_evidence_peak() == 12000
    m._rec.final = False
    m.feed(quiet)                      # now belongs to segment 1
    assert list(m._peak_seg)[-1] == 1


def test_a_ringing_room_accepts_a_near_miss_as_wake(matcher):
    """The ringtone plays from the camera's own speaker into its mic and
    masks the voice, so the decoder tends to hear «компьютеры» instead of the
    exact form. While that room is ringing, the near miss counts."""
    # «компьюта» is a real near miss (same 5-char stem, not a truncation).
    with fake_recognizer(("компьюта",)):
        matcher.begin()
        assert matcher.feed(CHUNK) is False, "quiet room: no relaxation"
    with fake_recognizer(("компьюта",)):
        matcher.begin()
        assert matcher.feed(CHUNK, relax=True) is True


def test_ringing_relaxation_does_not_refire_the_same_word(matcher):
    with fake_recognizer(("компьюта", "компьюта")):
        matcher.begin()
        assert matcher.feed(CHUNK, relax=True) is True
        assert matcher.feed(CHUNK, relax=True) is False, "same breath refires"
