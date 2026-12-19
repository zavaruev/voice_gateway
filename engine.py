"""Local audio engine: VAD, wake word, utterance state machine, STT.

PURPOSE
    Front half of the voice pipeline. Feeds it raw PCM (int16, 16 kHz,
    mono, one chunk at a time) and it decides: is this speech (Silero VAD
    via ONNX), was it addressed to us (openWakeWord), when does an
    utterance start/end (CameraProcessor state machine), and finally it
    sends the recorded WAV to the STT HTTP endpoint and hands the
    transcript to main.py through callbacks.

ROLE IN THE CASCADE (three-level voice control of the smart home)
    ESP32 satellite -> main.py (FastAPI :6050, audio/VAD/STT/TTS) ->
    jev-router (L1 :8091) -> smolagents-worker (L2 :8092) -> Hermes (L3)
    -> Home Assistant. This module produces the TRANSCRIPT that feeds the
    whole chain; everything after STT (routing, agent, tools) happens
    elsewhere. camera_client.py imports LocalAudioEngine/CameraProcessor/
    AgentState for the always-on camera microphones.

CONTRACTS
    LocalAudioEngine
      initialize_models(wakeword_path)  load ONNX models once at startup
      check_vad(audio_int16) -> bool    per-chunk speech verdict
      check_wakeword(audio_int16, threshold, stream, vad_ok) -> bool
                                         wake verdict + self.last_score
      reset_vad()                       clear state between utterances
    CameraProcessor
      process_chunk(audio_int16)        async entry point, call per chunk
      on_activation_cb / on_command_cb  async callbacks wired by main.py
    STT: POST a WAV (16 kHz mono) to SPEECHES_STT_URL with a faster-whisper
    model + language=ru; any HTTP/transport failure returns "" and the
    chunk is treated as "nothing to do" — STT must never crash the loop.

DESIGN NOTES / WHY
    The two VAD paths keep SEPARATE recurrent state (utterance vs wake)
    because they see different chunk boundaries; the wake path resets its
    state on any feed gap >200 ms and must be fed RAW int16 (no gain, no
    per-chunk AGC) — see the measured numbers in _ww_vad_speech/ 
    check_wakeword, both failure modes were observed in the field.
    `SPEECHES_STT_URL` is a legacy hardcoded default; point deployments at
    an env-configured URL instead of committing new addresses (repo is
    public — no IPs/keys in code).
"""

import logging
import time
import types
import numpy as np
import onnxruntime as ort
from openwakeword.model import Model


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setLevel(logging.INFO)
    _h.setFormatter(logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-7s | engine:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(_h)


# Legacy hardcoded STT endpoint (Speeches-style faster-whisper API).
# Kept as-is for compatibility; deployments should point this at their own
# instance — never commit NEW addresses or credentials here (public repo).
# No STT default here: the gateway reads WHISPER_URL (main.py). This module
# never calls the STT endpoint itself.


def _ring_buffer_tail(ring, write, filled, size, take):
    """Last `take` samples of a ring, chronological, as a contiguous int16
    array — the exact equivalent of openWakeWord's `list(deque)[-take:]`.

    Free function rather than a method: _use_numpy_ring_buffer installs the
    patched methods with types.MethodType, and a closure defined *inside* that
    function is not reachable from them by name.
    """
    take = min(take, filled)
    if take <= 0:
        return ring[:0]
    start = (write - take) % size
    if start + take <= size:
        return ring[start:start + take]
    return np.concatenate([ring[start:], ring[:start + take - size]])


def _use_numpy_ring_buffer(oww_model) -> None:
    """Replace openWakeWord's deque-of-Python-ints audio buffer with a numpy ring.

    openWakeWord's AudioFeatures keeps `raw_data_buffer` as a
    `deque(maxlen=160_000)` and, on every mel update, does
    `list(self.raw_data_buffer)[-n-480:]` — rebuilding the ENTIRE 10 s
    history as 160 000 Python objects in order to use 3040 of them. Measured
    on a 16 kHz livingroom capture: 3.8 ms of a 15.4 ms predict() call, 24% of
    the whole wake path, spent on garbage. It is the single biggest per-camera
    cost after the embedding CNN, and it grows with no useful signal.

    The ring holds the same samples in the same order as int16, so the mel
    model receives bit-identical input (`_get_melspectrogram` casts the list
    path via `np.array(x).astype(np.int16)` anyway) and every downstream score
    is unchanged. `tests/test_wake_ring_buffer.py` asserts that equality
    against real ONNX graphs, because a wake model that silently shifts scores
    is worse than a slow one.

    Idempotent, and only touches openWakeWord's own two methods — grepped the
    library: nothing outside utils.py reads `raw_data_buffer`.
    """
    feat = oww_model.preprocessor
    if getattr(feat, "_numpy_ring", False):
        return
    size = feat.raw_data_buffer.maxlen
    feat._ring = np.zeros(size, dtype=np.int16)
    feat._ring_w = 0
    feat._ring_n = 0

    def _buffer_raw_data(self, x):
        arr = np.asarray(x, dtype=np.int16)
        if len(arr) < 400:
            raise ValueError(
                "The number of input frames must be at least 400 samples "
                "@ 16khz (25 ms)!"
            )
        n = len(arr)
        w = self._ring_w
        first = min(n, size - w)
        self._ring[w:w + first] = arr[:first]
        if n > first:  # wrapped
            self._ring[:n - first] = arr[first:]
        self._ring_w = (w + n) % size
        self._ring_n = min(self._ring_n + n, size)

    def _streaming_melspectrogram(self, n_samples):
        # list(...)[-n-480:] becomes an int16 view — same samples, no rebuild
        self.melspectrogram_buffer = np.vstack(
            (
                self.melspectrogram_buffer,
                self._get_melspectrogram(
                    _ring_buffer_tail(
                        self._ring, self._ring_w, self._ring_n, size,
                        n_samples + 160 * 3,
                    )
                ),
            )
        )
        if self.melspectrogram_buffer.shape[0] > self.melspectrogram_max_len:
            self.melspectrogram_buffer = self.melspectrogram_buffer[
                -self.melspectrogram_max_len:, :
            ]

    # Bound, not bare: these replace INSTANCE attributes, so a bare function
    # would be called with no `self` and blow up on the first chunk.
    feat._buffer_raw_data = types.MethodType(_buffer_raw_data, feat)
    feat._streaming_melspectrogram = types.MethodType(
        _streaming_melspectrogram, feat
    )
    feat._numpy_ring = True


class LocalAudioEngine:
    """Shared inference state for VAD + wake word (one instance per mic).

    Holds the Silero ONNX session, the openWakeWord model and the
    recurrent state of BOTH VAD paths. Not thread-safe by design: main/
    camera loops call it from a single worker thread per stream (the few
    asyncio callers use asyncio.to_thread to stay off the event loop)."""

    def __init__(self, vad_threshold: float = 0.5):
        """Create the ONNX session and default buffers.

        The actual Silero/openWakeWord weights are loaded lazily by
        load(); construction alone must stay cheap enough to call in tests.
        """
        self.vad_session = None
        self.oww_model = None
        self.vad_threshold = vad_threshold
        self._vad_buffer = np.array([], dtype=np.float32)
        self._vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._vad_calls = 0
        self._ww_calls = 0
        self.last_score = 0.0
        # Dedicated Silero state for the wake-word path (independent from the
        # utterance VAD above — the two consume different chunk boundaries).
        self._wwv_buffer = np.array([], dtype=np.float32)
        self._wwv_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._wwv_context = np.zeros((1, 64), dtype=np.float32)

    def initialize_models(self, wakeword_path: str = ""):
        """Load Silero VAD (+ optional openWakeWord) once at startup.

        VAD is loaded from `silero_vad.onnx` in the working directory;
        threads are pinned to 1 (the model is tiny — a thread pool would
        cost more than it saves on this box). `wakeword_path` selects a
        custom wake model with the shared embedding model, otherwise the
        built-in "alexa" model is used. Raises on missing model files —
        deliberately, so a bad deploy fails at boot, not mid-utterance."""
        logger.info("Loading Silero VAD (ONNX)...")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.vad_session = ort.InferenceSession(
            "silero_vad.onnx", sess_options=opts, providers=["CPUExecutionProvider"]
        )

        if wakeword_path:
            self.oww_model = Model(
                wakeword_model_paths=[wakeword_path],
                embedding_onnx_model_path="config/embedding_model.onnx",
            )
            logger.info(f"Loading openWakeWord model: {wakeword_path}")
        else:
            self.oww_model = Model()
            logger.info("Loading openWakeWord built-in models (alexa)...")
        _use_numpy_ring_buffer(self.oww_model)
        logger.info("Local models initialized.")

    def reset_vad(self):
        """Clear utterance VAD buffer + recurrent state (call between
        utterances / on state transitions).

        Note: this also (re)creates `_vad_context`, which __init__ does
        NOT set — so reset_vad() must run before the first check_vad()
        call (CameraProcessor.set_state does it for LISTENING/SPEAKING).
        Stale LSTM state from the previous utterance would mis-score the
        first windows of the next one."""
        self._vad_buffer = np.array([], dtype=np.float32)
        self._vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._vad_context = np.zeros((1, 64), dtype=np.float32)

    def check_vad(self, audio_int16: np.ndarray) -> bool:
        """Speech verdict for one chunk (True = speech above threshold).

        The chunk is scaled to float32 (with a 32x gain for quiet mics,
        then hard-clipped to [-1,1] — safe for this utterance head; do NOT
        copy the gain into the wake path, see _ww_vad_speech), appended to
        the buffer and consumed in Silero's 512-sample windows. Returns
        whether the BEST window probability exceeds `vad_threshold`, i.e.
        speech anywhere in the chunk wins; the buffer keeps the ragged
        remainder until the next call.
        """
        self._vad_calls += 1
        gain = 32.0
        audio_float32 = audio_int16.astype(np.float32) * gain / 32768.0
        np.clip(audio_float32, -1.0, 1.0, out=audio_float32)
        self._vad_buffer = np.concatenate((self._vad_buffer, audio_float32))
        max_prob = 0.0
        while len(self._vad_buffer) >= 512:
            # Silero's native window at 16 kHz is 512 samples; the model
            # input is the previous 64-sample context prefixed to it, and
            # only the tail survives as the next context.
            chunk = self._vad_buffer[:512]
            self._vad_buffer = self._vad_buffer[512:]
            full_input = np.concatenate([self._vad_context, chunk[np.newaxis, :]], axis=1)
            out, self._vad_state = self.vad_session.run(
                None,
                {"input": full_input, "state": self._vad_state, "sr": np.array([16000], dtype=np.int64)},
            )
            self._vad_context = np.concatenate([self._vad_context, chunk[np.newaxis, :]], axis=1)[:, -64:]
            max_prob = max(max_prob, out[0][0])
        # Throttled telemetry: per-chunk logging would drown the gateway.
        if self._vad_calls % 200 == 0:
            level = np.sqrt(np.mean(audio_float32**2))
            logger.info(f"VAD calls={self._vad_calls} max_prob={max_prob:.4f} level={level:.6f} (threshold={self.vad_threshold})")
        return max_prob > self.vad_threshold

    def _ww_vad_speech(self, audio_int16: np.ndarray) -> bool:
        """Silero speech-probability for the wake path. Non-speech transients
        (hamster cage clicks, thuds, rustle) historically scored 0.6-0.9 on
        this TTS-trained head while being NOT speech at all; gating the model
        behind a real VAD removes that entire false-positive class."""
        # NO extra gain here: a 32x boost hard-clips loud speech into a
        # square wave and Silero's probability collapses to <0.25 even on
        # real commands (measured: rms 3463 clip -> max_prob 0.24; without
        # gain -> 1.0). Natural [-1,1] scaling keeps the VAD honest.
        # This feeder is NOT called for every chunk of wall-clock audio
        # (suppressed windows / dialogue mode skip whole stretches), so any
        # gap >200ms means the LSTM state no longer matches the stream —
        # measured effect: probabilities stuck at 0.00 for EVERYTHING.
        # Reset the recurrent state on gap; Silero re-warms within ~5 frames.
        now_t = time.time()
        if now_t - getattr(self, "_wwv_last_feed", 0.0) > 0.2:
            self._wwv_buffer = np.array([], dtype=np.float32)
            self._wwv_state = np.zeros((2, 1, 128), dtype=np.float32)
            self._wwv_context = np.zeros((1, 64), dtype=np.float32)
        self._wwv_last_feed = now_t
        f = audio_int16.astype(np.float32) / 32768.0
        self._wwv_buffer = np.concatenate((self._wwv_buffer, f))
        max_prob = 0.0
        while len(self._wwv_buffer) >= 512:
            chunk = self._wwv_buffer[:512]
            self._wwv_buffer = self._wwv_buffer[512:]
            full_input = np.concatenate(
                [self._wwv_context, chunk[np.newaxis, :]], axis=1
            )
            out, self._wwv_state = self.vad_session.run(
                None,
                {"input": full_input, "state": self._wwv_state,
                 "sr": np.array([16000], dtype=np.int64)},
            )
            self._wwv_context = np.concatenate(
                [self._wwv_context, chunk[np.newaxis, :]], axis=1
            )[:, -64:]
            max_prob = max(max_prob, out[0][0])
        self._wwv_calls = getattr(self, "_wwv_calls", 0) + 1
        if self._wwv_calls % 100 == 0:
            lvl = int(np.max(np.abs(audio_int16)))
            logger.info(
                f"[ww-vad] probe #{self._wwv_calls}: "
                f"prob={max_prob:.2f} peak={lvl} -> {'PASS' if max_prob > 0.5 else 'gate'}"
            )
        return max_prob > 0.5

    def check_wakeword(self, audio_int16: np.ndarray, threshold: float = 0.4, stream: str = "", vad_ok: bool | None = None) -> bool:
        """Wake-word verdict for one RAW int16 chunk.

        Params: `threshold` = per-stream sensitivity (distant microphones
        need tuning), `stream` = label used in logs only, `vad_ok` =
        caller's _ww_vad_speech verdict computed BEFORE any AGC — False
        short-circuits (non-speech transients are the dominant false-
        positive source), None keeps the legacy self-gating behaviour.
        Returns True when the best openWakeWord score beats `threshold`;
        the raw score is always mirrored to self.last_score, which
        camera_client's debounce/fire logic reads.
        """
        # NOTE: the caller should run _ww_vad_speech on the RAW chunk BEFORE
        # any AGC normalization and pass the verdict here. Per-chunk peak
        # normalization flattens amplitude dynamics and Silero goes blind on
        # the normalized signal (measured: raw feed -> 69 speech chunks;
        # per-chunk AGC -> 0). vad_ok=None keeps legacy self-gating behavior.
        if vad_ok is False:
            self.last_score = 0.0
            return False
        peak = int(np.max(np.abs(audio_int16)))
        if self._ww_calls % 500 == 0:
            rms = np.sqrt(np.mean(audio_int16.astype(np.float64)**2))
            logger.info(f"[{stream}] WW peek: peak={peak} rms={rms:.1f}")
        self._ww_calls += 1
        # openwakeword's melspec pipeline expects raw int16 samples
        # (its internal buffer is cast with .astype(np.int16)); feeding
        # normalized floats quantized everything to {-1,0,1} and broke
        # every model. The wake-word model was trained on int16 scale.
        prediction = self.oww_model.predict(audio_int16)
        score = float(max(prediction.values())) if prediction else 0.0
        # Expose the raw score for camera_client's debounce/fire logic. This
        # attribute was documented but never written — getattr fallback made
        # every chunk score 0.0 and the oww fire branch was unreachable.
        self.last_score = score
        # Tag scores with the camera so per-room sensitivity can be debugged
        # (kitchen's distant mic needs different treatment than corridor).
        if score > 0.4:
            logger.info(f"[{stream}] Wake word score: {score:.4f} (peak={peak})")
        return score > threshold

