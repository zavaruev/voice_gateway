"""LLM backends for the voice gateway — the "who answers" layer of main.py.

PURPOSE
    main.py transcribes the utterance and hands the text to whichever
    BaseLLMBackend the LLM_BACKEND env var selects at import. A backend
    never plays audio itself: it streams finished, speakable sentences
    into an asyncio.Queue that main.py's _hermes_player_task consumes
    (one-ahead Edge-TTS prefetch, then PCM to the satellite).

ROLE IN THE CASCADE (three-level voice control of the smart home)
    ESP32 satellite -> main.py (FastAPI :6050, audio/VAD/STT/TTS) ->
      NanobotBackend  legacy websocket assistant (nanobot service)
      HermesBackend   direct L3 call, OpenAI-compatible /v1/chat/completions
      CascadeBackend  jev-router L1 (SSE POST /route) -> L2 smolagents-worker
                      (:8092, smolagents CodeAgent + MCP tools) -> L3 Hermes
                      -> Home Assistant
    Selection happens in main.py (`LLM_BACKEND=hermes|cascade|…`); the
    default production path is CascadeBackend.

CONTRACT (identical for all three backends)
    generate_response(text, session_id, stream_name, response_queue, room=""):
      * `room` is an OPTIONAL default-area hint (the Telegram source's
        /room binding); only CascadeBackend forwards it — as the router's
        RouteRequest.room, used solely by the resolver for a bare «включи
        свет». It is deliberately NOT folded into stream_name, which keys
        the dialogue history;
      * async; returns when the reply is fully produced (main.py awaits it
        inside a try/finally that also waits for the player);
      * pushes str sentences — already TTS-safe (no markdown/tags/lists) —
        as they complete, never raw tokens;
      * terminates with EXACTLY one None sentinel; the player blocks on
        queue.get(), so missing that sentinel would hang the voice turn;
      * NEVER raises: every backend catches its own errors, logs them and
        still sends None (plus an apology sentence when nothing was
        spoken). Failure mode = short/empty reply, not a stuck microphone.
    Inputs come from main.py env: HERMES_API_URL/HERMES_API_KEY,
    ROUTER_URL, NANOBOT_WS_URL/TOKEN/SESSION_SALT. Ports 8091/8092 are
    unauthenticated by deliberate decision (home LAN only) — keep it that
    way, and never put addresses or keys in this file (repo is public).

WHY A QUEUE OF SENTENCES (not tokens)
    TTS is sentence-granular: synthesising per token would leave audible
    gaps, so each backend buffers until `_sentence_boundary()` finds a real
    end of sentence, and sanitizes with `_speakable()` (emotion tags are
    stripped here for Cascade, or REQUIRED first for Hermes — see the
    per-class docstrings). The first sentence played downstream cancels
    the 90 s turn watchdog, which is why CascadeBackend also manages
    "ack" phrases for the long L2 turns.
"""

import asyncio
import json
import os
import re
import time
import logging
from dataclasses import dataclass
import aiohttp
from abc import ABC, abstractmethod

from sentence_split import _EMOTION_TAG, sentence_boundary as _sentence_boundary

logger = logging.getLogger("backends")


@dataclass
class CallAction:
    """A SIP action the gateway must execute (router `call_action`)."""

    action: str
    ext: str = ""
    room: str = ""


@dataclass
class CallRequest:
    """A voice-requested SIP call between two house lines (router `call`)."""

    from_ext: str
    to_ext: str
    from_room: str = ""
    to_room: str = ""
    duration_s: int = 120


@dataclass
class LinkItem:
    """A media link to deliver elsewhere (the satellite cannot play video)."""

    url: str
    title: str = ""


@dataclass
class PreviewImage:
    """A JPEG the satellite screen should show (router `image` event).

    It travels through the same response queue as spoken sentences; the
    gateway's player recognises it and sends the MCP preview command.
    """

    data: str
    mime: str = "image/jpeg"
    caption: str = ""

# Wire timeouts (13.12.2026 wave 2.2). CascadeBackend always had them
# (total=300/sock_read=60); Hermes POST had NONE — a trickling endpoint
# held the turn forever — and Nanobot's per-message 45 s wait reset on
# every trickle, so its total was unbounded. Every backend now bounds
# BOTH the silent gap and the whole call.
_HERMES_TOTAL_S = 120.0
_HERMES_SOCK_READ_S = 60.0
_NANOBOT_TOTAL_S = 180.0

# Backstop budget for callers that await generate_response: the backend's
# own total (Cascade 300 s) plus a grace margin for drain/flush. Callers
# wrap the await in wait_for(call_budget(backend)) so even a backend bug
# cannot wedge a voice turn (and its _processing_utterance flag) forever.
BACKEND_CALL_TIMEOUT_DEFAULT_S = 300.0
_BACKEND_CALL_MARGIN_S = 30.0


def call_budget(backend, margin: float = _BACKEND_CALL_MARGIN_S) -> float:
    """Outer wait_for bound for one generate_response call."""
    return float(getattr(backend, "total_timeout", BACKEND_CALL_TIMEOUT_DEFAULT_S)) + margin

class BaseLLMBackend(ABC):
    """Backend interface — see the module header for the full contract
    (sentences into the queue, exactly one None sentinel, never raise)."""

    @abstractmethod
    async def generate_response(self, text: str, session_id: str, stream_name: str,
                                response_queue: asyncio.Queue, room: str = "", persona: str = "",
                                honorific: str = ""):
        """
        Generates a response for the given text and pushes sentences into response_queue.
        Should put None into response_queue when finished.
        `room` = default-area hint for the cascade router ("" = none); the
        legacy backends accept and ignore it.
        """
        pass

class NanobotBackend(BaseLLMBackend):
    """Legacy path: the nanobot assistant over WebSocket.

    Used when LLM_BACKEND is neither "hermes" nor "cascade". The reply
    arrives as JSON events on the socket; sentences are assembled locally
    (see the nested flush()) and pushed to the queue. Failure mode: any
    socket/parse error logs and ends the stream with None, so main.py
    falls back to its own handling instead of hanging.
    """

    def __init__(self, url: str, token: str, salt: str):
        """Store the WS endpoint and credentials; `url` keeps no trailing slash."""
        self.url = url.rstrip("/")
        self.token = token
        self.salt = salt

    async def generate_response(self, text: str, session_id: str, stream_name: str,
                                response_queue: asyncio.Queue, room: str = "", persona: str = "",
                                honorific: str = ""):
        """Connect, send the utterance as one message event, then stream
        reply sentences into `response_queue`.

        Events `done`/`error`/`final`/`stream_end` end the read loop;
        text deltas are appended to a buffer and flushed on sentence
        boundaries (or 400+ chars of runaway text). Always terminates
        with None — in `finally` for the clean path and again in the
        outer `except` for connection errors.
        """
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=_NANOBOT_TOTAL_S, sock_connect=10
                )
            ) as session:
                async with session.ws_connect(
                    f"{self.url}?token={self.token}&chat_id={session_id}"
                ) as ws:
                    await ws.send_json({
                        "type": "message",
                        "chat_id": session_id,
                        "content": text,
                        "user_id": "camera",
                        "user_name": stream_name,
                        "voice_reply": True,
                    })
                    
                    _n_sent = 0
                    buf = ""
                    spoke_any = False

                    def speakable(s: str) -> str:
                        # Strip short lowercase tags ([ok], [thinking]…)
                        # and collapse whitespace — unlike HermesBackend
                        # this legacy path has no emotion-tag gate.
                        s = re.sub(r"\[[a-z]{2,30}\]", "", s)
                        return re.sub(r"\s+", " ", s).strip()

                    def flush(final: bool) -> None:
                        # `holder` preserves a tag that is still being
                        # streamed ("<ta" at end of buffer) so a half
                        # tag is never spoken; on final flush everything
                        # left is forced out. `spoke_any`/`_n_sent` are
                        # write-only counters kept from the original
                        # implementation (nothing reads them today).
                        nonlocal buf, spoke_any, _n_sent
                        m = re.search(r"\[thinking\]", buf)
                        if m and not re.search(r"\[/thinking\]", buf[m.start():]):
                            # Unterminated [thinking] block: hold it back.
                            part, holder = (buf[:m.start()], buf[m.start:]) if not final else (buf, "")
                        else:
                            # Same for any other unclosed "[" opener.
                            idx = buf.rfind("[")
                            if idx != -1 and not re.search(r"\]", buf[idx:]):
                                part, holder = buf[:idx], buf[idx:]
                            else:
                                part, holder = buf, ""
                        
                        # Drop completed thinking blocks — internal
                        # monologue must never reach TTS.
                        while True:
                            mm = re.search(r"\[thinking\](.*?)\[/thinking\]", part, flags=re.S)
                            if not mm: break
                            part = part[:mm.start()] + part[mm.end():]
                        
                        # Cut at the LAST sentence end: everything up to
                        # it is speakable now, the remainder stays in buf
                        # (possibly mid-word) until more deltas arrive.
                        mm = re.search(r"^(.*[.!?…])([^.!?…]*)$", part, flags=re.S)
                        if mm:
                            done = [mm.group(1)] if mm.group(1).strip() else []
                            tail = mm.group(2)
                        else:
                            done, tail = [], part
                        
                        if final and tail.strip():
                            # End of stream: a trailing fragment without
                            # punctuation is still worth speaking.
                            done.append(tail)
                            tail = ""
                        
                        for s in done:
                            s2 = speakable(s)
                            if s2:
                                spoke_any = True
                                _n_sent += 1
                                response_queue.put_nowait(s2)
                        buf = (tail + " " + holder).strip()

                    _deadline = time.monotonic() + _NANOBOT_TOTAL_S
                    try:
                        while True:
                            if time.monotonic() > _deadline:
                                # The 45 s per-message wait below resets on
                                # every trickle byte; this total bound is
                                # what actually ends a loitering stream.
                                logger.warning(
                                    "Nanobot total deadline %.0fs exceeded; ending stream",
                                    _NANOBOT_TOTAL_S,
                                )
                                break
                            # 45 s of socket silence ends the loop: a dead
                            # assistant must not hold the voice turn open.
                            msg = await asyncio.wait_for(ws.receive(), timeout=45.0)
                            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            data = json.loads(msg.data)
                            ev = data.get("event")
                            if ev in ("done", "error", "final"):
                                break
                            if ev == "stream_end":
                                break
                            delta = None
                            # Skip STT/listen/reasoning events: only the
                            # assistant's own reply text may reach TTS.
                            if "text" in data and data.get("type") not in ("stt", "listen") and ev not in ("reasoning_delta", "thinking", "ready"):
                                delta = str(data["text"])
                            elif "parts" in data:
                                delta = str(data["parts"])
                            if delta:
                                buf += delta
                                if re.search(r"[.!?…](\s|$)", buf) or "\n" in buf or len(buf) > 400:
                                    flush(final=False)
                    finally:
                        # ALWAYS drain the buffer and hand over the None
                        # sentinel — the player task waits on it.
                        flush(final=True)
                        await response_queue.put(None)
        except Exception as e:
            logger.error(f"Nanobot error: {e}")
            await response_queue.put(None)


# Fail-open: if the model never emits a tag (prompt not enforcing it),
# don't buffer the whole reply in silence — start streaming as-is after
# this many seconds. Bounded prefix loss beats minutes of dead air
# (which would also trip the 30 s watchdog and nuke the whole reply).
_TAG_WAIT_S = 12.0

# Max chars of pre-tag sentences held back while waiting for the tag.
# Overflow is released (spoken) rather than dropped — silence is worse
# than a leaked fragment.
_HELD_MAX_CHARS = 500

# Emotion -> playback speed. XTTS v2 synthesises slower speech for a
# dejected/angry delivery; 0.9 is the only pairing the user approved
# (10.11.2026). Everything else stays at 1.0 — a value with no user
# verdict behind it must not change how the house sounds.
EMOTION_SPEED = {"sad": 0.9, "angry": 0.9}


class TTSentence(str):
    """A speakable sentence carrying its playback speed.

    Is-a str on purpose: every consumer downstream (players, follow-up
    question detection, history) already handles plain strings, and a
    subclass keeps them working unchanged. `.speed` is read by the TTS
    callers via getattr(sent, "speed", 1.0), so plain str queue items
    (acks, apologies) stay neutral without any branch.
    """

    speed: float = 1.0

    def __new__(cls, text: str, speed: float = 1.0):
        obj = super().__new__(cls, text)
        obj.speed = float(speed)
        return obj


def _speed_for(emotion: str | None) -> float:
    """Playback speed for an emotion tag (''/None/unknown -> 1.0)."""
    if not emotion:
        return 1.0
    return EMOTION_SPEED.get(str(emotion).lower(), 1.0)


def _with_speed(text: str, speed: float) -> str:
    """TTSentence when the speed is non-neutral, the plain str otherwise.

    The common case stays bit-identical (a bare str in the queue); only
    sad/angry sentences carry the subclass — and the TTS payload gains
    its `speed` key only from those, keeping the edge_tts fallback
    payloads unchanged.
    """
    return TTSentence(text, speed) if speed != 1.0 else text


class HermesBackend(BaseLLMBackend):
    """Direct L3 call: OpenAI-compatible /v1/chat/completions with SSE.

    This endpoint offers NO tools, so the embedded system prompt forces a
    leading emotion tag (the TTS gate downstream keys on it) and forbids
    verbalised tool-talk. Reused by CascadeBackend._speakable for its own
    sanitizing — keep the two in sync.
    """

    def __init__(self, url: str, api_key: str = "", model: str = ""):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def _model_name(self) -> str:
        """Payload model: constructor > HERMES_MODEL env > historical default.

        The default keeps production byte-identical when nobody sets a
        model; a generic OpenAI-compatible deployment sets LLM_MODEL /
        HERMES_MODEL instead of editing code."""
        return self.model or os.getenv("HERMES_MODEL", "") or "omniroute/oc/hy3-free"

    @staticmethod
    def _speakable(s: str) -> str:
        """TTS-safe: drop short lowercase tags ([ok], [thinking] leftovers)
        and collapse whitespace. Does NOT touch emotion tags — the caller
        decides whether they are kept (Hermes gates on them, Cascade does
        not receive them from the router)."""
        s = re.sub(r"\[[a-z]{2,30}\]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    async def generate_response(self, text: str, session_id: str, stream_name: str,
                                response_queue: asyncio.Queue, room: str = "", persona: str = "",
                                honorific: str = ""):
        """POST the utterance, parse the SSE delta stream, push sentences.

        Buffering rules: [thinking] blocks and unclosed tags are held back,
        pre-tag sentences are held (not spoken, not dropped) until the
        emotion tag appears or _TAG_WAIT_S/_HELD_MAX_CHARS is hit, and
        complete sentences are pushed as they form. Always ends with one
        None (even on HTTP errors or exceptions — see the outer except).
        """
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            headers["Accept"] = "text/event-stream"
            headers["X-Source"] = "voice_gateway"
            headers["X-Device-MAC"] = session_id
            headers["X-Stream-Name"] = stream_name
            # Hermes API Server: OpenAI-compatible /v1/chat/completions (streaming)
            # System prompt: force a leading emotion tag (the TTS gate keys
            # on it) and forbid verbalized tool-talk — this endpoint offers
            # no tools, so "Need to execute code…" must never be spoken.
            payload = {
                "model": self._model_name(),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Ты голосовой ассистент умной колонки. Начинай КАЖДЫЙ "
                            "ответ ровно с одного тега эмоции из списка [happy] "
                            "[neutral] [surprised] [sad] [angry] — без преамбул. "
                            "Тебе недоступны никакие инструменты: никогда не "
                            "озвучивай вызовы инструментов, служебные рассуждения "
                            "и внутренний монолог, отвечай сразу по существу."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                "stream": True,
            }
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=_HERMES_TOTAL_S,
                    sock_connect=10,
                    sock_read=_HERMES_SOCK_READ_S,
                )
            ) as session:
                async with session.post(
                    f"{self.url}/v1/chat/completions", json=payload, headers=headers
                ) as resp:
                    if resp.status != 200:
                        logger.error(f"Hermes API error: {resp.status}")
                        await response_queue.put(None)
                        return

                    buf = ""
                    holder = ""
                    seen_tag = False
                    held = []  # pre-tag sentences: discarded on tag, spoken on release
                    emotion = ""  # tag the gate opened on; speeds the whole reply
                    t_start = time.monotonic()

                    def flush(final: bool) -> None:
                        # Two-phase gate: (1) hold everything until the
                        # emotion tag shows up (or the wait/cap is hit —
                        # see the branches below), (2) then stream whole
                        # sentences. Unterminated [thinking]/[tag] tails
                        # stay in `holder` so a half tag is never spoken.
                        nonlocal buf, holder, seen_tag, held, emotion
                        m = re.search(r"\[thinking\]", buf)
                        if m and not re.search(r"\[/thinking\]", buf[m.start():]):
                            part, holder = (buf[:m.start()], buf[m.start():]) if not final else (buf, "")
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
                            part = part[:mm.start()] + part[mm.end():]
                        mtag = _EMOTION_TAG.search(part)
                        if not seen_tag:
                            if mtag:
                                seen_tag = True
                                emotion = mtag.group(1)
                                held = []
                                part = part[mtag.start():]
                                # re-strip thinking blocks after cut
                                while True:
                                    mm0 = re.search(r"\[thinking\](.*?)\[/thinking\]", part, flags=re.S)
                                    if not mm0:
                                        break
                                    part = part[:mm0.start()] + part[mm0.end():]
                            elif not final and time.monotonic() - t_start <= _TAG_WAIT_S and sum(len(h) for h in held) < _HELD_MAX_CHARS:
                                # No tag yet: HOLD completed sentences (don't speak,
                                # don't discard) and keep only the tail buffered.
                                bi0 = _sentence_boundary(part)
                                if bi0 != -1:
                                    if part[:bi0].strip():
                                        held.append(part[:bi0])
                                    part = part[bi0:]
                                buf = (part + " " + holder).strip()
                                return
                            else:
                                # Release: tag wait over, held cap hit, or final
                                # flush — speak the held prefix in order, then
                                # process the rest normally. Never go silent.
                                seen_tag = True
                                if held:
                                    part = " ".join(held) + " " + part
                                    held = []
                        bi = _sentence_boundary(part)
                        if bi != -1:
                            done = [part[:bi]] if part[:bi].strip() else []
                            tail = part[bi:]
                        else:
                            done, tail = [], part
                        if final and tail.strip():
                            # Never speak a dangling "[abc" fragment cut off mid-tag.
                            tail = re.sub(r"\[[^\]]*$", "", tail).strip()
                            if tail:
                                done.append(tail)
                            tail = ""
                        for s in done:
                            s2 = HermesBackend._speakable(s)
                            if s2:
                                response_queue.put_nowait(
                                    _with_speed(s2, _speed_for(emotion))
                                )
                        buf = (tail + " " + holder).strip()

                    # OpenAI SSE framing: `data: <json>` frames until
                    # `data: [DONE]`; comment/blank lines are skipped and
                    # malformed frames are swallowed (a partial delta must
                    # not abort an otherwise good reply).
                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                            continue
                        if delta:
                            buf += delta
                            if re.search(r"[.!?…](\s|$)", buf) or "\n" in buf or len(buf) > 400:
                                flush(final=False)
                    flush(final=True)
                    await response_queue.put(None)
        except Exception as e:
            # Contract: never raise — the player task blocks on the queue,
            # so the sentinel must be delivered even on a dead connection.
            logger.error(f"Hermes error: {e}")
            await response_queue.put(None)


class CascadeBackend(BaseLLMBackend):
    """Routes text through jev-router (SSE POST /route).

    Contract-compatible with HermesBackend but without the emotion-tag gate:
    router output is already curated, so we only strip tags and manage the
    *ack* timing the manifest requires for long L2 turns:

      * route complex_logic/expert -> immediate ack «Секунду, занимаюсь…»
        (Level-2 CodeAgent takes 48-120 s; silence would trip the 90 s
        watchdog and cut the reply);
      * route chat/easy            -> 3 s ack timer; cancelled as soon as
        the first real sentence arrives (fast paths never hear the ack);
      * progress events from L2    -> spoken as short sentences (worker
        emits them at most every 20 s), replacing watchdog-driven apologies;
      * error with no CONTENT yet -> immediate apology sentence instead of
        dead air. Progress heartbeats do NOT count as content: measured
        12.11.2026, a 120 s worker timeout after eight «Анализирую запрос…»
        heartbeats left the room silent, because the heartbeats had flipped
        the same `spoken` flag that suppresses the apology (`if not spoken`)
        — the user heard eight progress phrases and then nothing. The ack
        already got this right («ack alone is not content»); progress gets
        the same treatment now.

    The first played audio cancels the gateway watchdog downstream
    (_hermes_player_task.play), so one ack keeps the whole turn alive.

    Same queue contract as the others: sentences only, exactly one None at
    the end (see the `finally`), and errors degrade to an apology sentence
    instead of silence — main.py would otherwise wait out the 90 s
    watchdog and speak its own generic apology.
    """

    ACK_COMPLEX = "Секунду, занимаюсь…"
    ACK_THINK = "Секунду, думаю…"
    # 27.11.2026: a question sent up to Hermes must be acknowledged at once.
    # The generic ACK_COMPLEX does not say the question was HEARD, and the
    # suspect route used to say nothing at all for the 13-17 s Hermes thinks.
    # put_ack() writes straight to the queue, so this never sets `content`
    # and cannot disarm the apology if the brain then fails.
    ACK_HEARD = "Вопрос услышан. Секунду, думаю."
    SORRY = "Простите, что-то пошло не так."
    # Добби's own turns (домовой эльф из «Гарри Поттера»). He speaks of himself
    # in the third person and says «домовой» instead of repeating his name —
    # the wake decoder must not hear its own address in every short reply.
    # The honorific comes from the speaker: сэр / мэм / "" when unidentified.
    DOBBI_ACK = "Домовой слушает{h}. Секунду."
    DOBBI_ACK_HEARD = "Домовой услышал{h}. Секунду думаю."
    DOBBI_SORRY = "Домовой оплошал{h}. Повторите, пожалуйста."

    @staticmethod
    def _h(honorific: str) -> str:
        return f", {honorific}" if honorific else ""

    def _ack_for(self, persona: str, honorific: str = "") -> str:
        if persona == "dobbi":
            return self.DOBBI_ACK.format(h=self._h(honorific))
        return self.ACK_COMPLEX

    def _ack_for_question(self, persona: str, honorific: str = "") -> str:
        """Immediate acknowledgement for a question going up to Hermes."""
        if persona == "dobbi":
            return self.DOBBI_ACK_HEARD.format(h=self._h(honorific))
        return self.ACK_HEARD

    def _think_for(self, persona: str, honorific: str = "") -> str:
        if persona == "dobbi":
            return self.DOBBI_ACK.format(h=self._h(honorific))
        return self.ACK_THINK

    def _sorry_for(self, persona: str, honorific: str = "") -> str:
        if persona == "dobbi":
            return self.DOBBI_SORRY.format(h=self._h(honorific))
        return self.SORRY

    def __init__(self, router_url: str, ack_delay: float = 3.0,
                 total_timeout: float = 300.0, sock_read_timeout: float = 60.0):
        """`ack_delay` = seconds before the "thinking" ack fires on easy
        routes; `total_timeout`/`sock_read_timeout` bound the SSE stream
        (an L2 turn may legitimately run ~2 min, hence the headroom)."""
        self.router_url = router_url.rstrip("/")
        self.ack_delay = ack_delay
        self.total_timeout = total_timeout
        self.sock_read_timeout = sock_read_timeout

    async def generate_response(self, text: str, session_id: str, stream_name: str,
                                response_queue: asyncio.Queue, room: str = "", persona: str = "",
                                honorific: str = ""):
        """POST /route to jev-router and translate its SSE event stream
        into queue sentences.

        Event handling: `route` picks/immediately cancels the ack phrase
        (complex/expert = instant ack, easy = 3 s delayed ack), `sentence`
        cancels the pending ack and speaks, `progress` speaks L2 heartbeat
        phrases (progress is NOT content: it must not suppress the apology),
        `error`/`exception`/empty stream produce SORRY when nothing
        CONTENT-wise was said yet, `done` breaks the loop. Returns normally
        in all cases (never raises) after pushing the None sentinel.
        """
        spoken = False   # any queue item, content OR progress: gates the ack
        content = False  # a real answer sentence: gates the apology
        ack_sent = False
        ack_task: asyncio.Task | None = None

        def put(s: str, emotion: str = "", progress: bool = False) -> None:
            # Reuses HermesBackend._speakable: router output is already
            # curated, so tags/markdown are simply stripped (no emotion
            # gate here, unlike HermesBackend). The router forwards the
            # tag it stripped as a structured `emotion` field on the
            # sentence event; sad/angry -> slower playback (speed travels
            # on the sentence itself, see TTSentence).
            nonlocal spoken, content
            s2 = HermesBackend._speakable(s)
            if s2:
                response_queue.put_nowait(_with_speed(s2, _speed_for(emotion)))
                spoken = True
                if not progress:
                    content = True

        def put_ack(phrase: str) -> None:
            # At most one ack, and never once real content is flowing —
            # fast paths must not hear "Секунду, думаю…".
            nonlocal ack_sent
            if ack_sent or spoken:
                return
            response_queue.put_nowait(phrase)
            ack_sent = True

        async def ack_later(phrase: str) -> None:
            await asyncio.sleep(self.ack_delay)
            put_ack(phrase)

        try:
            headers = {"Accept": "text/event-stream"}
            payload = {
                "text": text,
                "session_id": session_id,
                "stream_name": stream_name,
            }
            if room:
                # Default-area hint (Telegram /room): the resolver uses it
                # only when the utterance names no room itself. Omitted when
                # empty so the router's default behaviour is untouched for
                # devices and cameras.
                payload["room"] = room
            if persona:
                # Per-address persona. The chat proxy reads it and the router's
                # route_ep restyles deterministic SENTENCES (never actions).
                payload["persona"] = persona
            if honorific:
                # сэр for alexander, мэм for marina/vladislava. An unidentified
                # speaker sends "" — Добби drops the address rather than guessing.
                payload["honorific"] = honorific
            # total=300 s covers a full L2 turn (worker WORKER_TIMEOUT 120 s
            # plus L1 routing) AND the direct torrent search: the field case
            # on 27.11 took ~205 s, so the old 200 s cap cut the turn just
            # before the torrent was added. sock_read=60 s still treats a
            # dead socket as an error; silent keepalives reset that timer.
            timeout = aiohttp.ClientTimeout(
                total=self.total_timeout,
                sock_connect=5,
                sock_read=self.sock_read_timeout,
            )
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    f"{self.router_url}/route", json=payload, headers=headers
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise RuntimeError(f"router http {resp.status}: {body[:200]}")

                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            break
                        try:
                            ev = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        etype = ev.get("type")

                        if etype == "route":
                            route = ev.get("route", "")
                            logger.info(
                                f"🔀 [Cascade] route={route} conf={ev.get('confidence')} "
                                f"reason={ev.get('reason') or '-'}"
                            )
                            if route in ("complex_logic", "expert"):
                                if ack_task is not None:
                                    ack_task.cancel()
                                    ack_task = None
                                if ev.get("reason") == "download_request":
                                    # 27.11.2026: a parseable download request
                                    # answers with ONE factual sentence from
                                    # the router. A generic «услышан, думаю»
                                    # ack would be a second, misleading phrase.
                                    continue
                                # 27.11.2026: EVERY Hermes-bound question is
                                # acknowledged IMMEDIATELY — including
                                # stt_suspect, whose correction cue comes only
                                # AFTER the answer. Without this the room sits
                                # silent for the 13-17 s the brain thinks.
                                put_ack(
                                    self._ack_for_question(persona, honorific)
                                    if route == "expert"
                                    else self._ack_for(persona, honorific)
                                )
                            elif not ack_sent and not spoken and ack_task is None:
                                ack_task = asyncio.create_task(
                                    ack_later(self._think_for(persona, honorific))
                                )
                        elif etype == "sentence":
                            if ack_task is not None:
                                ack_task.cancel()
                                ack_task = None
                            if ev.get("text"):
                                put(ev["text"], ev.get("emotion") or "")
                        elif etype == "image":
                            # A camera frame for the satellite screen: same
                            # queue as the sentences, the player shows it.
                            data = str(ev.get("data") or "")
                            if data:
                                response_queue.put_nowait(PreviewImage(
                                    data=data,
                                    mime=str(ev.get("mime") or "image/jpeg"),
                                    caption=str(ev.get("caption") or ""),
                                ))
                        elif etype == "link":
                            url = str(ev.get("url") or "")
                            if url:
                                response_queue.put_nowait(LinkItem(
                                    url=url, title=str(ev.get("title") or "")))
                        elif etype == "call":
                            from_ext = str(ev.get("from_ext") or "")
                            to_ext = str(ev.get("to_ext") or "")
                            if from_ext and to_ext:
                                response_queue.put_nowait(CallRequest(
                                    from_ext=from_ext, to_ext=to_ext,
                                    from_room=str(ev.get("from_room") or ""),
                                    to_room=str(ev.get("to_room") or "")))
                        elif etype == "call_action":
                            action = str(ev.get("action") or "")
                            if action:
                                response_queue.put_nowait(CallAction(
                                    action=action,
                                    ext=str(ev.get("ext") or ""),
                                    room=str(ev.get("room") or "")))
                        elif etype == "progress":
                            if ev.get("text"):
                                # progress=True: heartbeats never count as
                                # content, so a timeout after them still
                                # speaks the apology (12.11.2026 silence).
                                put(ev["text"], progress=True)
                        elif etype == "error":
                            logger.error(
                                f"❌ [Cascade] router error: {ev.get('message')}"
                            )
                            # ack alone is not content: after it the watchdog is
                            # already cancelled, so silence here would be final.
                            if not content:
                                put(self._sorry_for(persona, honorific))
                        elif etype == "done":
                            logger.info(
                                f"⏱ [Cascade] done route={ev.get('route')} "
                                f"elapsed={ev.get('elapsed')}s"
                            )
                            break
        except Exception as e:
            logger.error(f"Cascade error: {e}")
            if not content:
                put(self._sorry_for(persona, honorific))
        finally:
            if ack_task is not None:
                ack_task.cancel()
            if not content:
                # Stream ended without CONTENT (progress heartbeats do not
                # count): never leave the caller in silence (watchdog would
                # apologize 90 s later; and after 8 heartbeats the user has
                # already been promised an answer — the apology must come).
                response_queue.put_nowait(self._sorry_for(persona, honorific))
            response_queue.put_nowait(None)


_OPENCODE_VOICE_PREFIX = (
    "[Голосовой ответ: говори коротко, обычным текстом без markdown, "
    "списков и служебных рассуждений]\n"
)


class OpenCodeBackend(BaseLLMBackend):
    """OpenCode server (`opencode serve`) over its v2 HTTP API.

    Flow per turn: reuse (or create) a server session keyed by the gateway
    session_id, subscribe to GET /api/event, POST the prompt to
    /api/session/{id}/prompt (async enqueue), then speak the
    session.text.delta deltas for our session as complete sentences until
    session.execution.succeeded. failed/interrupted/EOF/timeout degrade to
    the apology sentence. A 409 (session still busy from a cancelled
    previous turn) triggers one interrupt + retry.

    Same contract as every backend: sentences into the queue, exactly one
    None, never raise. The ack timer mirrors CascadeBackend's: a slow
    coding-agent turn must not leave the room silent (the played ack
    disarms the downstream watchdog)."""

    SORRY = "Простите, что-то пошло не так."
    ACK = "Секунду, думаю…"
    _TERMINAL_OK = ("session.execution.succeeded",)
    _TERMINAL_ERR = (
        "session.execution.failed",
        "session.execution.interrupted",
    )

    def __init__(self, url: str, password: str = "", model: str = "",
                 agent: str = "", ack_delay: float = 3.0,
                 total_timeout: float = 300.0, sock_read_timeout: float = 60.0):
        """`model` is 'providerID/modelID' (opencode Model.Ref); a value
        without '/' is a startup error, not a silent default."""
        self.url = url.rstrip("/")
        self.password = password
        self.agent = agent or None
        self.ack_delay = ack_delay
        self.total_timeout = total_timeout
        self.sock_read_timeout = sock_read_timeout
        self._model_ref = None
        if model:
            if "/" not in model:
                raise ValueError(
                    f"OpenCode model must be 'provider/model', got {model!r}"
                )
            provider_id, model_id = model.split("/", 1)
            self._model_ref = {"providerID": provider_id, "id": model_id}
        self._sessions: dict[str, str] = {}
        self._sessions_lock = asyncio.Lock()

    def _auth(self):
        return aiohttp.BasicAuth("opencode", self.password) if self.password else None

    async def _ensure_session(self, session, key: str, stream_name: str) -> str:
        async with self._sessions_lock:
            cached = self._sessions.get(key)
            if cached:
                return cached
            payload = {"title": f"voice:{stream_name or 'gateway'}"}
            if self._model_ref:
                payload["model"] = self._model_ref
            if self.agent:
                payload["agent"] = self.agent
            async with session.post(f"{self.url}/api/session", json=payload) as resp:
                if resp.status not in (200, 201):
                    raise RuntimeError(f"opencode create session http {resp.status}")
                data = (await resp.json()).get("data") or {}
            sid = data.get("id")
            if not sid:
                raise RuntimeError("opencode create session: no id in response")
            self._sessions[key] = sid
            return sid

    async def _interrupt(self, session, sid: str) -> None:
        try:
            async with session.post(
                f"{self.url}/api/session/{sid}/interrupt", json={}
            ) as resp:
                await resp.text()
        except Exception:
            pass

    async def _interrupt_detached(self, sid: str) -> None:
        """Best-effort interrupt from a fresh session (used after the turn
        task was cancelled and the original session is already closed)."""
        try:
            timeout = aiohttp.ClientTimeout(total=10, sock_connect=5)
            async with aiohttp.ClientSession(timeout=timeout, auth=self._auth()) as s:
                await self._interrupt(s, sid)
        except Exception:
            pass

    async def generate_response(self, text: str, session_id: str, stream_name: str,
                                response_queue: asyncio.Queue, room: str = "", persona: str = "",
                                honorific: str = ""):
        """One voice turn through opencode serve. `room`/`persona`/
        `honorific` are accepted for contract compatibility and ignored:
        the server session itself carries the dialogue context."""
        spoken = False    # any queue item incl. ack: gates the ack
        content = False   # a real answer sentence: gates the apology
        buf = ""
        sid = None
        cancelled = False

        def put(s: str, *, is_content: bool = True) -> None:
            nonlocal spoken, content
            s2 = HermesBackend._speakable(s)
            if s2:
                response_queue.put_nowait(_with_speed(s2, _speed_for("")))
                spoken = True
                if is_content:
                    content = True

        def flush(final: bool) -> None:
            nonlocal buf
            while True:
                bi = _sentence_boundary(buf)
                if bi == -1:
                    break
                done, buf = buf[:bi], buf[bi:]
                put(done)
            if final:
                tail = re.sub(r"\[[^\]]*$", "", buf).strip()
                buf = ""
                if tail:
                    put(tail)

        async def ack_later() -> None:
            await asyncio.sleep(self.ack_delay)
            if not spoken:
                put(self.ACK, is_content=False)

        internal: asyncio.Queue = asyncio.Queue()
        consumer = None
        ack_task = None
        turn_error = None
        timeout = aiohttp.ClientTimeout(
            total=self.total_timeout, sock_connect=10,
            sock_read=self.sock_read_timeout,
        )
        try:
            async with aiohttp.ClientSession(timeout=timeout, auth=self._auth()) as session:
                try:
                    sid = await self._ensure_session(session, session_id, stream_name)
                    async with session.get(
                        f"{self.url}/api/event",
                        headers={"Accept": "text/event-stream"},
                    ) as sse:
                        if sse.status != 200:
                            raise RuntimeError(f"opencode event stream http {sse.status}")

                        async def consume() -> None:
                            try:
                                async for raw in sse.content:
                                    line = raw.decode("utf-8", errors="replace").strip()
                                    if not line.startswith("data:"):
                                        continue
                                    payload = line[len("data:"):].strip()
                                    if not payload or payload == "[DONE]":
                                        continue
                                    try:
                                        obj = json.loads(payload)
                                    except (json.JSONDecodeError, TypeError):
                                        continue
                                    if not isinstance(obj, dict):
                                        continue
                                    # Real wire shape (live-verified): the frame
                                    # IS the event {"id","type","data":{...}}.
                                    # Tolerate the wrapped {"data":{...}} form too.
                                    ev = obj
                                    inner = obj.get("data")
                                    if (
                                        isinstance(inner, dict)
                                        and "type" in inner
                                        and isinstance(inner.get("data"), dict)
                                    ):
                                        ev = inner
                                    etype = ev.get("type", "")
                                    edata = ev.get("data") or {}
                                    if not isinstance(edata, dict):
                                        continue
                                    if edata.get("sessionID") != sid:
                                        continue
                                    await internal.put((etype, edata))
                                    if etype in self._TERMINAL_OK or etype in self._TERMINAL_ERR:
                                        return
                            except Exception as e:
                                await internal.put(("__error__", {"error": str(e)}))
                            finally:
                                await internal.put(("__eof__", {}))

                        consumer = asyncio.create_task(consume())
                        ack_task = asyncio.create_task(ack_later())
                        prompt_payload = {"text": _OPENCODE_VOICE_PREFIX + text}
                        for attempt in range(2):
                            async with session.post(
                                f"{self.url}/api/session/{sid}/prompt",
                                json=prompt_payload,
                            ) as resp:
                                if resp.status == 409 and attempt == 0:
                                    await resp.text()
                                    await self._interrupt(session, sid)
                                    continue
                                if resp.status not in (200, 201):
                                    raise RuntimeError(f"opencode prompt http {resp.status}")
                                await resp.json()
                                break
                        deadline = time.monotonic() + self.total_timeout
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                turn_error = "timeout"
                                break
                            try:
                                etype, edata = await asyncio.wait_for(
                                    internal.get(), timeout=remaining
                                )
                            except asyncio.TimeoutError:
                                turn_error = "timeout"
                                break
                            if etype == "session.text.delta":
                                buf += edata.get("delta", "")
                                flush(final=False)
                            elif etype in self._TERMINAL_OK:
                                break
                            elif etype in self._TERMINAL_ERR or etype in ("__error__", "__eof__"):
                                turn_error = etype
                                break
                except asyncio.CancelledError:
                    cancelled = True
                    raise
                except Exception as e:
                    turn_error = str(e)
                if turn_error and sid:
                    logger.error(f"OpenCode turn failed ({turn_error}); interrupting")
                    await self._interrupt(session, sid)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as e:
            logger.error(f"OpenCode error: {e}")
            turn_error = str(e)
        finally:
            if consumer is not None:
                consumer.cancel()
            if ack_task is not None:
                ack_task.cancel()
            if cancelled and sid:
                asyncio.create_task(self._interrupt_detached(sid))
            flush(final=True)
            if not content:
                put(self.SORRY)
            response_queue.put_nowait(None)
