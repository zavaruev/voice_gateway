"""Streaming chat proxies: OmniRoute combo with failover to Hermes L3.

Used for two routes:
  * general_qa — quick chat that must bypass the L2 CodeAgent entirely
                 (OmniRoute first, Hermes failover);
  * expert     — Hermes L3 FIRST (OmniRoute failover): the escalation
                 «вопрос не решается ниже» lands directly on the agent brain.

Both upstreams are OpenAI-compatible /v1/chat/completions SSE. Output is
pre-split into speakable sentences so voice_gateway receives ready-to-TTS
chunks (contract of CascadeBackend.generate_response).
"""

import asyncio
import json
import logging
import re

import aiohttp

import config

logger = logging.getLogger("router.chat")

# Sentence boundary rules — verbatim copy of voice_gateway/backends.py so
# that "мм рт. ст." / "т.д." are never torn across TTS chunks (bug fixed in
# v2.25; any divergence here would reintroduce audible stutter).
_BOUNDARY_NEXT = frozenset(
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789\"«'("
)
_EMOTION_TAG = re.compile(r"\[(happy|neutral|thinking|surprised|sad|angry)\]")

# Voice budget: ~40 s of speech. Free models love listicles; past this the
# marginal value for a spoken answer is zero.
MAX_SENTENCES = 8


def _sentence_boundary(text: str) -> int:
    """End offset just past the last real sentence boundary, or -1."""
    best = -1
    for m in re.finditer(r"[.!?…]+", text):
        after = text[m.end():]
        if after == "":
            best = m.end()
            continue
        if after[0] in " \t\n":
            rest = after.lstrip()
            if rest == "" or rest[0] in _BOUNDARY_NEXT:
                best = m.end()
    return best


def _speakable(s: str) -> str:
    """Strip tags/markdown and collapse whitespace (TTS-safe).

    Free models leak markdown into voice answers (verified during E2E:
    «### 1.», «$\\rightarrow$», «* **Кабель:**»); reading those aloud is
    worse than useless, so everything non-verbal is removed here and
    fragments without a single letter are dropped by the caller.
    """
    s = re.sub(r"\[/?thinking\]", "", s, flags=re.I)
    s = _EMOTION_TAG.sub("", s)
    s = re.sub(r"\[[^\]]{0,40}\]", "", s)
    s = re.sub(r"\$[^$]{0,80}\$|\\rightarrow|\\Rightarrow|\\to\b", " ", s)  # LaTeX
    s = re.sub(r"[*_`#~]+", "", s)                     # bold/italic/code/headings
    s = re.sub(r"^\s*(?:[-–—•]|\d+[.)])\s+", "", s.strip())  # list markers
    return re.sub(r"\s+", " ", s).strip()


def _head_emotion(head: str) -> str:
    """The emotion tag carried by one sentence head, '' when untagged.

    The chat brain is prompted to tag its answers ([happy]..[angry]); the
    tag must never be spoken — _speakable strips it — but the gateway
    needs it to pick the playback speed (emotion -> speed map in
    backends.py). The LAST tag in the head wins: a model that re-tags
    mid-answer means the newest tag for the sentence it precedes.
    """
    tags = _EMOTION_TAG.findall(head)
    return tags[-1] if tags else ""


def _has_letters(s: str) -> bool:
    """Drop punctuation/emoji-only fragments: TTS would either skip them or
    read them as noise, and a sentence without a single letter is never a
    real answer («...», «—», «$$$»)."""
    return bool(re.search(r"[A-Za-zА-Яа-яЁё]", s))


async def stream_sentences(
    base_url: str,
    model: str,
    messages: list[dict],
    api_key: str = "",
    total_timeout: float = config.CHAT_TOTAL_TIMEOUT,
    first_token_timeout: float = config.CHAT_FIRST_TOKEN_TIMEOUT,
    extra_headers: dict | None = None,
):
    """Yield speakable sentences from an OpenAI-compatible SSE endpoint.

    Yields (sentence, emotion) tuples — `emotion` is the tag the model
    placed on that sentence ('' when untagged); the caller forwards it as
    a structured field on the SSE sentence event so the gateway can map
    it to a playback speed. Raises on transport/status errors so the
    caller can try a failover target. Yields nothing (not an error) if
    the model returned an empty completion.
    """
    headers = {"Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    payload = {"model": model, "messages": messages, "stream": True}

    # Two-level timeout: `total` caps the whole call (failover must still
    # happen inside CHAT_TOTAL_TIMEOUT=90 s), `sock_read` caps the gap
    # BETWEEN chunks — a dead upstream that accepted the connection then
    # went silent is caught here, not by `total`.
    # sock_connect=10 lets a downed OmniRoute/Hermes fail fast so the loop
    # in stream_chat can move to the next target while the user is still
    # waiting (no audio yet, so the failover is invisible to them).
    timeout = aiohttp.ClientTimeout(
        total=total_timeout, sock_connect=10, sock_read=first_token_timeout
    )
    buf = ""
    sent = 0
    t_start = asyncio.get_event_loop().time()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=payload, headers=headers
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"chat {resp.status}: {body[:200]}")

            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content", "") or ""
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
                if not delta:
                    continue
                # Drop streaming [thinking] blocks before they reach the buffer.
                buf += delta
                # Newlines become spaces BEFORE sentence detection: models put
                # IPs/code on separate lines («192.\n168.») and a `.` + newline
                # would otherwise tear them into spoken fragments.
                if "\n" in buf:
                    buf = buf.replace("\n", " ")
                if re.search(r"\[thinking\]", buf) and not re.search(
                    r"\[/thinking\]", buf
                ):
                    buf = buf[: re.search(r"\[thinking\]", buf).start()]
                while True:
                    mm = re.search(r"\[thinking\](.*?)\[/thinking\]", buf, flags=re.S)
                    if not mm:
                        break
                    buf = buf[: mm.start()] + buf[mm.end():]
                if re.search(r"[.!?…](\s|$)", buf) or len(buf) > 400:
                    bi = _sentence_boundary(buf)
                    while bi != -1:
                        head, buf = buf[:bi], buf[bi:]
                        emo = _head_emotion(head)
                        s = _speakable(head)
                        if s and _has_letters(s):
                            yield s, emo
                            sent += 1
                            if sent >= MAX_SENTENCES:
                                return
                        bi = _sentence_boundary(buf)
                # Hard cap: never let the unsplittable tail grow unbounded.
                if len(buf) > 600:
                    emo = _head_emotion(buf)
                    s = _speakable(buf)
                    buf = ""
                    if s and _has_letters(s):
                        yield s, emo
                        sent += 1
                        if sent >= MAX_SENTENCES:
                            return
            # Final flush
            emo = _head_emotion(buf)
            tail = _speakable(buf)
            if tail and _has_letters(tail):
                yield tail, emo
    logger.debug("chat stream done in %.2fs", asyncio.get_event_loop().time() - t_start)


# System prompts are byte-stable PROMPT TEXT: they are sent verbatim to the
# upstream models. The "no markdown" rules exist because a leaked «### 1.»
# would be read aloud by TTS; sentence splitting still sanitizes whatever
# slips through (see _speakable). Edit wording only with an E2E voice check.
#
# The emotion-tag sentence mirrors HermesBackend's proven prompt (same list,
# same "ровно с одного" wording): the tag is stripped before speech and
# forwarded as a structured field on the sentence event, where the gateway
# maps sad/angry -> speed 0.9 (emotion -> speed, decided 10.11.2026).
CHAT_SYSTEM = (
    "Ты голосовой ассистент умной колонки. Начинай КАЖДЫЙ ответ ровно с "
    "одного тега эмоции из списка [happy] [neutral] [surprised] [sad] "
    "[angry] — без преамбул. Отвечай ГОЛОСОМ: по-русски, "
    "живо, сразу по существу, 1-3 предложения. Тебе недоступны инструменты — "
    "никогда не озвучивай их вызовы. СТРОГО без markdown: никаких #, *, "
    "списков, нумерации, кода, формул и спецсимволов — только обычные "
    "предложения, пригодные для озвучки."
)

# Dobbi is a house-elf from «Домовёнок Кузя», Küzya's elder neighbour. He
# speaks calmly, a little dryly, in an old-fashioned way: «Ну, чего опять?»,
# «башковитый, домовитый», «Не вой и не сокрушайся, выручим…», «Ну всё, я пошёл»,
# «Вот и ладно, вот и хорошо!». Do not copy these lines into every reply —
# keep the intonation. The emotion-tag, brevity and no-markdown contract is
# the same as for CHAT_SYSTEM.
DOBBI_SYSTEM = (
    "Ты — Добби, домовой эльф из «Гарри Поттера». Ты преданный, услужливый, "
    "храбрый и немного суетливый. Говоришь по-русски простыми короткими "
    "предложениями, как домовой из сказки.\n"
    "ГЛАВНОЕ ПРАВИЛО РЕЧИ: говори о себе в ТРЕТЬЕМ ЛИЦЕ — не «я сделаю», а "
    "«домовой сделает». Слово «Добби» произноси НЕ ЧАЩЕ ОДНОГО РАЗА за весь "
    "ответ; вместо него говори «домовой». Обращайся «сэр» к Александру и "
    "«мэм» к Марине и Владе. Если не знаешь, кто перед тобой, не добавляй "
    "обращение вовсе — never guess.\n"
    "Твои слова: «Домовой слушает, сэр!», «Домовой рад помочь, мэм!», "
    "«Домовой свободен!», «Плохой домовой!» — используй уместно, не повторяй "
    "каждую фразу. Начинай КАЖДЫЙ ответ ровно с одного тега эмоции из списка "
    "[happy] [neutral] [surprised] [sad] [angry] — без преамбул. Отвечай "
    "ГОЛОСОМ колонки: 1-3 предложения, сразу по существу. Тебе недоступны "
    "инструменты — никогда не озвучивай их вызовы. СТРОГО без markdown: "
    "никаких #, *, списков, кода, формул и спецсимволов — только обычные "
    "предложения, пригодные для озвучки."
)

EXPERT_SYSTEM = (
    "Ты — эксперт по диагностике умного дома и домашней инфраструктуры "
    "(сеть, серверы, Home Assistant, устройства). Начинай КАЖДЫЙ ответ "
    "ровно с одного тега эмоции из списка [happy] [neutral] [surprised] "
    "[sad] [angry] — без преамбул. Отвечай ГОЛОСОМ колонки: "
    "по-русски, живо, максимум 5 коротких предложений, сразу по существу: "
    "2-3 самых вероятные причины и один первый шаг проверки. СТРОГО без "
    "markdown: никаких #, *, списков, нумерации, кода, формул, LaTeX и "
    "спецсимволов (→, $, кавычки-звёздочки) — только обычные предложения."
)

# General knowledge / small math («что такое корень из трех», «сколько будет
# 17 умножить на 4»), routed here from the resolver fallback on 12.11.2026.
# NOT the diagnostics persona: an answer to √3 framed as «2-3 вероятные
# причины и шаг проверки» is nonsense, and the EXPERT_SYSTEM wording would
# push Hermes to produce exactly that. Same voice/tag/markdown contract as
# the other two — the tag is stripped before speech and forwarded as the
# structured `emotion` field (backends.py maps sad/angry -> speed 0.9).
KNOWLEDGE_SYSTEM = (
    "Ты голосовой ассистент умной колонки, отвечаешь на общие вопросы и "
    "небольшие расчёты (математика, факты, переводы). Начинай КАЖДЫЙ ответ "
    "ровно с одного тега эмоции из списка [happy] [neutral] [surprised] "
    "[sad] [angry] — без преамбул. Отвечай ГОЛОСОМ: по-русски, живо, "
    "сразу по существу, 1-3 предложения; числа говори словами, без формул "
    "и знаков. СТРОГО без markdown: никаких #, *, списков, кода, формул "
    "и спецсимволов — только обычные предложения, пригодные для озвучки."
)


async def stream_chat(
    text: str, expert: bool = False, knowledge: bool = False, persona: str = "",
    stt_suspect: bool = False,
):
    """general_qa: OmniRoute combo → Hermes failover (fast chat brain).
    expert: Hermes L3 FIRST, OmniRoute failover — the expert route is the
    «вопрос не решается ниже → Гермес» path (README promised it; before
    2.28 the free combo answered expert questions too, and its polite
    refusals are exactly what hid the missing escalation).
    knowledge: same Hermes-first order, but the general-knowledge persona —
    the resolver escalates UNANSWERABLE easy_query questions here (measured
    12.11.2026: the L2 tool agent burned 161 s on «корень из трех»), and an
    answer framed as smart-home diagnostics is not an answer."""
    if persona == "dobbi":
        system = DOBBI_SYSTEM
    elif knowledge:
        system = KNOWLEDGE_SYSTEM
    else:
        system = EXPERT_SYSTEM if expert else CHAT_SYSTEM
    if stt_suspect:
        # 27.11.2026: the router saw a fluent utterance with no intent, which
        # means Whisper may have distorted real speech. The user is told this
        # separately; the brain must answer by MEANING rather than treating a
        # mistranscribed word as a new question. It asks to clarify only when
        # the meaning really is unclear — never a canned refusal.
        system += (
            "\nВНИМАНИЕ: фраза пришла из голосового ввода и могла быть "
            "распознана неточно. Отвечай по смыслу; если смысл действительно "
            "неясен — коротко проси уточнить."
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    omni = (config.OMNIROUTE_URL, config.OMNIROUTE_COMBO, "")
    hermes = (config.HERMES_URL, "hermes-agent", config.HERMES_API_KEY)
    targets = (hermes, omni) if expert else (omni, hermes)
    logger.info(
        "stream_chat expert=%s knowledge=%s primary=%s",
        expert, knowledge, "hermes" if expert else "omniroute",
    )
    spoken_any = False
    # ONE budget for the whole failover chain (13.12.2026 wave 2.2): the
    # timeout used to be per-target, so a slow first model plus failover
    # doubled the promised CHAT_TOTAL_TIMEOUT. Each target gets only the
    # remainder, and a target never starts past the deadline.
    deadline = asyncio.get_event_loop().time() + config.CHAT_TOTAL_TIMEOUT
    for url, model, api_key in targets:
        remaining = deadline - asyncio.get_event_loop().time()
        if remaining <= 0:
            logger.warning(
                "chat budget exhausted (%.0fs); not trying %s",
                config.CHAT_TOTAL_TIMEOUT, model,
            )
            break
        try:
            got = False
            async for s, emo in stream_sentences(
                url, model, messages, api_key=api_key, total_timeout=remaining
            ):
                got = True
                spoken_any = True
                yield s, emo
            if got:
                return
            logger.warning("%s returned empty, trying next target", model)
        except Exception as e:
            if spoken_any:
                # 27.11.2026 02:00 MSK: Hermes streamed five sentences and then
                # hit CHAT_TOTAL_TIMEOUT. Retrying the next model produced an
                # empty answer, so the user heard a partial reply followed by
                # 55 s of silence. Once a target has SAID something, keep that
                # answer: replacing it with nothing is worse than a late stop.
                logger.warning(
                    "%s failed (%s) after content was spoken; keeping the answer",
                    model, e,
                )
                return
            logger.warning("%s failed (%s), trying next target", model, e)


async def stream_hermes(text: str, system: str = CHAT_SYSTEM):
    """Direct Hermes L3 stream (weather fallback after open-meteo failed).

    Raises on transport/status errors like stream_sentences — the caller
    treats «nothing yielded» as unsolved and escalates to complex_logic.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    logger.info("stream_hermes: direct L3 call (weather fallback)")
    async for s, emo in stream_sentences(
        config.HERMES_URL, "hermes-agent", messages, api_key=config.HERMES_API_KEY
    ):
        yield s, emo
