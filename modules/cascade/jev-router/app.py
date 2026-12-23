"""jev-router — cascade level-1 semantic router (SSE /route).

PURPOSE
  This is the FAST path of the three-level voice-control cascade:
  ESP32 satellite -> main.py (root repo, port 6050: audio/VAD/STT/TTS)
    -> jev-router (L1, this service, port 8091)
    -> smolagents-worker (L2, smolagents CodeAgent on a free LLM, port 8092)
    -> Hermes (L3 expert) -> Home Assistant via MCP tools.
  L1 answers deterministic commands and queries directly (~0.1 s, no LLM);
  everything it cannot resolve with certainty is escalated to L2, which may
  in turn delegate to L3. The router never guesses a side-effect.

Pipeline per request:
  classify (Ollama embeddings + calibrated cosine)
    -> easy_action  : regex/lexicon slot resolver -> HA MCP intent call
    -> easy_query   : HA states/history/datetime  -> speakable answer
    -> general_qa   : chat proxy (OmniRoute combo -> Hermes failover)
    -> expert       : chat proxy, expert persona (Hermes-first diagnostics)
    -> complex_logic: forwarded to smolagents-worker (L2 CodeAgent)

Escalation rule: any ambiguity (resolver -> None, HA failure, low confidence)
falls through to complex_logic — never a wrong side-effect.

HTTP contract (FastAPI, uvicorn 0.0.0.0:8091, `network_mode: host`):
  POST /route    {"text": str, "session_id": str, "stream_name": str}
                 -> text/event-stream of the events below (see SSE schema)
  GET  /weather?text=... -> {"sentences": [..], "ok": bool} (open-meteo for L2)
  GET  /health   -> {"status", "classifier_warmed", "routes"}
  Port 8091 carries NO authentication: a deliberate user decision — the
  service is reachable on the home LAN only, and an auth layer would add
  latency to every voice turn without protecting anything outside the house.

SSE event schema (one JSON object per `data:` line):
  {"type":"route",   "route":str,"confidence":float,"reason":str}
  {"type":"sentence","text":str}          # speakable TTS chunk
  {"type":"progress","text":str}          # L2 progress heartbeat
  {"type":"done",    "route":str,"elapsed":float}
  {"type":"error",   "message":str}
  A `route` event may be emitted TWICE: once up front and again with
  "complex_logic" when the fast path fails — the caller (main.py) treats
  the second one as the self-healing retry signal.
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

import aiohttp
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import chat_proxy
import calc
import config
import download
import history
import lessons
import memory
import nvr
import scale
import vacuum_zones
import weather
from classifier import (
    Classifier,
    _WARMUP_ATTEMPTS,
    _WARMUP_BACKOFF_S,
    _WARMUP_MAX_S,
)
from ha_client import (
    HAClient,
    _area_phrase,
    confirm_delays,
    dedupe_device_facets,
    describe_entity,
    find_action_targets,
    find_action_targets_anywhere,
    find_entity,
    find_media_targets,
    media_fingerprint,
    media_no_movement_answer,
    ordinal_digit,
    volume_unverifiable,
    MEDIA_ACTIVE,
    MEDIA_PREFER,
    MEDIA_STATE_ANSWER,
    MEDIA_TRANSPORT,
    MEDIA_VOLUME,
)
from resolver import (
    area_of as resolver_area_of,
    RE_MEDIA_NOUN,
    STREAM_DEFAULT_AREA,
    device_hint_from,
    resolve_action,
    resolve_calc,
    resolve_nvr,
    resolve_query,
    resolve_scale,
    vacuum_preflight,
    unresolved_hint,
    action_verb_missing,
    is_question_shape,
    is_unrecognised_utterance,
    is_download_request,
    normalize_stt_verbs,
    strip_wake_words,
    knowledge_question,
    _datetime_phrase,
)
from onoff_verify import (  # noqa: E402 — shared with the worker; held identical
    ONOFF_READ_DELAYS,
    judge_onoff_entity,
    physics_agrees as _physics_agrees,  # noqa: F401 — test-facing alias (jev_router_app._physics_agrees)
    power_sensor_for as _power_sensor_for,  # noqa: F401 — test-facing alias
)

# stdout logging: uvicorn does not configure root logging by default, and the
# route decisions logged here are the main debugging surface in `docker logs`.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("router")

# HA area names (English, from the registry) -> how the house says them.
_AREA_RU = {
    "balcony": "балкон", "bathroom": "ванная", "bedroom": "спальня",
    "bedroom vlada": "спальня Влады", "big wc": "большой туалет",
    "corridor": "коридор", "entrance": "прихожая", "kitchen": "кухня",
    "living room": "гостиная", "pantry": "кладовка", "wc": "туалет",
}

# A device word with no recognisable action verb: L2 can only guess the
# direction, which is the one error this house must not make (04.10, 10.10).
_VERB_CLARIFY = "Не расслышала действие. Повторите команду, пожалуйста."
# The second address is a male character with a male Silero voice (aidar), so
# the same gateway-written clarification must agree in gender. Measured
# 25.11.2026 10:39: "Не расслышала" spoken by aidar reads as a voice/grammar
# mismatch. The default assistant sentence above is untouched.
_VERB_CLARIFY_DOBBI = "Не расслышал действие. Повторите команду, пожалуйста."

# 27.11.2026 10:15 MSK: a mangled question («так звали Пушкина» from «как
# звали Пушкина?») passed every acoustic gate, scored complex_logic/0.00, and
# burned 120 s in L2 because it had neither a question marker nor a device.
# This is spoken AFTER Hermes' answer, on purpose: the phrase below is what
# opens the camera's follow-up window («повторите, пожалуйста» is already a
# question in `_is_question_reply`), and it must open at the END of the turn.
_STT_SUSPECT_ACK = (
    "Похоже, я неверно расслышала. Если это не то — повторите, пожалуйста, "
    "правильную фразу."
)

# 28.11.2026 12:29-12:32 MSK: a browser search for «Симпсоны 3» took 2 min 24 s
# and the room heard nothing until the torrent was added. This acknowledgement
# is emitted BEFORE the tool call; the factual confirmation still waits for
# the add, so no completion is ever announced for a torrent not yet in the queue.
_DOWNLOAD_ACK = "Пытаюсь скачать."

# The gateway reads /route with sock_read=60 s. Hermes may run tools for
# minutes (a Rutracker download took 13:10->13:14 MSK on 27.11.2026), so an
# expert turn emits a SILENT keepalive before that deadline. 15 s gives four
# chances inside the gateway's window; a keepalive carries no text and is
# never spoken or remembered — it only keeps the socket honest.
EXPERT_KEEPALIVE_S = 15.0


def dobbi_style(text: str, honorific: str = "") -> str:
    """Restyle ONLY gateway-written deterministic sentences for Добби.

    25.11.2026. The action/verdict/clarification strings below are produced by
    this router BEFORE any LLM runs, so changing DOBBI_SYSTEM alone cannot touch
    them. This is a WHITELIST: an arbitrary LLM sentence (chat, knowledge, L2)
    is returned byte-for-byte unchanged. `honorific` comes from the identity of
    the speaker: alexander -> «сэр», marina/vladislava -> «мэм», unknown -> "".
    An empty honorific drops the address instead of guessing one.
    """
    if not text:
        return text
    h = f", {honorific}" if honorific else ""
    exact = {
        "Включаю.": f"Домовой включил{h}!",
        "Выключаю.": f"Домовой выключил{h}.",
        "Включила.": f"Готово{h}. Домовой справился.",
        "Выключила.": f"Готово{h}. Домовой справился.",
        "Включила": f"Готово{h}. Домовой справился.",
        "Выключила": f"Готово{h}. Домовой справился.",
        _VERB_CLARIFY: f"Домовой не расслышал действие{h}. Повторите, пожалуйста.",
        _VERB_CLARIFY_DOBBI: f"Домовой не расслышал действие{h}. Повторите, пожалуйста.",
        _STT_SUSPECT_ACK: f"Домовой неверно расслышал{h}. Повторите, пожалуйста, правильную фразу.",
        _DOWNLOAD_ACK: f"Домовой пытается скачать{h}.",
        "Простите, что-то пошло не так.": f"Домовой расстроился{h}. Повторите, пожалуйста.",
        "Не получилось: устройство не переключилось.":
            f"Домовой оплошал{h}. Устройство не переключилось.",
    }
    if text in exact:
        return exact[text]

    # «В гостиной уже включено.» -> «В гостиной уже горит, сэр. Домовой не трогал.»
    m = re.fullmatch(r"(?:(.+) )?[уУ]же (включено|выключено)\.", text)
    if m:
        prefix = f"{m.group(1)} " if m.group(1) else ""
        word = "горит" if m.group(2) == "включено" else "погашено"
        lead = "Уже" if not prefix and text.startswith("У") else "уже"
        return f"{prefix}{lead} {word}{h}. Домовой не трогал."

    if text.startswith("Частично получилось: "):
        return f"Домовой оплошал{h}. " + text[len("Частично получилось: "):]
    if text.startswith("Не получилось: "):
        return f"Домовой оплошал{h}. " + text[len("Не получилось: "):]
    return text

# Process-wide singletons: one embedder connection (Ollama) and one HA client
# (whose /api/states + area-map caches are shared by every request). Both are
# closed in `lifespan` below — creating them per request would lose the cache
# and burn a TCP handshake on every voice turn.
classifier = Classifier()
ha = HAClient()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown hook: warm the classifier and the memory collections.

    Warmup failures are deliberately non-fatal — `classify()` falls back to the
    deterministic regex action path and the escalation chain keeps the service
    useful even with Ollama or Qdrant down. On shutdown the embedder session
    and the HA session are closed so uvicorn exits without pending sockets.

    It used to be a single `await classifier.warmup()`. Ollama and Qdrant are
    containers on the same host that come up in PARALLEL with this one, so at
    boot "not listening yet" is the normal case; measured 05.10.2026, both
    restarts failed to connect and the first voice command then paid 22 s to
    warm a classifier that should have been ready. The warm-up is now started in
    the BACKGROUND so the port opens immediately, and it retries on its own
    schedule (~2 min) instead of blocking startup on a dependency that is not
    there yet.
    """
    classifier.start_warmup()
    logger.info(
        "classifier warmup: started in background (retrying up to %d attempts)",
        _WARMUP_ATTEMPTS,
    )
    mem_task = asyncio.ensure_future(memory.ensure_collections())
    mem_ok = await _retry_memory(mem_task)
    logger.info("qdrant collections: %s", "ok" if mem_ok else "FAILED (memory off)")
    # Learned rewrites live in Qdrant so they survive an image rebuild. A cold
    # or absent Qdrant is optional: the router still works with its built-ins.
    await lessons.ensure_collection()
    count = await lessons.refresh()
    logger.info("learned rules: %d active", count)
    # Hands a manually disarmed motion automation back when its room empties.
    override_task = asyncio.ensure_future(_restore_light_automations())
    # The zone map is loaded synchronously at import, so the first command is
    # already fast; the robot is queried in the background and a failure keeps
    # the last good cache. Never block the port on a sleeping vacuum.
    zone_task = asyncio.ensure_future(vacuum_zones.start_refresh())
    state = vacuum_zones.snapshot()
    logger.info("vacuum zones: %s, %d segments",
                state["source"], len(state["segments"]))
    try:
        yield
    finally:
        override_task.cancel()
        zone_task.cancel()
    await classifier.embedder.close()
    await ha.close()


async def _retry_memory(task) -> bool:
    """Qdrant has the same startup race as Ollama; give it the same patience.

    Returns whether the collections exist. Never raises: memory is optional and
    a missing Qdrant must not keep the router down.
    """
    for attempt in range(1, _WARMUP_ATTEMPTS + 1):
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=_WARMUP_MAX_S)
        except asyncio.TimeoutError:
            logger.warning("qdrant ensure attempt %d/%d timed out",
                           attempt, _WARMUP_ATTEMPTS)
        except Exception as e:
            logger.warning("qdrant ensure attempt %d/%d failed (%s)",
                           attempt, _WARMUP_ATTEMPTS, e or type(e).__name__)
            await asyncio.sleep(min(_WARMUP_BACKOFF_S * attempt, _WARMUP_MAX_S))
    return False


app = FastAPI(title="jev-router", lifespan=lifespan)


class RouteRequest(BaseModel):
    """POST /route body.

    `stream_name` is the physical satellite (kitchen/livingroom/...) — the
    resolver uses it as the default room when the utterance names none;
    `session_id` tags the memory write for L2's qdrant_search.
    `room` is an OPTIONAL default-area hint from a source whose stream_name
    is NOT a room (the Telegram source keys history on "tg:<chat_id>").
    It wins over stream_name for the resolver ONLY — the history/memory key
    stays `stream_name or session_id`, so a chat never shares its turn ring
    with a camera.
    """

    text: str
    session_id: str = ""
    stream_name: str = ""
    room: str = ""
    # Per-address persona ("dobbi" for the second wake word). The chat proxy
    # reads it AND `dobbi_style` restyles the deterministic gateway-written
    # sentences under route_ep. Deterministic ACTIONS are never changed — only
    # their wording, after the device call has already happened.
    persona: str = ""
    # Honorific for Добби: «сэр» for alexander, «мэм» for marina/vladislava,
    # empty for an unidentified speaker (the address is dropped, never guessed).
    honorific: str = ""


async def _hermes_answer_events(text: str, req):
    """Last resort for a QUESTION the lower levels could not answer.

    The standing rule (26.11.2026): whatever L1/L2 cannot answer goes UP and
    gets answered there; a downward teaching rule is desirable but secondary.
    Only question-shaped turns reach here, so a silent action never produces
    an unrequested sentence. Hermes-first with the general-knowledge persona.
    """
    logger.info("question unanswered by lower levels -> Hermes: %r", text[:80])
    yield {"type": "route", "route": "expert", "confidence": 1.0,
           "reason": "l2_no_answer"}
    async for s, emo in chat_proxy.stream_chat(
        text, expert=True, knowledge=True, persona=req.persona,
    ):
        ev = {"type": "sentence", "text": s}
        if emo:
            ev["emotion"] = emo
        yield ev


def _sse(obj: dict) -> str:
    """Serialize one SSE `data:` line.

    ensure_ascii=False keeps the Russian TTS sentences readable on the wire;
    the double newline terminates the event for the EventSource reader in
    main.py.
    """
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# --- easy_action execution --------------------------------------------------
# On/off intents only: a wrong side-effect on other domains (broadcast,
# timers, vacuum) is a different class of mistake and keeps the blind path.
_ONOFF_TOOLS = ("intent__HassTurnOn", "intent__HassTurnOff")
# Upper bound of devices one utterance may toggle: "выключи весь свет" must
# not become an unbounded fan-out of MCP calls with per-call timeouts.
_MAX_ONOFF_TARGETS = 5

# ---------------------------------------------------------------------------
# Manual light control vs. the "nobody is here, switch it off" automations.
# ---------------------------------------------------------------------------
# Reported 14.10.2026: the corridor light is driven by a motion sensor, and a
# person working at a desk does not move enough, so the sensor decides the room
# is empty and switches the light off mid-sentence. Wanted: «включи свет» leaves
# the light on AND stops the automation from fighting it; «выключи свет» turns it
# off AND re-arms the automation.
#
# The link is the DEVICE TOKEN, carried in both names: the relay
# `switch.corridor1_light_switch_relay` and the automation "Corridor1 light OFF"
# both say `corridor1`. Deliberately NOT the room and NOT a substring of the
# English word "off":
#   * by room would tie every lamp in a room to that room's automation, so
#     «включи свет» in the living room would disarm the corridor's sensor;
#   * by "off" is an English word-order guess, and this house has 14
#     automations named "<thing> OFF" of several different kinds.
# The token happens to name the entity id of "Corridor1 light ON" as `corridor1`
# while its friendly name carries no "off" at all, so the test picks the OFF one
# and leaves the ON one alone — verified live on both.
#
# Scoped to named rooms. A room with no such automation simply matches nothing
# and nothing is called, but the default is OFF rather than "every room",
# because disarming a sensor changes a home's behaviour and it was asked for in
# exactly one room.
LIGHT_AUTOMATION_ROOMS: tuple[str, ...] = tuple(
    r.strip().lower()
    for r in os.getenv("LIGHT_AUTOMATION_ROOMS", "").split(",")
    if r.strip()
)

# The token is the middle chunk of a Sonoff entity id:
#   switch.<token>_light_switch_relay
_TOKEN_RE = re.compile(r"^switch\.([a-z0-9]+?)_")


def _device_token(entity_id: str) -> str:
    m = _TOKEN_RE.match(entity_id)
    return m.group(1) if m else ""


# Automations that a manual light command disarmed, and the occupancy sensor
# that decides when the disarm may end.
#
# THE RULE, and the two reports it reconciles:
#
#   19.10.2026: «выключи свет» must not be cancelled 35 s later by the motion
#                sensor (it was, and the light came back on its own).
#   20.10.2026: a voice command must not leave the motion automation half
#                dead — after «выключи свет» the "motion -> on" half stayed
#                disarmed FOREVER and the sensor could no longer switch the
#                light on in the corridor.
#
# Both hold if the manual command is an OVERRIDE that lasts only while the
# room is occupied: the sensor's own trigger is what is being overruled, and
# the automation is handed back the moment that trigger stops being true —
# i.e. when the room empties. The sensor then works for the next person.
#
# Keyed by the device token (corridor1 / corridor2), because those are the
# rooms: the two corridor lamps share the HA area "Corridor" and are two
# different rooms with two different sensors.
_LIGHT_OVERRIDE: dict[str, dict] = {}
_LIGHT_OVERRIDE_TICK_S = 30


def _forget_light_override(token: str, automation_entity_id: str) -> None:
    """An automation that was re-armed by a command is no longer overridden."""
    rec = _LIGHT_OVERRIDE.get(token)
    if not rec:
        return
    rec.get("automations", set()).discard(automation_entity_id)
    if not rec.get("automations"):
        _LIGHT_OVERRIDE.pop(token, None)


async def _occupancy_sensor_of(automation_entity_id: str) -> str:
    """The occupancy sensor that fires this automation, if it can be found.

    The automation's trigger names a DEVICE, not an entity: the trigger's
    `entity_id` is the device registry's hex id, and this HA build has no REST
    endpoint for the entity registry (`/api/config/entity_registry/list`
    answers 404). `device_entities()` is a template function and renders over
    REST, so the device's entities are reachable — and the occupancy
    binary_sensor among them is the thing whose state says whether the room is
    empty.

    Returns "" when it cannot be resolved, and then the automation simply
    stays disarmed: a wrong sensor would restore it at the wrong moment.
    """
    states = await ha.get_states()
    cfg_id = ""
    for s in states:
        if s.get("entity_id") == automation_entity_id:
            cfg_id = str((s.get("attributes") or {}).get("id") or "")
            break
    if not cfg_id:
        return ""
    cfg = await ha.get_automation_config(cfg_id)
    if not cfg:
        return ""

    tasks = []
    for trig in cfg.get("triggers") or []:
        if str(trig.get("type") or "") not in ("occupied", "not_occupied"):
            continue
        dev = str(trig.get("device_id") or "")
        if not dev:
            continue
        tasks.append(ha.device_entities(dev))

    if not tasks:
        return ""

    results = await asyncio.gather(*tasks)

    for entities in results:
        for eid in entities:
            if (
                eid.startswith("binary_sensor.")
                and "occupancy" in eid
                and "battery" not in eid
            ):
                return eid
    return ""


async def _note_light_override(token: str, automation_entity_id: str) -> None:
    """Remember that a manual command disarmed this automation."""
    if not token:
        return
    rec = _LIGHT_OVERRIDE.get(token)
    if rec is None:
        rec = {"sensor": "", "automations": set()}
        _LIGHT_OVERRIDE[token] = rec
    rec["automations"].add(automation_entity_id)
    if not rec.get("sensor"):
        rec["sensor"] = await _occupancy_sensor_of(automation_entity_id)
    logger.info(
        "  ручное управление: %s разоружена до освобождения комнаты (датчик %s)",
        automation_entity_id, rec.get("sensor") or "не найден",
    )


async def _restore_light_automations_once() -> list[str]:
    """One pass: hand back the overrides whose room is empty.

    The whole pair goes back at once, because a half-armed pair is what broke
    the corridor: the "motion -> on" half stayed disarmed and the sensor could
    not switch the light on any more.
    """
    restored: list[str] = []
    if not _LIGHT_OVERRIDE:
        return restored
    states = await ha.get_states(force=True)
    by_id = {str(s.get("entity_id")): s for s in states}
    for token, rec in list(_LIGHT_OVERRIDE.items()):
        sensor = by_id.get(str(rec.get("sensor") or ""))
        if not sensor:
            continue
        if str(sensor.get("state", "")).lower() != "off":
            continue  # somebody is still in the room
        all_ok = True
        for eid in sorted(rec.get("automations") or ()):
            try:
                res = await ha.call_service(
                    "automation", "turn_on", {"entity_id": eid}
                )
                if not res.get("ok"):
                    # call_service never raises; a rejected restore must
                    # keep the record for the next tick, or the automation
                    # stays disarmed forever (13.12.2026 wave 1.3).
                    all_ok = False
                    logger.warning(
                        "  возврат автоматизации %s не удался: HA "
                        "отклонил вызов: %r", eid, res,
                    )
                    continue
                restored.append(eid)
            except Exception as exc:
                all_ok = False
                logger.warning(
                    "  возврат автоматизации %s не удался: %r", eid, exc
                )
        if not all_ok:
            logger.warning(
                "  автоматизации света %s НЕ возвращены полностью — "
                "запись override оставлена для следующего тика", token,
            )
            continue
        _LIGHT_OVERRIDE.pop(token, None)
        logger.info(
            "  автоматизации света %s возвращены датчику: комната пуста", token
        )
    return restored


async def _restore_light_automations() -> None:
    """The watcher: one pass every `_LIGHT_OVERRIDE_TICK_S` seconds."""
    while True:
        try:
            await asyncio.sleep(_LIGHT_OVERRIDE_TICK_S)
            await _restore_light_automations_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("возврат автоматизаций света: %r", exc)


def _scope_targets_to_room(targets: list[dict], stream_name: str) -> list[dict]:
    """Keep only the targets that belong to the ROOM the satellite stands in.

    The HA area is COARSER than the room, and that is not a detail:
    `switch.corridor1_light_switch_relay` and `switch.corridor2_light_switch_relay`
    are BOTH in area `Corridor` and are two different rooms with two different
    motion sensors. The user said so: «включи свет» from the corridor1 camera
    switches corridor1's lamp and touches corridor1's automation only, and
    corridor2 is a different room with no relation to it.

    The scope is the DEVICE TOKEN in the entity id — the same token the
    automation matching uses: `corridor1` in `camera-corridor1`, `living` in
    `livingroom`, `entrance` in `entrance1`. When the satellite's own room has
    no device among the candidates (the kitchen has no lamp at all;
    «включи свет в гостиной» said from the corridor), the area's answer stands:
    a room the user NAMED is a hard constraint and is never overridden here.
    """
    if not stream_name or not targets:
        return targets
    stream = (stream_name or "").lower()
    mine = [
        t for t in targets
        if _device_token(t.get("entity_id", "")) and
        _device_token(t.get("entity_id", "")) in stream
    ]
    return mine or targets


async def _tie_light_automation(
    areas: dict[str, str], entities: list[str], want_on: bool,
    stream_name: str = "",
) -> list[str]:
    """Disarm (on) or re-arm (off) the motion automations of these lamps.

    Never raises and never changes what is spoken: the light command's own answer
    is about the light, and a failed automation call must not turn a working
    command into an error the user has to listen to. It is logged at WARNING,
    which is the whole cost of it failing.
    """
    if not LIGHT_AUTOMATION_ROOMS or not entities:
        return []
    # Per-target scoping. Corridor1 and Corridor2 are two different rooms that
    # happen to share the HA area "Corridor", and a command issued from one
    # camera must not touch the other's sensor. The stream name carries the
    # room the user is standing in ("camera-corridor1"), so when it names a
    # known token we keep only the targets whose token matches it. A stream
    # with no known token (livingroom, kitchen, ...) keeps every target.
    if stream_name:
        ctx_tokens = {
            t for t in {_device_token(e) for e in entities}
            if t and t in stream_name.lower()
        }
        if ctx_tokens:
            entities = [e for e in entities if _device_token(e) in ctx_tokens]
    if not entities:
        return []
    wanted_areas = {
        areas.get(e, "").strip().lower()
        for e in entities
        if areas.get(e, "").strip().lower() in LIGHT_AUTOMATION_ROOMS
    }
    if not wanted_areas:
        return []
    tokens = {_device_token(e) for e in entities if _device_token(e)}
    if not tokens:
        logger.info("light automation tie: нет токена устройства в %s", entities)
        return []
    try:
        # The AUTOMATION's area must come from `get_entity_areas()`, not from
        # the state: `/api/states` carries no `area_id` in attributes, so filtering
        # on it matched nothing at all and failed in silence. Measured 14.10.2026
        # on the first live run — the light came on and every automation stayed
        # armed, with no log line to say so.
        auto_areas = await ha.get_entity_areas()
        states = await ha.get_states(force=True)
    except Exception as exc:  # the light already answered; this is secondary
        logger.warning("light automation tie: не удалось прочитать состояния: %r", exc)
        return []
    touched: list[str] = []
    seen_off: list[str] = []
    for s in states or []:
        eid = s.get("entity_id", "")
        if not eid.startswith("automation."):
            continue
        attrs = s.get("attributes") or {}
        name = str(attrs.get("friendly_name") or "")
        # Direction-aware, and this is the whole fix.
        #
        # The rule is: DISARM the automation that would UNDO the command the user
        # just gave, and leave armed the one that agrees with it. «включи свет»
        # wants the motion sensor's "light on" automation live and its "light
        # off" one disarmed; «выключи свет» is the mirror.
        #
        # The first version filtered on `"off" in name` and used
        # `want_enabled = not want_on`, so it only ever considered the OFF-named
        # automations. Measured 19.10.2026 10:32, `camera-corridor1`, after a
        # manual «выключи»:
        #
        #     10:32:31  automations ENABLED for manual control  (the two OFF ones)
        #     10:45:48  corridor1 -> off        (the command, delivered)
        #     10:46:23  corridor1 -> on         <- 35 s later, by the sensor
        #     10:47:44  corridor1 -> off
        #     10:46:23  corridor1 -> on
        #     10:48:22  corridor1 -> off
        #
        # The command worked and the light still came back, every 40-80 s. The
        # automations that turn it ON are `automation.corridor1_light_on` and
        # `automation.corridor2_light_on`, both still armed — and the old code
        # could not have found them, because it required the word "off".
        #
        # Whole-word matching, not substring: "on" is inside "motion", "corridor"
        # and "button", and this house has 14 automations.
        is_on_auto = bool(re.search(r"\bon\b", name, re.IGNORECASE))
        is_off_auto = bool(re.search(r"\boff\b", name, re.IGNORECASE))
        if not (is_on_auto or is_off_auto):
            continue
        # Direction: disarm the automation that would UNDO the command,
        # re-arm the one that agrees with it.
        opposing = (is_off_auto if want_on else is_on_auto)
        if not opposing and not is_on_auto and not is_off_auto:
            continue
        token_in_name = [t for t in tokens if t in name.lower()]
        if not token_in_name:
            continue
        # The area is authoritative and is not overruled by a name that happens to
        # contain the token. An automation with NO area is the one exception, and
        # only when the token is literally in its name: measured 14.10.2026,
        # "Corridor2 light OFF" is unassigned while its relay is in Corridor, and
        # a strict area test silently left the second corridor lamp still
        # fighting the user. Device tokens do not collide across rooms, so the
        # fallback cannot reach into another one.
        area = str(auto_areas.get(eid, "")).strip().lower()
        if not area:
            if token_in_name:
                logger.info(
                    "light automation tie: %s без Area, беру по токену %s",
                    name, sorted(tokens),
                )
            else:
                continue
        elif area not in wanted_areas:
            logger.info(
                "light automation tie: %s пропущена — Area=%r не в %s",
                name, area, sorted(wanted_areas),
            )
            continue
        seen_off.append(name)
        agrees = (is_on_auto and want_on) or (is_off_auto and not want_on)
        # want_enabled = whether the automation should be ON after this call.
        # Opposing: disarm -> off. Agreeing: re-arm -> on.
        want_enabled = agrees
        enabled = str(s.get("state", "")).lower() == "on"
        if enabled == want_enabled:
            continue  # already in the state we are asking for
        try:
            res = await ha.call_service(
                "automation",
                "turn_on" if want_enabled else "turn_off",
                {"entity_id": eid},
            )
            if not res.get("ok"):
                # call_service never raises — a rejected call is data, not
                # an exception. Recording it as applied disarmed nothing
                # while the log claimed otherwise (13.12.2026 wave 1.3).
                logger.warning(
                    "  light automation tie НЕ удалась для %s (%s): HA "
                    "отклонил вызов: %r", eid, name, res,
                )
                continue
            touched.append(eid)
            # The manual command is an OVERRIDE, not a permanent change: the
            # automation is handed back when the room empties. See
            # _LIGHT_OVERRIDE — the two reports this reconciles are 19.10.2026
            # («выключи» must not be cancelled by the sensor) and 20.10.2026 (a
            # voice command must not leave the automation half dead).
            token = token_in_name[0] if token_in_name else ""
            if want_enabled:
                _forget_light_override(token, eid)
            else:
                await _note_light_override(token, eid)
            logger.info(
                "  light automation tie: %s %s (%s) — ручное управление светом",
                "включена" if want_enabled else "выключена", name, eid,
            )
        except Exception as exc:
            logger.warning(
                "  light automation tie НЕ удалась для %s (%s): %r", eid, name, exc,
            )
    if not touched:
        # Silence here is indistinguishable from "the code never ran", which is
        # how the `area_id` bug above survived a live test.
        logger.info(
            "light automation tie: подходящих автоматик нет или они уже в нужном "
            "состоянии (токены=%s, комнаты=%s, найдено=%s)",
            sorted(tokens), sorted(wanted_areas), seen_off or "—",
        )
    return touched


def _err_text(res: dict | None) -> str:
    """Collapse an HA error dict into one bounded string for logs and for the
    `ha_call_failed:` reason that goes to L2.

    `raw` (the tool's full JSON body) is truncated to 300 chars and the whole
    text to 400 so an SSE `reason` field and a log line stay readable — the
    L2 prompt only needs the failure class (INVALID_AREA, ASSISTANT, ...).
    """
    if not res:
        return "unknown"
    err = str(res.get("error") or "unknown")
    raw = res.get("raw")
    if raw:
        err = f"{err}: {str(raw)[:300]}"
    return err[:400]


def _target_rank(e: dict) -> tuple:
    """Sort key deciding WHICH entity speaks for the device in `speak_ok`.

    A real lamp beats auxiliary switches; shorter name = core device;
    entity_id is the final deterministic tie-break so repeated runs call
    the same entity first. Returns (domain_rank, name_len, entity_id).
    """
    eid = e.get("entity_id", "")
    dom = eid.split(".", 1)[0]
    name = (e.get("attributes", {}) or {}).get("friendly_name") or eid
    return (0 if dom == "light" else 1, len(name), eid)


# The state a player is already in for the service we are about to call, and
# the honest answer when nothing has to move: MEDIA_STATE_ANSWER, which lives
# in ha_client next to MEDIA_PREFER (tests import ha_client, never this module
# — there is no fastapi on the host).


# A media service call is ASYNCHRONOUS from HA's point of view: `media_pause`
# on a Kodi answered `[]` instantly and the entity flipped to `paused` two
# seconds later (field check 03.10.2026, le_vlada). Verifying in the same
# breath therefore declared a working command a failure. The wait only runs
# when the reply listed no change, so the common path stays one call.
_MEDIA_CONFIRM_DELAYS = (0.0, 0.6, 1.5)


async def _media_moved(eid: str, before_fp: tuple,
                       delays: tuple[float, ...] = _MEDIA_CONFIRM_DELAYS
                       ) -> dict | None:
    """Re-read `eid` until its fingerprint differs from `before_fp`.

    Returns the new state object, or None when the box stayed put. The wait is
    spent only on an empty `changed` reply, and volume services get the longer
    schedule (`ha_client.confirm_delays`) because their change lands late.
    """
    for delay in delays:
        if delay:
            await asyncio.sleep(delay)
        state = await ha.get_entity_state(eid)
        if state and media_fingerprint(state) != before_fp:
            return state
    return None


async def _execute_media(call) -> tuple[str | None, dict | None]:
    """Transport command for one media_player -> HA REST service call.

    Separate from `_execute_action`'s on/off branch because it CANNOT go
    through MCP: HA's MCP server exposes ten tools and none of them is a
    media intent (verified 03.10.2026), which is why «поставь его на паузу»
    used to cost a 7 s L2 round trip and still answer «не удалось».

    Escalates rather than guessing, exactly like the on/off branch: an unknown
    device gets a spoken refusal, an ambiguity and a dead player get escalated
    to L2, which owns a `media_control` tool of its own.
    """
    service = call.tool.split("__", 1)[1]
    states = await ha.get_states(force=True)
    if not states:
        return None, {"ok": False, "error": "no_states"}
    targets = find_media_targets(
        states, await ha.get_entity_areas(), call.hint, call.args.get("area"),
        MEDIA_PREFER.get(service, ("playing", "buffering")),
    )
    if not targets:
        # [] covers both «no such player» and «several, none playing»; the
        # named case deserves a spoken question, not an escalation.
        if call.hint and not find_media_targets(states, {}, call.hint, None):
            return "Не нашла такого устройства. Может, уточните название?", None
        # A pronoun with nothing playing anywhere is not an ambiguity, it is
        # the answer — escalating only made L2 repeat it in 4 more seconds.
        if (
            service in MEDIA_TRANSPORT
            and not call.hint
            and not call.args.get("area")
            and not any(str(e.get("state", "")).lower() in MEDIA_ACTIVE
                        for e in states
                        if e.get("entity_id", "").startswith("media_player."))
        ):
            return "Ничего не играет.", None
        return None, {"ok": False, "error": "media_target_ambiguous_or_absent"}
    eid = targets[0]["entity_id"]
    state = str(targets[0].get("state", "")).lower()
    known = MEDIA_STATE_ANSWER.get(service, {}).get(state)
    if known:
        # A fragment gets the room in front of it («На кухне ничего не
        # играет»), a whole sentence is spoken as is.
        if not known.endswith("."):
            phrase = _area_phrase(call.args.get("area") or "")
            return f"{phrase} {known}." if phrase else known.capitalize() + ".", None
        return known, None
    data = {"entity_id": eid, **(call.args.get("service_data") or {})}
    res = await ha.call_service("media_player", service, data)
    if not res.get("ok"):
        return None, {"ok": False, "error": _err_text(res)}
    if not res.get("changed"):
        # Empty reply is NOT proof of failure: HA answers before the box has
        # reported the new state (a pause lands ~2 s later) and an
        # attribute-only change (volume_level) may never appear in the list.
        # Poll the player briefly, then decide — this and the worker's
        # media_control compare the same fingerprint.
        #
        # A box reporting NO volume_level is not polled at all: there is no
        # level to move, so no wait can confirm anything and the answer is the
        # same one every idle box gets.
        if service in MEDIA_VOLUME and volume_unverifiable(targets[0]):
            logger.info("media %s on %s: %s reports no volume_level, "
                        "nothing to confirm", service, eid, state)
        else:
            moved = await _media_moved(eid, media_fingerprint(targets[0]),
                                       confirm_delays(service))
            if moved:
                logger.info("media %s on %s moved after an empty reply",
                            service, eid)
                return call.speak_ok, None
            logger.info("media %s on %s changed nothing", service, eid)
        # Nothing moved: a box that was already idle has nothing to play, so the
        # command was about nothing. Said here in 0.2 s rather than escalated —
        # ha_client.media_no_movement_answer owns the rule (and the volume case
        # that used to cost a minute, field check 04.10.2026 21:08).
        spoken = media_no_movement_answer(service, targets[0],
                                          call.args.get("area") or "")
        if spoken:
            return spoken, None
        return None, {"ok": False, "error": f"no_state_change:{eid}"}
    return call.speak_ok, None


async def _execute_action(
    call, text_hint: str = "", stream_name: str = ""
) -> tuple[str | None, dict | None]:
    """Run one easy_action MCP call. Returns (sentence, None) on success or
    an «already in state» answer, (None, error) otherwise — it never claims
    a side-effect that was not confirmed.

    On/off commands resolve the concrete entity from the live registry
    first: the household lamp is a switch relay (the light.* entities are
    unavailable status LEDs), entity names are latin, and a blind
    domain+area match would either miss it or silently no-op on
    `unavailable` states.

    Media transport (`media__*`) is NOT an MCP call at all and leaves here
    immediately: HA exposes no media intent over MCP, so the resolver's tool
    name is a marker for `_execute_media`'s REST service call.
    """
    if call.tool.startswith("media__"):
        return await _execute_media(call)
    if call.tool == "__refuse__":
        # A deterministic refusal from the vacuum zone cache: a fact, not a
        # failed MCP call, and never something to hand to Hermes as a task.
        return call.args.get("text") or "", None
    states: list[dict] | None = None
    # True when the device was found by name alone and lives OUTSIDE the
    # satellite's room. The matcher must then not be given that room.
    target_outside_area = False
    if call.tool in _ONOFF_TOOLS:
        states = await ha.get_states(force=True)
        if not states:
            # `get_states` returns its previous snapshot on failure, and that
            # snapshot is [] on a cold cache — so an empty list means "HA did
            # not answer", NOT "no such device". Falling through to the blind
            # intent here is what produced the worst lie of 04.10.2026:
            # «выключи свет» -> «Выключила» with the lamp still on, because
            # `domain: ["light"]` cannot match a `switch.*_relay` and HA
            # answered success for the AREA plus an `unavailable` WLED.
            logger.error(
                "HA registry unavailable (%s) — refusing to act blind", call.tool
            )
            return None, {"ok": False, "error": "ha_registry_unavailable"}
        if states:
            area_map = await ha.get_entity_areas()
            targets = dedupe_device_facets(
                find_action_targets(
                    states, area_map, call.hint, call.args.get("area")
                )
            )
            # A device named UNIQUELY is not bound to the room the user happens
            # to be standing in. Measured 20.10.2026 09:20, the SAME request
            # from two cameras:
            #
            #     09:20:51  stream=entrance1  'Выключи кофеварку.'
            #               -> «no_target:кофеварка: в реестре HA нет такого устройства»
            #     09:21:19  stream=kitchen     'выключи кофеварку'
            #               -> on/off HassTurnOff кофеварка: 1 target(s) switch.coffemaker=on
            #
            # The only difference was the room the SATELLITE stands in: the area
            # filter (Entrance) hid the only coffee maker in the house. And the
            # refusal was a false statement — the device IS in the registry, in
            # the kitchen. The same shape as 12.10.2026 («a lamp in the registry
            # refused because a weaker global lookup said нет»), one level up:
            # here it is the ROOM that vetoed a device the name lookup found.
            #
            # The room may narrow an AMBIGUOUS name, and only when it came from
            # the satellite's default room — a room the user SPOKE is a hard
            # constraint («включи свет в коридоре» must never reach the kitchen
            # lamp). An ordinal is excluded too: «свет 1» names a NUMBERED
            # instance, and the action path refuses rather than guessing which
            # room's "1" was meant (02.10.2026, corridor1/corridor2).
            # The "unique device elsewhere" rule is for PROPER device names
            # («кофеварка»), not generic class words. «свет» is never unique:
            # the house has many lamps, and only one may happen to be available
            # (23.11.2026: the relay was unavailable, so the garland in another
            # room became "the only light" and was switched instead).
            generic_hint = bool(
                re.fullmatch(r"(?:свет|ламп\w*|светильник\w*|подсветк\w*)",
                             (call.hint or "").lower())
            )
            if (
                not targets
                and call.hint
                and not generic_hint
                and call.area_source != "explicit"
                and not ordinal_digit(call.hint)
            ):
                elsewhere = dedupe_device_facets(
                    find_action_targets_anywhere(states, call.hint)
                )
                if len(elsewhere) == 1:
                    targets = elsewhere
                    # The satellite's room is a hint about where the user is
                    # standing, and HA's matcher takes the `area` slot as a HARD
                    # filter: with `area: "Entrance"` it answered "No entities
                    # were in the area (given name 'switch.coffemaker', area
                    # 'Entrance', domains switch)" — 20.10.2026 12:26, measured.
                    #
                    # The service was STILL called (the appliance turned on
                    # +3 min 25 s later, the same queue as every other command
                    # to it) while the router reported a failure, so the room
                    # said «Не получилось включить кофеварку» about a coffee
                    # maker that was, in fact, being switched on. The slot has
                    # to go: we have already resolved the entity to an exact id,
                    # and an id does not need a room to be matched.
                    target_outside_area = True
                    logger.info(
                        "  «%s» назван однозначно и лежит не в комнате говорящего — "
                        "беру его: %s",
                        call.hint, elsewhere[0].get("entity_id"),
                    )
            # Deterministic refusal: a device absent from the whole registry
            # must never reach L2 — a free model happily «включает» ghost
            # devices (field case: «Включи кафеварку», STT typo + wrong name).
            #
            # **AND ONLY WHEN THE TARGET FINDER AGREES.** Measured 11.10.2026
            # 18:51: «выключи свет в прихожей» answered «Не нашла такого
            # устройства» while `switch.entrance_light_switch_relay` was right
            # there in area `Entrance`. `find_action_targets` finds it; the
            # gate above used `find_entity`, a GLOBAL name lookup with no area
            # and no domain, and that one lands on whatever entity shares the
            # word — here a press-action BUTTON:
            #
            #     sensor.corridor1_light_switch_switch_press_action_switch
            #
            # So the refusal hinged on which same-named entity the registry
            # happened to hand back, while the real lamp sat unconsidered.
            # **A gate that can veto a device the authoritative lookup found is
            # not a gate, it is a second opinion with worse tools.**
            if call.hint and not targets:
                # The gate must ask the SAME alias-aware question the finder
                # asks. `find_entity` does not know the «кофевар» -> «coffee»
                # alias, so on 20.10.2026 it reported that the coffee maker was
                # absent from a registry it is in.
                elsewhere = dedupe_device_facets(
                    find_action_targets_anywhere(states, call.hint)
                )
                if not elsewhere and find_entity(states, call.hint, None) is None:
                    # A media CONTENT word is not a device name. «включи следующую
                    # серию черного зеркала» reaches here with hint «серию» — the
                    # noun matches `RE_MEDIA_NOUN`, but `resolve_action` only takes
                    # the media branch when the thing resolves to a `media_player`,
                    # which a title never does, so it falls through to
                    # `HassTurnOn`. Field case 04.10.2026 19:22: the answer was
                    # «Не нашла такого устройства» for a request the L2 tools
                    # (`media_search` / `media_play`) exist to serve. Refusing here
                    # also blocks escalation, so route it to L2 instead.
                    if RE_MEDIA_NOUN.search(text_hint):
                        return None, {
                            "ok": False,
                            "error": (
                                f"media_content_word:{call.hint}: это название "
                                "контента, а не устройство; поиск и запуск — в L2 "
                                "(media_search / media_play)"
                            ),
                        }
                    return "Не нашла такого устройства. Может, уточните название?", None
                if elsewhere:
                    # It IS in the registry — just not in this room, and not
                    # uniquely. «В реестре HA нет такого устройства» here is a
                    # false statement, and it sends the reader to the wrong
                    # place; naming the rooms is what actually helps.
                    rooms = sorted({
                        (area_map.get(e.get("entity_id", ""), "") or "?").lower()
                        for e in elsewhere
                    })
                    logger.warning(
                        "  «%s» есть, но не в этой комнате и не однозначно: %d шт. "
                        "в %s — нужна комната",
                        call.hint, len(elsewhere), rooms,
                    )
                    return None, {
                        "ok": False,
                        "error": (
                            f"device_elsewhere:{call.hint}: {len(elsewhere)} шт. "
                            f"в {rooms}, нужна комната"
                        ),
                        # The ambiguity is answerable by ONE question; the
                        # caller speaks this instead of spending an L2 turn.
                        "clarify": (
                            f"«{call.hint.capitalize()}» есть в нескольких "
                            f"комнатах: {', '.join(_AREA_RU.get(r, r) for r in rooms)}. "
                            "В какой комнате?"
                        ),
                    }
            # THE SATELLITE'S ROOM NARROWS THE TARGETS — the HA area is coarser
            # than the room, and the two corridor lamps are two different rooms
            # with two different motion sensors. Measured 20.10.2026 12:46, the
            # command «Включи свет» from `camera-corridor1` reached
            # `on/off HassTurnOn свет: 4 target(s)` — BOTH corridor relays and
            # both of their network-LED facets — and disarmed the automations of
            # both rooms. The user: «должна включаться только corridor1_light_switch
            # и его автоматизация отключаться, а corridor2_light_switch и его
            # автоматизация — это другое помещение».
            scoped = _scope_targets_to_room(targets, stream_name)
            if scoped != targets:
                logger.info(
                    "  комната камеры %r оставила: %s",
                    stream_name,
                    ", ".join(t.get("entity_id", "") for t in scoped),
                )
                targets = scoped
            if not call.args.get("area") and len(targets) > 1:
                # No room in the utterance and several devices match —
                # acting would mean guessing which one.
                #
                # The refusal itself is right; what was WRONG was that it said
                # nothing about WHY the area was missing. Measured 14.10.2026
                # 16:50:40: «включи свет» in camera-corridor1 escalated with
                # exactly this error, and the room name that would have settled
                # it was one table row away. The satellite's own stream is
                # therefore named in the log, and whether the table knows it —
                # because "no room was named" and "this satellite has no default
                # room" are different faults with different fixes, and the error
                # text alone cannot tell them apart.
                logger.warning(
                    "  команда без комнаты, %d целей, stream=%r%s",
                    len(targets), stream_name,
                    ""
                    if (stream_name or "").lower() in STREAM_DEFAULT_AREA
                    else " — У ЭТОГО ПОТОКА НЕТ Area ПО УМОЛЧАНИЮ "
                         "(STREAM_DEFAULT_AREA в resolver.py)",
                )
                return None, {
                    "ok": False,
                    "error": f"ambiguous_no_area: {len(targets)} targets, команда без комнаты",
                }
            if not targets:
                # The registry answered and holds nothing for this device.
                # Blinding the intent is what turns that into a false
                # «Выключила»: HA matches the AREA and answers success.
                return None, {
                    "ok": False,
                    "error": f"no_target:{call.hint or call.tool}: в реестре HA нет такого устройства",
                }
            want_on = call.tool.endswith("HassTurnOn")
            opposite = "off" if want_on else "on"
            # Manual control takes the lamp away from its motion sensor, and puts
            # it back when the user is done. Placed HERE, above every early
            # return, on purpose: «включи свет» spoken while the lamp is ALREADY
            # on is exactly the case that matters — the light is fine and the
            # automation is the thing that will kill it a minute later — and the
            # "уже включено" branch below returns before any state changes.
            #
            # Runs on `targets`, not `todo`: a lamp already in the requested
            # state still has to lose (or regain) its automation, and `todo` is
            # empty in that case by construction.
            if not LIGHT_AUTOMATION_ROOMS:
                pass
            else:
                try:
                    touched = await _tie_light_automation(
                        area_map,
                        [t.get("entity_id", "") for t in targets if t.get("entity_id")],
                        want_on,
                        stream_name,
                    )
                    if touched:
                        logger.info(
                            "  automation %s для ручного «%s»",
                            "выключены" if want_on else "включены",
                            ", ".join(touched),
                        )
                except Exception as exc:  # a diagnostic side effect, never fatal
                    logger.warning("light automation tie не отработала: %r", exc)
            # Only devices currently in the OPPOSITE state are worth calling;
            # the rest need no MCP call at all — and if nothing needed
            # changing, the "already ..." branch below says so truthfully.
            todo = [
                e for e in targets
                if str(e.get("state", "")).lower() == opposite
            ]
            if targets and not todo:
                # Every matched device is already in the requested state:
                # tell the truth instead of pretending we changed something.
                #
                # The room in the answer is the room of the DEVICE, not the room
                # of the satellite: «В прихожей уже выключено» about a coffee
                # maker standing in the kitchen is a lie of another kind, and
                # the satellite's room is the one the user cannot see.
                word = "включено" if want_on else "выключено"
                dev_area = ""
                if targets:
                    dev_area = (
                        area_map.get(targets[0].get("entity_id", ""), "") or ""
                    )
                area_ph = _area_phrase(dev_area or call.args.get("area") or "")
                sentence = f"{area_ph} уже {word}." if area_ph else f"Уже {word}."
                return sentence, None
            if len(todo) > _MAX_ONOFF_TARGETS:
                return None, {"ok": False, "error": f"too_many_targets:{len(todo)}"}
            if todo:
                todo.sort(key=_target_rank)
                # Logged because the happy path is otherwise silent, and on
                # 10.10.2026 11:51 the kitchen said «Включила» for «включи
                # кофеварку» with NOTHING in this log: no targets, no per-call
                # answer, no read-back. HA's history showed both the power switch
                # and the child lock still `off` for the whole window, so the turn
                # could not be reconstructed after the fact — the artifacts simply
                # did not exist. A verdict that cannot be audited is the same class
                # of problem as a verdict that is wrong.
                logger.info(
                    "on/off %s %s: %d target(s) %s",
                    call.tool.rsplit("__", 1)[-1],
                    call.hint or call.args.get("area") or "",
                    len(todo),
                    ", ".join(
                        f"{e['entity_id']}={e.get('state')}" for e in todo
                    )[:400],
                )
                ok: list[str] = []
                # State BEFORE the calls, so the read-back can tell a device that
                # moved from one that merely accepted the call.
                before: dict[str, str] = {
                    ent["entity_id"]: str(ent.get("state", "")).lower() for ent in todo
                }
                fatal: list[str] = []
                skipped: list[str] = []
                for ent in todo:
                    eid = ent["entity_id"]
                    # Fresh copy per entity: name/domain are pinned to the
                    # registry entry so the matcher targets exactly what was
                    # resolved, and the next iteration starts from clean args.
                    args = dict(call.args)
                    # The room the satellite stands in is not a constraint on a
                    # device the user named, and HA's matcher treats `area` as a
                    # hard filter: it refused the entity by AREA while the
                    # service was called anyway, so the room said «не получилось»
                    # about a device that was being switched on. Measured
                    # 20.10.2026 12:26, `camera-corridor1`/`entrance1` and
                    # `switch.coffemaker`.
                    if target_outside_area:
                        args.pop("area", None)
                    # `name` gets the ENTITY ID, not the friendly_name: HA's
                    # matcher only accepts the concatenated friendly name for
                    # some entities — field check 02.10.2026, «corridor1_light_
                    # switch Relay» and «coffemaker» both answer
                    # MatchFailedReason.NAME while «entrance_light_switch
                    # Relay» matches, so every fast-path corridor command used
                    # to fail here and escalate. The entity id is unique and
                    # always resolves; exposure is still enforced (the same
                    # `assistant='conversation'` filter applies to it).
                    args["name"] = eid
                    args["domain"] = [eid.split(".", 1)[0]]
                    res = await ha.call_tool(call.tool, args)
                    logger.info(
                        "  call %s -> ok=%s claimed=%s",
                        eid, bool(res.get("ok")), res.get("claimed"),
                    )
                    if res.get("ok"):
                        ok.append(eid)
                        continue
                    et = _err_text(res)
                    # **Case-INSENSITIVE, because HA does not spell it the way
                    # this check was written.** Measured 11.10.2026 14:24:13: HA
                    # answered `No matching entities are exposed to the assistant`
                    # — lower case — so `"ASSISTANT" in et` was False, the
                    # unexposed `switch.living_room_light_swith_network_led_switch`
                    # was recorded as FATAL, and a turn in which the real relay
                    # call had already succeeded (`ok=True`) was thrown away and
                    # escalated to L2. An unexposed device is not a failure, it is
                    # a device that was never ours to control.
                    if "assistant" in et.lower():
                        skipped.append(eid)
                        logger.info("target not exposed to assistant: %s", eid)
                    else:
                        fatal.append(f"{eid}: {et}")
                # `ok` is HA saying the CALL was accepted, not that a device moved — and
                # on this path nothing re-read the state, so «включи кофеварку» answered
                # «Включила» with `switch.coffemaker` untouched (measured 06.10.2026
                # 18:21 UTC, `last_changed` still hours old). The same verification
                # exists on the BLIND path below and was never added here: the same
                # class of lie this file already documents for the other one.
                if ok and not fatal:
                    # **TWO-PART ANSWER, by the user's decision 10.10.2026.**
                    # Measured that day: HA served `off` for five seconds while the
                    # appliance was already on (the user saw the indicator lit), so
                    # a single sentence is either a lie or a five-second silence.
                    # Speaking «Включаю.» at once and confirming afterwards is the
                    # only shape that is honest AND fast.
                    #
                    # The first read is at `_FIRST_READ_S` (0.8 s, measured) rather
                    # than the whole settle, so the common case still answers in one
                    # short utterance — «Включила» — and only the genuinely unsettled
                    # case pays for the two-part form.
                    #
                    # **PROVED devices only.** `confirm_on_off_one_read` returns
                    # two lists and the difference is the whole fix: entities with a
                    # power sensor are proved by what the appliance draws, entities
                    # without one cannot be proved at all and come back as `unproven`.
                    # A one-word answer needs the first list alone — speaking
                    # «Включила» on an unproven read is precisely the echo measured
                    # on `switch.coffemaker` at 16:03:55 on 16.10.2026.
                    ack = "Включаю." if want_on else "Выключаю."
                    target = "on" if want_on else "off"
                    moved, unproven = await confirm_on_off_one_read(ok, target)
                    if moved and not [e for e in ok if e not in moved]:
                        logger.info(
                            "  verify want=%s before=%s moved=%s — proved by the "
                            "power sensor on the first read",
                            target, before, moved,
                        )
                        return call.speak_ok, None
                    logger.info(
                        "  verify want=%s before=%s first read moved=%s unproven=%s — "
                        "speaking the acknowledgement and confirming after the settle",
                        target, before, moved, unproven or [],
                    )
                    return ack, None, _PendingVerify(ok, before, want_on, moved)
                    # (The nothing-moved case is settled by _PendingVerify: its
                    # verdict sentence is «Не получилось…», never a success claim.)

                if not ok and not fatal and skipped:
                    # Every entity that NEEDED a change was an unexposed facet
                    # (the "Network led switch" of the Sonoff relays), while
                    # the controllable one is already in the requested state
                    # per the registry — say that truth instead of escalating
                    # on «сущность не открыта голосовому ассистенту»: «включи
                    # свет в прихожей» with the light already on used to fail
                    # here, because the LED facet was still in `todo`.
                    if any(str(e.get("state", "")).lower() != opposite
                           for e in targets):
                        word = "включено" if want_on else "выключено"
                        area_ph = _area_phrase(call.args.get("area") or "")
                        sentence = (f"{area_ph} уже {word}." if area_ph
                                    else f"Уже {word}.")
                        return sentence, None
                fails = fatal + [
                    f"{e}: сущность не открыта голосовому ассистенту"
                    for e in skipped
                ]
                errd: dict = {"ok": False, "error": "; ".join(fails)[:400]}
                if ok:
                    # Verified side-effects before the failure — L2 must not
                    # deny them ("never promise" is about unproven actions).
                    errd["done"] = ", ".join(ok)
                return None, errd
    # Blind path: non-on/off intents (timers/vacuum/broadcast/light-set) — the HA
    # matcher decides. On/off never lands here any more: an unreachable registry
    # and an empty target set both refuse above.
    res = await ha.call_tool(call.tool, call.args)
    if res.get("ok"):
        if states is None:
            states = await ha.get_states(force=True)
        if _touched_a_usable_entity(res, states):
            if call.tool == "light__HassLightSet" and not await _verify_light_set(
                res, call.args
            ):
                # HA named a live light but it does not carry what was
                # asked (brightness/colour still at the old value, or the
                # entity reports no brightness at all): speaking the requested
                # value as done is the unverified claim this path exists
                # to refuse (13.12.2026 wave 1.7).
                logger.error(
                    "light-set unverified: tool=%s claimed=%s args=%s",
                    call.tool, res.get("claimed"), call.args,
                )
                return None, {
                    "ok": False,
                    "error": "unverified_side_effect: HA принял HassLightSet, но свет не подтвердил новую яркость/цвет",
                    "raw": res.get("claimed"),
                }
            return call.speak_ok, None
        # `ok` is HA saying the CALL was accepted, not that a device moved.
        # A domain that cannot match the real device still yields success for
        # the AREA alone. Claiming the side effect here is how «включи свет»
        # answers «Сделала» with the lamp untouched — measured 04.10.2026.
        logger.error(
            "HA reported success but touched no usable entity: tool=%s claimed=%s",
            call.tool, res.get("claimed"),
        )
        return None, {
            "ok": False,
            "error": "unverified_side_effect: HA принял вызов, но ни одно доступное устройство не изменилось",
            "raw": res.get("claimed"),
        }
    return None, res


def _on_off_verdict(
    moved: list[str], unmoved: list[str], unproven: list[str] | None = None,
) -> str:
    """What to say AFTER the acknowledgement. Empty means say nothing further —
    which is the right answer in the common case, where the device did what was
    asked and a second «Включила» would be noise.

    **`unproven` is a third outcome, not a flavour of failure.** It means there
    was no instrument able to see whether the device moved, so the room cannot
    honestly say either way. Saying «Не получилось» there would invent a failure,
    and saying nothing would imply success — both are claims it cannot support.
    Measured 16.10.2026: HA answers `switch.turn_on` in ~20 ms and the appliance
    acted 2 min 56 s later, so «не получилось» at 2.5 s would have been a lie in
    the other direction.
    """
    unproven = unproven or []
    if unproven and not unmoved:
        # **SAY NOTHING.** This used to answer «Пока не подтвердилось.» and it
        # was wrong twice over — measured 11.10.2026 18:38 on the living-room
        # relay, which has NO power sensor and therefore can never be proved:
        #
        #     HassTurnOn  sent 18:38:27.968 -> relay physically `on`  18:41:23  (2:55)
        #     HassTurnOff sent 18:38:46.345 -> relay physically `off` 18:41:42  (2:56)
        #
        # HA did NOT write the state optimistically here: the relay sat at `off`
        # for the whole three minutes and only read `on` when it physically acted.
        # So `state` is a TRUTHFUL BUT LATE signal for this device, and the room
        # was right to refuse to claim success at 2.5 s — while the sentence it
        # spoke instead told the user something was wrong, for a lamp that was
        # about to work.
        #
        # It also repeated on EVERY light command in the house, which is what
        # «у тебя проблема с методами подтверждения» actually was: not a device
        # fault and not a flaky check, but a verdict phrased as a complaint
        # about a device we simply cannot watch. The acknowledgement «Включаю.»
        # has already been spoken and is true; adding a second, worse sentence
        # on top of it is the only thing to remove. `_late_verify` still re-reads
        # the state afterwards and LOGS what really happened.
        return ""
    if moved and not unmoved:
        return ""
    if moved and unmoved:
        return (
            f"Частично получилось: {', '.join(moved)} — "
            f"{', '.join(unmoved)} не сработали."
        )
    return "Не получилось: устройство не переключилось."


# When HA→device actually takes this long, a 2.5 s window is not a check, it is
# a guess. Measured twice on the living-room relay (18:38 → 18:41:23 and
# 18:38:46 → 18:41:42, 2:55 and 2:56) and twice by hand on the coffee maker
# (16:16:20 → 16:19:16 and 16:16:32 → 16:19:31, 2:56 and 2:59). Four samples,
# one number: **the queue is a property of the HA→device path, not of any one
# appliance**, so it is a module constant rather than a per-device guess.
#
# The re-read at that point is what makes the log trustworthy again — it is the
# only moment at which `state` carries information about this command.
_LATE_VERIFY_S = 185.0


def _state_changed_after(last_changed, issued_at: float) -> bool:
    """Did HA record a state change AFTER this command was issued?

    HA's `/api/states` carries `last_changed` as an ISO-8601 string. A state
    that changed after our call cannot be used as evidence that OUR call
    failed: the user may have given a second command in the meantime. An
    unparseable/absent timestamp is NOT treated as a change — the conservative
    branch keeps the original "never moved" verdict for a device we truly
    never saw respond.
    """
    if not last_changed:
        return False
    try:
        when = datetime.fromisoformat(str(last_changed).replace("Z", "+00:00"))
        return when.timestamp() > issued_at
    except (ValueError, TypeError, OverflowError):
        return False


class _PendingVerify:
    """Carried out of `_execute_action` so the caller can speak the
    acknowledgement first and confirm after the remaining retries.

    A plain tuple would do, and this is a tuple: it exists to make the contract
    readable at the call site, because the failure mode being fixed is a verdict
    with no audible counterpart and a three-field return is easy to misread.
    """

    __slots__ = (
        "ids", "before", "want_on", "moved", "unproven_at_settle", "issued_at",
    )

    def __init__(self, ids, before, want_on, moved):
        self.ids, self.before, self.want_on, self.moved = ids, before, want_on, moved
        self.unproven_at_settle: list[str] = []
        # The +185 s re-read happens long after the user may have issued
        # ANOTHER command for the same lamp. Remember when THIS one was sent
        # so the late read can tell "the state changed afterwards" from
        # "this device never moved" (25.11.2026 21:40/21:41, living room).
        self.issued_at = time.time()

    def verify_later(self) -> None:
        """Re-read the state when the answer actually exists, and LOG it.

        **Deliberately detached and silent.** It must not hold the turn open —
        the player waits 120 s for the `None` sentinel and this fires at 185 s —
        and it must not speak: the acknowledgement has already been given, and a
        spoken verdict three minutes later would arrive after the user has moved
        on.

        What it buys is the thing the field lost today: with the state re-read at
        the right moment, the log finally records whether the device moved, which
        is what a later change to the spoken verdict would have to be built on.
        Without it every log ends at 2.5 s with the state still stale, and the
        real outcome is invisible — which is how «не подтвердилось» went on
        claiming failure for lamps that were working.
        """
        asyncio.create_task(self._late_verify())

    async def _late_verify(self) -> None:
        target = "on" if self.want_on else "off"
        try:
            await asyncio.sleep(_LATE_VERIFY_S)
            fresh = await ha.get_states(force=True) or []
            by_id = {x.get("entity_id"): x for x in fresh}
            moved, still, changed_after = [], [], []
            for eid in self.ids:
                ent = by_id.get(eid) or {}
                st = str(ent.get("state", "")).lower()
                if st == target:
                    moved.append(eid)
                elif _state_changed_after(ent.get("last_changed"), self.issued_at):
                    # 25.11.2026 21:40/21:41: the lamp really went `on` at
                    # 21:40:39.450406, then the user's own OFF command set it
                    # `off` at 21:41:01.204291. Reading only the final state
                    # at +185 s called that working lamp "THE DEVICE NEVER
                    # MOVED". A state changed AFTER our call belongs to a
                    # later command — no verdict, not a failure.
                    changed_after.append(eid)
                else:
                    still.append(eid)
            note = ""
            if still:
                note = "  ← THE DEVICE NEVER MOVED"
            elif changed_after and not moved:
                note = (
                    "  ← state changed AFTER this command; a later command may "
                    "own it — no verdict from this read"
                )
            logger.info(
                "  verify late (+%.0fs) want=%s moved=%s not=%s changed_after=%s "
                "unproven_at_2s=%s%s",
                _LATE_VERIFY_S, target, moved, still, changed_after,
                self.unproven_at_settle or [], note,
            )
        except Exception as e:
            logger.warning("  verify late failed: %r", e)

    async def settle(self) -> tuple[list[str], list[str], list[str]]:
        target = "on" if self.want_on else "off"
        moved, unproven = await _settle_on_off(
            self.ids, target, list(self.moved), ONOFF_READ_DELAYS[1:]
        )
        unmoved = [
            e for e in self.ids
            if e not in moved and e not in unproven
        ]
        self.unproven_at_settle = list(unproven)
        logger.info(
            "  verify settled want=%s moved=%s unmoved=%s unproven=%s",
            target, moved, unmoved, unproven,
        )
        return moved, unmoved, unproven


# How long to wait before the FIRST read-back.
#
# Measured 10.10.2026 on `switch.coffemaker`, with the user's explicit permission
# to toggle it: `switch` state `off` at t=+0.26 s while `sensor.coffemaker_power`
# still read 1072 W, and 0 W by t=+0.77 s. Home Assistant writes the entity state
# OPTIMISTICALLY on `turn_on/off` and `/api/states` serves it until the next poll,
# so a read before ~0.8 s is reading the value HA itself just wrote.
#
# 0.8 s is this device's number, not a constant. It is a compromise with a
# measured cost on each side, and both sides were chosen rather than guessed:
#   - shorter and the common case reads HA's own optimistic write, so a device
#     that did NOT move is reported as having moved — the worse error;
#   - longer and every on/off turn pays silence before it answers.
_FIRST_READ_S = ONOFF_READ_DELAYS[0]


# How a device is proved to have moved, when its state cannot be trusted.
#
# **MEASURED 16.10.2026, twice by hand, on `switch.coffemaker`:**
#
#     16:16:20  switch.turn_on   -> HTTP 200 IMMEDIATELY
#     16:19:16  the appliance actually drew current      <- 2 min 56 s later
#     16:16:32  switch.turn_off  -> HTTP 200 IMMEDIATELY
#     16:19:31  the current stopped                      <- 2 min 59 s later
#
# And the same delay explains the field case an hour earlier: the router said
# «Включила» at 16:03:55 and «Выключила» at 16:04:07, while the appliance ran
# 16:06:47-16:06:59 — 2 min 52 s after the room had already answered.
#
# HA's recorder holds NO transition at 16:03:55 or 16:04:07 either, so the value
# the read-back saw was never a recorded state change: it was the value HA writes
# OPTIMISTICALLY when it accepts the call. **Reading `state` back is reading our
# own request echoed.** It returns "the target" for a device that has not moved
# and will not move for minutes, and no retry schedule can fix that — the wrong
# value stays the right value for as long as the device takes.
#
# A POWER sensor is the only instrument that cannot lie this way: it reports what
# the appliance is drawing, not what we asked for. Measured above, it answered in
# ~2 s after the physics, and `sensor.coffemaker_power` read 1074 W on a running
# coffee maker against 0 W on a stopped one.
#
# So: where a power sensor exists, the PHYSICS decides. Where none exists, the
# state read is all there is, and it is logged as unproven rather than believed.
# These four names used to be defined here. They now come from the shared
# onoff_verify module above, which is byte-identical in the worker's image; the
# old private names are kept as aliases so call sites and tests keep working.


async def confirm_on_off_one_read(
    ids: list[str], target: str, delay: float = _FIRST_READ_S,
) -> tuple[list[str], None]:
    """ONE read-back after `delay`. Split out so the caller can speak before the
    remaining retries — which is the whole point of the two-part answer.

    **Proves devices by their power sensor where one exists** (see the note above
    for the measurement that forced it). Entities without a paired power sensor
    fall back to the state read, and those are returned SEPARATELY so the caller
    can say so out loud instead of passing an echo off as a movement.
    """
    if delay:
        await asyncio.sleep(delay)
    fresh = await ha.get_states(force=True) or []
    reached: list[str] = []
    unproven: list[str] = []
    # Classification is the shared judge (onoff_verify.judge_onoff_entity, one
    # rule for L1 and L2 since 13.12.2026): only a power sensor proves
    # movement. An entity whose sensor has not started drawing yet is
    # unproven, NOT a failure — the measured lag on the coffee maker is
    # 2 min 56 s and this read is at most 3.5 s, so "not drawing yet" cannot
    # be told from "never will", and reporting it as «Не получилось» would
    # be the same class of lie as the optimistic read, pointed the other
    # way — the direction a person notices, because the machine starts
    # brewing two minutes later. A sensorless entity is likewise unproven
    # whether its state shows the target or not: measured twice on the
    # living-room relay 11.10.2026, it sat at its old value for ~3 min and
    # only read the new one when it physically acted — state truthful but
    # LATE there, while the coffee maker's state is HA's optimistic write
    # echoed. Either way state alone proves nothing, which is why the
    # first version's "unproven only when state already equals target"
    # misclassified both directions (field complaint 19.10.2026).
    # "absent" (neither entity nor sensor in the snapshot) is skipped:
    # nothing there could have moved.
    for eid in ids:
        verdict = judge_onoff_entity(eid, target, fresh)
        if verdict == "reached":
            reached.append(eid)
        elif verdict == "unproven":
            unproven.append(eid)
    return reached, (unproven or None)


async def _settle_on_off(
    ids: list[str], target: str, moved: list[str], delays,
) -> tuple[list[str], list[str]]:
    """The remaining retries, with gaps measured from the previous read.

    Returns `(moved, unproven)` — and the split is the point. An entity with no
    power sensor can never be PROVED, so it is reported apart from the ones that
    were: reporting it as unmoved would be a false alarm, and reporting it as
    moved would be the echo this whole exercise exists to stop.
    """
    prev = _FIRST_READ_S
    unproven: list[str] = []
    for delay in delays:
        await asyncio.sleep(max(0.0, delay - prev))
        prev = delay
        reached, unproved = await confirm_on_off_one_read(ids, target, delay=0.0)
        for eid in reached:
            if eid not in moved:
                moved.append(eid)
        unproven = list(unproved or [])
        if moved:
            break
    # ONLY the entities that had no instrument are unproven. An entity whose
    # sensor contradicted the target, or that is absent from the registry, was
    # observed and did not comply — that is a failure, and calling it "we could
    # not check" would be the soft direction. The `or still` that stood here
    # relabelled every failure as unprovable, which is how a partial fan-out
    # came out as «нечем проверить».
    return moved, unproven


def _touched_a_usable_entity(res: dict, states: list[dict] | None) -> bool:
    """True only if HA named at least one real, available entity as done.

    `{"type": "area"}` in HA's success list means the intent matched a ROOM,
    not a device — with no `entity` entry nothing was addressed at all. An
    entity that is `unavailable` cannot have changed either.
    """
    claimed = res.get("claimed") or []
    ids = {
        row.get("id")
        for row in claimed
        if isinstance(row, dict) and row.get("type") == "entity" and row.get("id")
    }
    if not ids:
        return False
    if not states:
        # No live registry to check against: refuse rather than assume.
        return False
    live = {
        str(e.get("entity_id")): str(e.get("state", "")).lower()
        for e in states
        if isinstance(e, dict)
    }
    return any(
        # Absent from the live registry is NOT evidence of availability: HA
        # happily names entities that are filtered out of /api/states or that
        # live in an integration we cannot read. Absent => unverified.
        live.get(eid) is not None
        and live.get(eid) not in ("unavailable", "unknown", "none", "")
        for eid in ids
    )


# CSS colour names the resolver can ask for (resolver.COLOR_MAP values) ->
# expected RGB. HA lights report rgb_color (or hs_color) after a colour set.
_COLOR_RGB = {
    "red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 128, 0),
    "yellow": (255, 255, 0), "white": (255, 255, 255),
    "orange": (255, 165, 0), "pink": (255, 192, 203),
    "lightblue": (173, 216, 230), "purple": (128, 0, 128),
}


def _light_matches_args(ent: dict, args: dict) -> bool:
    """Does this entity's live state carry what the light-set asked for?"""
    attrs = ent.get("attributes") or {}
    if str(ent.get("state", "")).lower() in ("unavailable", "unknown", "none", ""):
        return False
    if "brightness" in args:
        want = round(float(args["brightness"]) * 255 / 100)
        got = attrs.get("brightness")
        if got is None or abs(float(got) - want) > 6:
            return False
    if "temperature" in args:
        want_k = 1_000_000 / float(args["temperature"])
        kelvin = attrs.get("color_temp_kelvin")
        if kelvin is None and attrs.get("color_temp"):
            kelvin = 1_000_000 / float(attrs["color_temp"])
        if kelvin is None or abs(float(kelvin) - want_k) > 250:
            return False
    if "color" in args:
        want_rgb = _COLOR_RGB.get(str(args["color"]).lower())
        rgb = attrs.get("rgb_color")
        if rgb and want_rgb:
            if any(abs(float(a) - b) > 30 for a, b in zip(rgb, want_rgb)):
                return False
        elif attrs.get("hs_color"):
            # hs without rgb: hue within ~15 degrees of the named colour.
            import colorsys

            if want_rgb:
                h, _s, _v = colorsys.rgb_to_hsv(
                    *(c / 255 for c in want_rgb)
                )
                got_h = float(attrs["hs_color"][0]) / 360
                if min(abs(got_h - h), 1 - abs(got_h - h)) > 15 / 360:
                    return False
        elif want_rgb:
            return False
    return True


async def _verify_light_set(res: dict, args: dict) -> bool:
    """Read back a HassLightSet (13.12.2026 wave 1.7): the blind path used
    to speak «Яркость 80 процентов» on HA's acceptance alone. At least one
    claimed light must carry the requested brightness/colour/temperature
    in a fresh read; two reads because integrations land late."""
    claimed = res.get("claimed") or []
    ids = [
        row.get("id")
        for row in claimed
        if isinstance(row, dict) and row.get("type") == "entity" and row.get("id")
    ]
    light_ids = [i for i in ids if str(i).startswith("light.")]
    if not light_ids:
        return False
    delays = (0.8, 1.0)
    prev = 0.0
    for delay in delays:
        await asyncio.sleep(max(0.0, delay - prev))
        prev = delay
        fresh = await ha.get_states(force=True) or []
        by_id = {str(e.get("entity_id")): e for e in fresh if isinstance(e, dict)}
        if any(
            eid in by_id and _light_matches_args(by_id[eid], args)
            for eid in light_ids
        ):
            return True
    return False


async def _run_worker(
    text: str,
    session_id: str,
    stream_name: str,
    context: str = "",
    hist: str = "",
    lessons_out: list | None = None,
):
    """Forward smolagents-worker (L2) SSE events; yields router-level dicts.

    The worker speaks the same event schema, so its `sentence`/`progress`
    objects are re-emitted verbatim to the client. `context` is the decoded
    failure reason from a fast-path attempt (or the near-miss device hint)
    — that is what makes the L2 retry self-healing instead of a blind
    repeat of the rejected call; `hist` is the formatted ring of the last
    finished turns of this satellite (history.block), which is what lets
    the model resolve «выключи её» without inventing a device. The payload
    field is named `history` — the request schema of the worker.

    Raises RuntimeError on a non-200 response (surfaced as an SSE `error`
    event by _handle); non-JSON `data:` lines are skipped, and `[DONE]`
    terminates the upstream stream.
    """
    # total=WORKER_TIMEOUT caps the whole agent run, sock_connect=5 fails fast
    # when the worker is not listening (it may be restarting between turns).
    timeout = aiohttp.ClientTimeout(total=config.WORKER_TIMEOUT, sock_connect=5)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(
            f"{config.WORKER_URL}/invoke",
            json={"text": text, "session_id": session_id,
                  "stream_name": stream_name, "context": context,
                  "history": hist},
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"worker http {resp.status}: {body[:200]}")
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("type") == "lesson":
                    # A lesson is router-internal: never speak it, never send it
                    # to the gateway. It is committed only after this turn's
                    # success signals are collected at the end of _handle.
                    if lessons_out is not None:
                        lessons_out.append(chunk)
                    continue
                yield chunk


async def _chat_events_with_keepalive(text: str, **kwargs):
    """Forward chat_proxy.stream_chat, emitting a silent keepalive if the next
    sentence is slower than EXPERT_KEEPALIVE_S.

    Waiting on `anext()` with a timeout would CANCEL the chat generator and
    lose its answer, so the consumer runs in a task and feeds a queue. A timed
    out `queue.get()` is safe: it cancels only the wait, not the producer.
    Hermes' tool loop may take minutes; a byte on the SSE wire every 15 s is
    what keeps the gateway from declaring a dead socket after 60 s (27.11
    13:11 MSK: the room apologized while a download was still starting).
    """
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def produce():
        try:
            async for s, emo in chat_proxy.stream_chat(text, **kwargs):
                await queue.put({"type": "sentence", "text": s, "emotion": emo})
        except Exception as e:
            await queue.put(e)
        finally:
            await queue.put(done)

    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=EXPERT_KEEPALIVE_S)
            except asyncio.TimeoutError:
                yield {"type": "keepalive"}
                continue
            if ev is done:
                return
            if isinstance(ev, Exception):
                raise ev
            yield ev
    finally:
        if not task.done():
            task.cancel()


async def _classify_turn(req: RouteRequest, text: str):
    """L0 repair + L0.5 deterministic interceptions + classifier + the
    knowledge-question upgrade. Returns everything _handle's dispatch
    branches need; extracted 13.12.2026 (wave 4.2) — behaviour identical,
    the comments below are the originals and carry the measurements."""
    # --- L0: semantic classification -------------------------------------
    # Repair the transcription BEFORE anything decides anything.
    #
    # Measured 06.10.2026: Whisper writes «выключи» as «куча», «кучи», «ключи»
    # or «выкл юч». Normalising inside `resolve_action` was NOT enough, because
    # the classifier runs first and its confidence decides the route: «куча свет»
    # scored 0.75, fell under the 0.85 gate and went to L2 with the resolver never
    # consulted at all, while «выкл юч свет» happened to score 0.86 and took the
    # deterministic path. Same defect, opposite outcome, decided by how close to the
    # threshold the embedding happened to land.
    #
    # So the repair belongs where the transcript ENTERS. **A transcription fix is
    # not a routing concern and must not sit behind a confidence score.**
    repaired = normalize_stt_verbs(text)
    if repaired != text:
        logger.info(
            "STT repaired before routing: %r -> %r", text[:60], repaired[:60]
        )
        text = repaired

    # --- L0.5: kitchen scale — deterministic, BEFORE the classifier --------
    # «обнули весы» is an imperative with no HA device noun. If it reached the
    # classifier and easy_action, the bare-verb fallback would append «свет»
    # and turn a scale command into a lamp command. «сколько весит» is a
    # question a free model would answer from imagination — the scale has no
    # L2 tool at all. Both are intercepted here, where only the regex decides.
    # 30.11.2026: a vacuum request has the same problem — «пусть робот
    # уберется на кухне» scored 0.09 and went to Hermes for 90 s, or to the
    # verb-clarification once «робот» became a device noun, so the cached zone
    # map was never consulted. The narrow `vacuum_preflight` gate requires a
    # cleaning/docking ACTION, never the bare word «робот».
    vacuum_call = vacuum_preflight(text, req.room or req.stream_name)
    scale_call = resolve_scale(text) if vacuum_call is None else None
    calc_call = (
        resolve_calc(text) if vacuum_call is None and scale_call is None else None
    )
    # NVR (cameras, faces, watch tasks): the same shape as the scale - a
    # deterministic regex decides, so no free model ever invents where a
    # person was or promises a watch it cannot create. Last in the chain
    # because it shares no phrasing with the three above.
    nvr_call = (
        resolve_nvr(text)
        if vacuum_call is None and scale_call is None and calc_call is None
        else None
    )
    if (vacuum_call is not None or scale_call is not None
            or calc_call is not None or nvr_call is not None):
        confidence = 1.0
        if vacuum_call is not None:
            route, reason = "easy_action", "vacuum_request"
        elif scale_call is not None:
            route = "scale"
            reason = {
                "weight": "scale_weight", "tare": "scale_tare",
                "percent": "scale_percent",
            }.get(scale_call.kind, "scale_weight")
        elif nvr_call is not None:
            route = "nvr"
            reason = {
                "person": "nvr_person", "watch": "nvr_watch",
                "watch_list": "nvr_watch_list",
                "watch_cancel": "nvr_watch_cancel",
                "archive": "nvr_archive",
                "events": "nvr_events",
                "who": "nvr_who",
                "snapshot": "nvr_snapshot",
                "person_show": "nvr_person",
            }.get(nvr_call.kind, "nvr_person")
        else:
            route, reason = "calc", "arithmetic"
    else:
        decision = await classifier.classify(text)
        route, confidence, reason = decision.route, decision.confidence, decision.reason
    logger.info(
        "route=%s conf=%.2f reason=%s stream=%s text=%r",
        route, confidence, reason or "-", req.stream_name, text[:80],
    )

    # A knowledge question the classifier could not commit to must NOT land
    # on the tool agent. Measured 11.11.2026 18:54, corridor: «только будет
    # корень трех» (STT mangle of «сколько будет корень из трех») scored
    # low_confidence(0.19) -> complex_logic -> the worker burned 343.1 s /
    # 16 steps / 153k tokens and produced NOTHING. A low-confidence text that
    # is nevertheless clearly a knowledge/math question belongs to Hermes
    # (the 08:51 kitchen turn of 12.11: the same question went through the
    # easy_query fallback and L2 spent 161.5 s / 69k tokens on it).
    # `knowledge_question` is a narrow whitelist with home/time guards, so a
    # mangled ACTION text never reaches it (its own device-noun guard).
    # A QUESTION the lower level could not commit to goes UP regardless of WHY
    # L1 failed (low_confidence, low_margin, ambiguous). Hermes answers almost
    # everything; spending two minutes in a tool agent that returns nothing is
    # worse than going up immediately. Actions stay on complex_logic: only a
    # question-shaped utterance is upgraded here.
    question_to_expert = False
    if route == "complex_logic" and (is_question_shape(text) or knowledge_question(text)):
        kind = ("knowledge_low_confidence" if knowledge_question(text)
                else "unresolved_question")
        route, reason = "expert", kind
        question_to_expert = True
        logger.info("question L1 could not answer -> expert (Hermes): %r", text[:80])

    return (text, route, confidence, reason, question_to_expert,
            vacuum_call, scale_call, calc_call, nvr_call)


def _preflight_turn(req: RouteRequest, text: str, route: str, reason,
                    question_to_expert: bool):
    """Escalation hooks run BEFORE the route event is emitted: pure
    resolvers may downgrade easy_* to complex_logic/expert here, so the
    caller never sees a verdict it would have to roll back. Returns the
    (possibly rewritten) text/route/reason plus ctx/hist/area_hint and
    the verb-missing/download/suspect flags the dispatch branches use."""
    ctx = ""
    call = None
    q = None
    knowledge = question_to_expert  # expert persona + Hermes-first for questions upgraded above
    hist = history.block(req.stream_name or req.session_id)
    # Default-room hint for the resolvers: an explicit /room binding (a
    # source whose stream_name is not a room) beats the stream name. Passed
    # ONLY to the resolvers' default lookup — never used as the history key
    # above (that double duty would merge a Telegram chat's turns into the
    # kitchen camera's ring).
    area_hint = req.room or req.stream_name
    if route == "easy_action":
        call = resolve_action(text, area_hint)
        if call is None:
            # A follow-up carries the ACTION but not the TARGET: after «включи
            # свет», «а теперь выключи» is a verb with nothing to apply it to, and
            # resolve_action returns None — so the room escalated a perfectly
            # clear command. Measured 05.10.2026: exactly that sentence, answered
            # with `resolver_ambiguous` after 6 s of L2. Retry once with the
            # DEVICE the previous turn was about, and only the device.
            #
            # Only the noun is borrowed, never the verb: appending the previous
            # text whole makes `resolve_action("а теперь выключи включи свет")`
            # return HassTurn**On**, because the resolver scans for any verb and
            # finds «включи» in the borrowed words. Measured, not assumed.
            hint = device_hint_from(history.last_text(req.stream_name or req.session_id))
            if hint:
                borrowed = f"{text} {hint}".strip()
                retry = resolve_action(borrowed, area_hint)
                if retry is not None:
                    logger.info(
                        "resolver used the previous turn's device %r: %r -> %s",
                        hint, text[:60], retry.tool,
                    )
                    text, call = borrowed, retry
        if call is None:
            # LAST RESORT, and it lives HERE rather than inside `resolve_action`
            # for a reason that cost a regression test to find: inside the
            # resolver this fires before anything can tell an unknown DEVICE WORD
            # from a sentence with no word at all, and «Выключи кашеварку» —
            # the field case from 28.09.2026 — does not match `_DEVICE_NOUN`, so
            # it looked exactly like «выключи» and the fallback turned a coffee
            # maker into a light.
            #
            # Here, both of those have already been tried and failed:
            #   * the borrow above, which is what a follow-up needs, so
            #     «а теперь выключи» still borrows «кофеварку» from the last turn
            #     and never reaches this line;
            #   * `unresolved_hint`, non-empty precisely when the sentence DOES
            #     name a device the resolver only has a near-miss spelling for.
            #
            # Both empty means the sentence named nothing at all. Measured
            # 19.10.2026 10:17, corridor camera:
            #
            #     10:17:37  Whisper OK: 'выключи'
            #     10:17:38  route=easy_action conf=0.97
            #     10:17:38  resolver ambiguous -> complex_logic: 'выключи'
            #
            # The audio path was clean — pip 0.55 s, utterance ended in 2.48 s via
            # `pause` — and the turn died here anyway. The escalation was worse
            # than slow: L2 spent nine steps and ~45k tokens on a bare verb and
            # ended reading `media_player` in an unrelated room («владиная
            # комната»), having touched no light. Fifty seconds of monologue and
            # no switch.
            #
            # Scoped to lights, and the area is always pinned: a room with no
            # lights produces no targets downstream and the ghost-device
            # protection refuses the turn rather than substituting something.
            # Measured the same day: `find_action_targets('свет', 'Kitchen')` is
            # 0 targets, against Corridor 4, Entrance 2, Living Room 2 — so the
            # kitchen keeps escalating and never guesses the coffee maker.
            near = unresolved_hint(text)
            if not hint and not near and area_hint:
                lit = resolve_action(f"{text} свет", area_hint)
                if lit is not None:
                    logger.info(
                        "resolver last resort: no device named, room known -> "
                        "%s: %r -> %s %s",
                        req.stream_name, text[:60], lit.tool, lit.args,
                    )
                    text, call = f"{text} свет", lit
        if call is None:
            logger.info("resolver ambiguous -> complex_logic: %r", text[:80])
            route, reason = "complex_logic", "resolver_ambiguous"
            ctx = unresolved_hint(text)  # «кашеварку» -> «кофеварка», or ""
    elif route == "easy_query":
        q = resolve_query(text, area_hint)
        if q is None and knowledge_question(text):
            # The ladder has no owner for general knowledge / math: the
            # resolver knows only datetime/weather/state, and the fallback
            # used to hand the question to the TOOL agent — measured
            # 12.11.2026 08:51, kitchen: «Сколько будет город из трех» (STT
            # mangle of «корень из трех») cost L2 161.5 s / 6 steps / 69k
            # tokens hunting a phantom media title, and WORKER_TIMEOUT then
            # killed the turn with the apology suppressed by the progress
            # heartbeats. Hermes answers in one sentence; route it there
            # (Hermes-first, knowledge persona — see chat_proxy.KNOWLEDGE_
            # SYSTEM). Home/time guards live inside knowledge_question, so
            # «Сколько выключателей в нашей гостиной» (11.11 12:44) keeps
            # going to L2 and its tools.
            route, reason = "expert", "general_knowledge"
            knowledge = True
            logger.info("knowledge question -> expert (Hermes): %r", text[:80])
        elif q is None:
            if is_question_shape(text):
                # The ladder has no owner for this question: go UP now. The
                # Hermes fallback below is a safety net for turns that still
                # reach L2, not the primary route for an unanswered question.
                logger.info("unresolved question -> expert (Hermes): %r", text[:80])
                route, reason = "expert", "unresolved_question"
                knowledge = True
            else:
                logger.info("query resolver ambiguous -> complex_logic: %r", text[:80])
                route, reason = "complex_logic", "query_resolver_ambiguous"
    # Every escalation carries the canonical room name: the RU word is NOT an
    # HA area, and an intent fed «гостиная» answers INVALID_AREA (field case
    # 03.10.2026 18:21, where the model then spent a step guessing device
    # names instead of reading a real blocker).
    _room, _room_src = resolver_area_of(text, area_hint)
    if _room and _room_src == "explicit":
        ctx = (ctx + " " if ctx else "") + (
            f"Комната в Home Assistant называется «{_room}» — используй это "
            "имя, не переводи."
        )

    # A device command with no verb we recognise is NOT an action for L2 to
    # interpret. Measured 06.10.2026: Whisper wrote «выключи свет» as «куча
    # свет», confidence fell to 0.75, and L2 — handed that with nothing said
    # about the verb — answered «Включила свет». It turned the lamp ON when asked
    # to turn it off, which is the worst thing this system can do to a room.
    #
    # `resolve_action` returning None is not enough protection on its own: this
    # note has to be attached for every escalation, including the classifier's
    # `low_confidence` path, which never calls the resolver at all. **Silence
    # about a missing verb reads as "the direction is yours to choose".**
    # The guard describes a shape, not an intent: `_DEVICE_NOUN` also holds
    # «фильм» and «кофеварк», so «какой фильм мы смотрели?» and «как работает
    # кофеварка?» are flagged too. Stop at the short clarification ONLY for a
    # command-shaped utterance — a question (or a downgraded easy_query route,
    # which STT may leave without its «?») still belongs to L2. The +verb_missing
    # note stays on every escalation so a command that does reach L2 is never
    # free to guess the direction.
    verb_missing = route == "complex_logic" and action_verb_missing(text)
    clarify_verb = (
        verb_missing
        and not is_question_shape(text)
        and "query" not in (reason or "")
    )
    if verb_missing:
        # 12:17 MSK: «компьютер, включи свет» arrived as «и свет» — a device
        # with no verb. L2 can only guess the direction (or waste two minutes
        # asking), so answer with one short question and stop the turn here.
        reason = (reason + "+verb_missing").strip("+")

    # A fluent transcript with NO intent at all is not an L2 job. Measured
    # 27.11.2026 10:15 MSK: «так звали Пушкина» (Whisper for «как звали
    # Пушкина?») passed every acoustic gate, had no «?», no leading question
    # word, no device and no verb — so the v2.87 question upgrade skipped it,
    # the tool agent spent 120 s, and the room heard only an apology. Go UP
    # instead, and tell the user the phrase may have been misheard. The cue is
    # deterministic and spoken AFTER Hermes' answer (see the expert branch).
    # A download command is a REAL action with a verb and a content object —
    # not a misheard fragment. 27.11.2026 13:10 MSK: «скачай восьмой сезон
    # Симпсонов» had no smart-home device noun, so it was called stt_suspect
    # and Hermes was told the words might be wrong. Go up to Hermes as a task
    # instead, with no "may be misheard" note and no spoken apology cue.
    direct_download = None
    if route == "complex_logic" and is_download_request(text):
        route, reason = "expert", "download_request"
        knowledge = True
        direct_download = download.parse_request(text)
        logger.info(
            "download request -> direct client: %r parsed=%s",
            text[:80], direct_download,
        )

    stt_suspect = (
        route == "complex_logic"
        and not clarify_verb
        and is_unrecognised_utterance(text)
    )
    if stt_suspect:
        route, reason = "expert", "stt_suspect"
        question_to_expert = True
        knowledge = True
        logger.info("STT suspect -> Hermes (no L2): %r", text[:80])

    return (text, route, reason, ctx, hist, area_hint, knowledge,
            question_to_expert, call, q, direct_download, clarify_verb,
            stt_suspect)


async def _commit_turn_lessons(pending_lessons, reply, error_emitted,
                               repeated_lesson):
    """Persist/activate/reject this turn\u0027s lesson candidate (see the
    block comment). Returns the active lesson id or "" — the caller still
    owns note_turn, which also records rules merely APPLIED this turn."""
    active_id = ""
    # --- Self-learning: commit ONLY after an upper-level success -----------
    # The worker emits a lesson only for a clean run. The router adds what it
    # can observe (an answer really was produced, the user did not repeat) and
    # validates the rewrite against turns that were already answered well.
    if pending_lessons and reply:
        candidate = dict(pending_lessons[0])
        candidate.setdefault("lesson_id", str(uuid.uuid4()))
        check, why = lessons.validate(candidate, await lessons.successful_history())
        signals = {
            "error": error_emitted,
            "veto": bool(candidate.get("veto")),
            "sentence": bool(reply),
            "done": not error_emitted,
            "repeated": bool(repeated_lesson),
            "outcome": candidate.get("outcome") or {},
        }
        commit, why_commit = lessons.should_commit(signals)
        # `set_status` only PATCHes an existing Qdrant point; `save()` is the
        # sole creator of it (status=pending). Without this call a "committed"
        # rule lives only in the process cache and disappears on restart —
        # and a rejected one has no point to patch at all. Never raises.
        await lessons.save(candidate)
        if check and commit:
            candidate["status"] = "active"
            await lessons.set_status(candidate["lesson_id"], "active", why)
            active_id = candidate["lesson_id"]
            logger.info("lesson applied: %r -> %r (%s)",
                        candidate["from_text"], candidate["to_text"], why)
        else:
            await lessons.set_status(
                candidate["lesson_id"], "rejected", why if not check else why_commit
            )
            logger.info("lesson rejected: %s / %s", why, why_commit)
            active_id = ""
    else:
        active_id = ""
    return active_id


async def _serve_easy_action(req, text, area_hint, hist, confidence,
                             reply_parts, pending_lessons, turn):
    """easy_action dispatch (extracted from _handle, wave 4.2): execute the
    resolved call; on failure emit the downgrade route event and hand the
    concrete blocker to L2 via turn["ctx"]."""
    # Resolved a second time (pure regex, no I/O): the pre-flight
    # already turned this branch off if the resolver said None.
    call = resolve_action(text, area_hint)
    outcome = await _execute_action(call, text, req.stream_name)
    # Three-tuple only when the on/off path could not settle on its first
    # read: the acknowledgement is spoken now and the verdict after the
    # remaining retries, so an unsettled device produces a short utterance
    # and then the truth rather than five seconds of silence.
    pending = outcome[2] if len(outcome) > 2 else None
    sentence, err = outcome[0], outcome[1]
    if sentence:
        # Log what the user will actually hear. A side effect that was
        # claimed but never performed is otherwise invisible: on
        # 04.10.2026 that is exactly how «Выключила» went out with the
        # lamp still on, and the router log showed a clean easy_action
        # with no error anywhere.
        logger.info("speaking: %r", sentence)
        reply_parts.append(sentence)
        yield _sse({"type": "sentence", "text": sentence})
        if pending is not None:
            moved, unmoved, unproven = await pending.settle()
            verdict = _on_off_verdict(moved, unmoved, unproven)
            if unproven:
                # Nothing to say, but the outcome is still knowable at
                # +185 s — and today it was not knowable at all, which is
                # how a working lamp was reported as unconfirmed.
                pending.verify_later()
            if verdict:
                logger.info("speaking: %r (confirmation)", verdict)
                reply_parts.append(verdict)
                yield _sse({"type": "sentence", "text": verdict})
    else:
        # Side-effect failed (no matching entity, INVALID_AREA,
        # offline device...) -> escalate with the concrete error
        # rather than lie to the user. L2 gets the context so it
        # can correct the call instead of blind-repeating it.
        err_text = _err_text(err)
        clarify = err.get("clarify") if isinstance(err, dict) else None
        if clarify:
            # One question beats an expert turn: the user names the room and
            # the next utterance resolves deterministically (23.12.2026).
            logger.info("speaking: %r (clarify instead of L2)", clarify)
            reply_parts.append(clarify)
            yield _sse({"type": "sentence", "text": clarify})
            return
        logger.warning(
            "HA call failed (%s): %s — escalating", call.tool, err_text
        )
        yield _sse({"type": "route", "route": "complex_logic",
                    "confidence": round(confidence, 3),
                    "reason": f"ha_call_failed:{err_text[:160]}"})
        turn["route"] = "complex_logic"
        turn["ctx"] = (
            f"Попытка в Home Assistant не удалась: инструмент {call.tool} "
            f"с аргументами {call.args} вернул ошибку: {err_text}."
        )
        if isinstance(err, dict) and err.get("done"):
            turn["ctx"] += (
                f" Уже подтверждённо выполнено (не повторяй эти вызовы): "
                f"{err['done']}."
            )
        if call.args.get("area"):
            turn["ctx"] += (
                f" Комната в Home Assistant называется "
                f"«{call.args['area']}» — используй это имя, не переводи."
            )
        if call.tool.startswith("media__"):
            # The MCP intent name is meaningless to L2 — it does not
            # speak `media__*` at all, and its own tool is media_control.
            # Handing over the resolved room and the service keeps the
            # retry deterministic instead of a re-invention.
            turn["ctx"] += (
                " Управление плеером в Home Assistant идёт через тул "
                "media_control (не через ha_action): действие "
                f"{call.tool.split('__', 1)[1]},"
                + (f" комната «{call.args['area']}»" if call.args.get("area")
                   else " комната не названа")
                + (f", устройство «{call.hint}»" if call.hint else "")
                + "."
            )
        if "ASSISTANT" in err_text:
            turn["ctx"] += (
                " Причина ASSISTANT — устройство не открыто голосовому "
                "ассистенту: голосом им управлять нельзя, прямо скажи "
                "об этом."
            )
        turn["ctx"] += (
            " Не повторяй отклонённый вызов один в один и не обещай "
            "выполнение без подтверждённого результата тула: либо "
            "попробуй иначе, либо прямо сообщи, что не получилось."
        )
        async for chunk in _run_worker(
            text, req.session_id, req.stream_name, context=turn["ctx"], hist=hist,
            lessons_out=pending_lessons,
        ):
            if chunk.get("type") == "sentence" and chunk.get("text"):
                reply_parts.append(chunk["text"])
            yield _sse(chunk)



async def _serve_easy_query(req, text, area_hint, hist, confidence,
                            reply_parts, pending_lessons, turn):
    """easy_query dispatch (extracted from _handle, wave 4.2): datetime /
    weather / state answers, else downgrade to complex_logic."""
    # Same double-resolve pattern as easy_action (pure, cheap).
    q = resolve_query(text, area_hint)
    sentence = None
    emitted = False  # weather streams its own sentences
    # Three kinds, answered deterministically where possible:
    # datetime (HA-side tool), weather (open-meteo -> Hermes chain),
    # state (live registry lookup with a binding area).
    if q.kind == "datetime":
        # Clock lives in HA, not in this container — timezone and DST
        # are already correct there. On failure `sentence` stays None
        # and the common unresolved branch escalates to L2.
        res = await ha.call_tool("llm__GetDateTime", {})
        if res.get("ok"):
            sentence = _datetime_phrase(res.get("result"), q.mode)
    elif q.kind == "weather":
        # Hybrid chain (25.09.2026): open-meteo builds the forecast
        # deterministically (instant, cannot invent dates); Hermes L3
        # is the knowledge fallback; if it also says nothing, fall
        # through to the shared query_unresolved -> complex_logic
        # escalation below — every level gets its chance in order.
        parts = await weather.weather_sentences(text)
        if not parts:
            try:
                # (s, _emo): the weather fallback's own text is
                # deterministic/factual — the Hermes failover's
                # emotion tag is not needed here, and `parts` is a
                # plain-string list consumed without emotion below.
                async for s, _emo in chat_proxy.stream_hermes(text):
                    parts.append(s)
            except Exception as e:
                logger.warning("weather hermes fallback failed: %s", e)
        for s in parts:
            emitted = True
            reply_parts.append(s)
            yield _sse({"type": "sentence", "text": s})
    elif q.kind == "state":
        states = await ha.get_states()
        area = q.args.get("area")
        hint = q.entity_hint
        # Area is binding: never answer with another room's sensor.
        # (area=None -> unconstrained global match; a room that was
        # named — explicitly or via the satellite default — narrows it.)
        # `domain` ranks a real device above a same-hint helper entity
        # (vacuum.* over update.vacuum_card_update); `label` is the RU
        # device word spoken instead of the latin friendly name.
        ent = find_entity(
            states, hint, area,
            domain=q.args.get("domain"),
            device=q.args.get("device"),
        )
        # A named device is not in the speaker's room. The fallback
        # below ignores the hint and takes the first sensor in the
        # area, which answered a battery question with the room's
        # thermometer (23.11.2026). Never apply it to a device read.
        if (
            ent is None
            and area
            and q.args.get("domain")
            and not q.args.get("device")
        ):
            # A DOMAIN + ROOM query the names cannot answer: no entity
            # id carries «Living Room», so find_entity filtered the
            # player out and «что сейчас играет в гостиной» answered
            # «Не нашла такого устройства» while the TV was playing
            # (field check 03.10.2026). The area REGISTRY is the
            # authoritative second source — same shape as the ha_read
            # fix on the worker side.
            area_map = await ha.get_entity_areas()
            states_by_domain = await ha.get_states_by_domain()
            wanted = {d.lower() for d in q.args["domain"]}

            for d in wanted:
                if d not in states_by_domain:
                    continue
                for e in states_by_domain[d]:
                    eid = str(e.get("entity_id", ""))
                    if str(e.get("state", "")).lower() in (
                            "unavailable", "unknown"):
                        continue
                    if area_map.get(eid) == area or (
                            area in str(area_map.get(eid, "")).lower()):
                        ent = e
                        break
                if ent:
                    break
        if ent is not None:
            sentence = describe_entity(
                ent, area, label=q.args.get("label", "")
            )
        elif states and hint:
            # The registry is loaded but the hint matches nothing in
            # RU or EN: deterministic truth from the source of record.
            # (Escalating here lets free models hallucinate a confident
            # «да» — verified twice during E2E.) `missing` is the
            # resolver's wording for the case where the DEVICE is known
            # and it is the reading that does not exist («заряд
            # чайника»): the generic sentence would deny a device that
            # sits right there in the registry.
            sentence = (
                q.args.get("missing")
                or "Не нашла такого устройства. Может, уточните название?"
            )
    if emitted:
        pass  # already streamed above
    elif sentence:
        reply_parts.append(sentence)
        yield _sse({"type": "sentence", "text": sentence})
    else:
        # Nothing speakable at any step: emit a SECOND route event
        # downgrading to complex_logic (the self-healing retry the
        # caller expects) and hand the text to L2 unchanged.
        logger.info("query unresolved -> complex_logic: %r", text[:80])
        yield _sse({"type": "route", "route": "complex_logic",
                    "confidence": round(confidence, 3),
                    "reason": "query_unresolved"})
        turn["route"] = "complex_logic"
        spoken = False
        async for chunk in _run_worker(
            text, req.session_id, req.stream_name, context=turn["ctx"], hist=hist,
            lessons_out=pending_lessons,
        ):
            if chunk.get("type") == "sentence" and chunk.get("text"):
                reply_parts.append(chunk["text"])
                spoken = True
            yield _sse(chunk)
        if is_question_shape(text) and not spoken:
            async for ev in _hermes_answer_events(text, req):
                if ev.get("type") == "sentence" and ev.get("text"):
                    reply_parts.append(ev["text"])
                yield _sse(ev)



async def _serve_expert(req, text, route, knowledge, stt_suspect,
                        direct_download, reply_parts):
    """general_qa/expert dispatch (extracted from _handle, wave 4.2): direct
    download first when parsed, else the chat proxy stream."""
    # expert=True flips the failover order inside stream_chat
    # (Hermes-first). `knowledge` swaps the diagnostics persona for
    # the general-knowledge one — set ONLY by the two resolver-side
    # knowledge redirects above, never by the classifier's own
    # expert verdict (that one stays diagnostics). No HA
    # side-effects are possible on this path.
    # The emotion tag travels as a STRUCTURED FIELD on the event —
    # the gateway maps sad/angry -> slower playback (emotion ->
    # speed in backends.py); the tag itself never reaches the text.
    # A parseable download request goes straight to the service that
    # adds the torrent. The factual sentence still waits for the add
    # (27.11.2026 decision); an immediate «Пытаюсь скачать.» only says
    # the request was heard, never that anything was downloaded.
    direct_ok = False
    if direct_download is not None:
        ack = _DOWNLOAD_ACK
        reply_parts.append(ack)
        yield _sse({"type": "sentence", "text": ack})
        # The browser call takes 1-4 min. Wait on a SHIELDED task so
        # a timeout cancels only the wait, not the add, and emit a
        # silent keepalive each interval — the gateway's sock_read
        # is 60 s and must not speak an apology mid-download.
        task = asyncio.create_task(
            download.search_and_download(direct_download)
        )
        while not task.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=EXPERT_KEEPALIVE_S
                )
            except asyncio.TimeoutError:
                yield _sse({"type": "keepalive"})
                continue
        try:
            added = task.result()
        except Exception as e:
            logger.warning("direct download crashed: %s", e)
            added = download.UNKNOWN
        if added is download.UNKNOWN:
            # The add may already have happened — never send this
            # text to Hermes again, or the torrent is added twice.
            sentence = "Не удалось подтвердить добавление в закачки."
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})
            direct_ok = True
        elif added is download.UNREACHABLE:
            # Nothing was submitted and nothing answered: no search
            # ever happened, so «не нашла релиза» would assert a
            # outcome nobody established (13.12.2026 wave 1.8).
            sentence = "Не удалось связаться с сервером скачивания."
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})
            direct_ok = True
        elif added is not None:
            sentence = download.confirmation_sentence(direct_download, added)
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})
            direct_ok = True
        else:
            # A definite refusal is a fact, not a task for Hermes. The
            # tool-agent path guessed a title from earlier turns and
            # narrated every step — one sentence is enough here.
            sentence = "Не нашла подходящего релиза."
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})
            direct_ok = True
    if not direct_ok:
        async for ev in _chat_events_with_keepalive(
            text, expert=(route == "expert"), knowledge=knowledge,
            persona=req.persona, stt_suspect=stt_suspect,
        ):
            if ev.get("type") == "keepalive":
                yield _sse(ev)
                continue
            s, emo = ev.get("text", ""), ev.get("emotion") or ""
            reply_parts.append(s)
            sentence_ev = {"type": "sentence", "text": s}
            if emo:
                sentence_ev["emotion"] = emo
            yield _sse(sentence_ev)
        if stt_suspect:
            # LAST sentence: the camera opens its follow-up window after
            # the sentence that asks the user to repeat, so the correction
            # lands after the whole answer has finished sounding.
            logger.info("speaking: %r (STT suspect)", _STT_SUSPECT_ACK[:60])
            reply_parts.append(_STT_SUSPECT_ACK)
            yield _sse({"type": "sentence", "text": _STT_SUSPECT_ACK})



async def _serve_complex(req, text, hist, reply_parts, pending_lessons, turn):
    """complex_logic dispatch (extracted from _handle, wave 4.2): stream the
    L2 worker; a chunk-level error marks turn["error"] so lessons cannot
    commit on a failed run."""
    spoken = False
    async for chunk in _run_worker(
        text, req.session_id, req.stream_name, context=turn["ctx"], hist=hist,
        lessons_out=pending_lessons,
    ):
        # Heartbeats are forwarded for UX but only sentences are
        # remembered (memory stores what the user actually heard).
        if chunk.get("type") == "sentence" and chunk.get("text"):
            reply_parts.append(chunk["text"])
            spoken = True
        if chunk.get("type") == "error":
            # A worker error AFTER a spoken sentence (ack + lesson)
            # is still an errored turn for the lesson signals —
            # before, only the outer except set this, so such a
            # lesson committed on a failed run (13.12.2026).
            turn["error"] = True
        yield _sse(chunk)
    # A question must never end in silence because the tool agent had
    # nothing to say: escalate upward to Hermes, which can answer it.
    if is_question_shape(text) and not spoken:
        async for ev in _hermes_answer_events(text, req):
            if ev.get("type") == "sentence" and ev.get("text"):
                reply_parts.append(ev["text"])
            yield _sse(ev)



async def _handle(req: RouteRequest):
    """Async generator of router SSE events for one request.

    Event order: one `route` event (possibly re-emitted as `complex_logic`
    after an escalation), zero or more `sentence`/`progress` events, then a
    final `done` carrying the *effective* route and elapsed seconds. Even an
    unhandled handler exception produces an `error` event and still reaches
    `done` — the caller must never be left waiting on a silent stream.

    `reply_parts` accumulates only what the user will actually hear (no
    progress heartbeats) and is written to memory right before `done`.
    """
    t0 = time.monotonic()
    # Whether this turn ended cleanly is observable here, not in the worker:
    # a worker can yield a sentence AND a lesson and still time out afterwards.
    error_emitted = False
    raw_text = (req.text or "").strip()
    text, learned_id = lessons.rewrite(raw_text)
    stream_key = req.stream_name or req.session_id
    repeated_lesson = lessons.is_repeat(stream_key, raw_text)
    if repeated_lesson:
        # The user had to say the same thing again: whatever we taught last
        # time did not work. Quarantine it instead of teaching it again.
        asyncio.create_task(
            lessons.set_status(repeated_lesson, "failed", "the request was repeated")
        )
    # A `lesson` event from L2 is held here until this turn's success is known.
    pending_lessons: list[dict] = []
    # Everything speakable across all branches; feeds the fire-and-forget
    # memory write (route metadata + what was really said).
    reply_parts: list[str] = []

    if not text:
        # STT can produce an empty string; answer immediately instead of
        # letting classify() burn an embedding round-trip on nothing.
        yield _sse({"type": "error", "message": "empty_text"})
        return

    if not strip_wake_words(text):
        # A bare wake word is a wake, not a request: answer at once instead
        # of spending a minute in L2/L3 (measured 21.12.2026: 87 s on a lone
        # «компьютер» routed to the expert).
        logger.info("wake-only utterance %r -> short answer", text[:40])
        yield _sse({"type": "sentence", "text": "Слушаю."})
        yield _sse(
            {"type": "done", "route": "wake_only",
             "elapsed": round(time.monotonic() - t0, 2)}
        )
        return

    (text, route, confidence, reason, question_to_expert, vacuum_call,
     scale_call, calc_call, nvr_call) = await _classify_turn(req, text)

    # --- Escalation hooks before emitting the route event
    # The resolvers are pure and cheap (regex only), so they run HERE as a
    # pre-flight: a downgrade is visible in the very first route event and
    # the caller never sees an easy_* verdict it would have to roll back.
    # `ctx` explains to L2 WHY L1 could not answer itself and `hist` holds the
    # last finished turns of this satellite; every worker call below passes
    # both, because a bare utterance made the model guess a device name and a
    # pronoun a whole room (field case 28.09.2026).
    (text, route, reason, ctx, hist, area_hint, knowledge,
     question_to_expert, call, q, direct_download, clarify_verb,
     stt_suspect) = _preflight_turn(
        req, text, route, reason, question_to_expert
    )

    # The (usually single) route event:
    # caller can log/telemetry the verdict immediately.
    yield _sse(
        {"type": "route", "route": route, "confidence": round(confidence, 3),
         "reason": reason}
    )

    try:
        # --- verbless device phrase: ask, never guess --------------------
        turn = {"route": route, "ctx": ctx, "error": error_emitted}
        if clarify_verb:
            # Gender/honorific are applied by dobbi_style in route_ep, the one
            # place all sentences pass through. Keeping the neutral sentence
            # here avoids a second, drifting copy of the character rules.
            sentence = _VERB_CLARIFY
            logger.info("speaking: %r (verb missing, no L2)", sentence)
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})

        # --- easy_action: HA MCP intent call ------------------------------
        elif route == "easy_action":
            async for ev in _serve_easy_action(req, text, area_hint, hist, confidence, reply_parts, pending_lessons, turn):
                yield ev
        # --- scale: fresh reading, or a guarded + verified tare -----------
        elif route == "scale":
            kind = {
                "scale_weight": "weight", "scale_tare": "tare",
                "scale_percent": "percent",
            }.get(reason, "weight")
            sentence = await scale.handle(
                kind, percent=(scale_call.percent if scale_call else 0.0)
            )
            logger.info("speaking: %r", sentence)
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})

        # --- calc: pure arithmetic, evaluated before the classifier ---------
        elif route == "calc":
            sentence = calc.sentence(calc_call.value)
            logger.info("speaking: %r", sentence)
            reply_parts.append(sentence)
            yield _sse({"type": "sentence", "text": sentence})

        # --- nvr: cameras, faces, watch tasks over the NVR MCP ---------------
        elif route == "nvr":
            rich = await nvr.handle_image(nvr_call, from_room=req.stream_name)
            sentence = rich.get("sentence") or ""
            if rich.get("call_action"):
                yield _sse({"type": "call_action", **rich["call_action"]})
            if rich.get("call"):
                # The gateway owns the SIP lines' execution: the router only
                # resolved which two extensions to connect.
                yield _sse({"type": "call", **rich["call"],
                            "sentence": sentence})
            if rich.get("image"):
                # The screen can only fetch a URL, so the gateway hosts the
                # JPEG and shows it; the sentence is the spoken caption.
                yield _sse({"type": "image",
                            "mime": rich.get("mime") or "image/jpeg",
                            "caption": sentence, "data": rich["image"]})
            if rich.get("link"):
                # Video cannot play on the satellite: the gateway delivers
                # the link to the speaker's Telegram instead.
                yield _sse({"type": "link", "url": rich["link"],
                            "title": rich.get("link_title") or ""})
            if sentence:
                logger.info("speaking: %r", sentence)
                reply_parts.append(sentence)
                yield _sse({"type": "sentence", "text": sentence})

        # --- easy_query: states/history/datetime --------------------------
        elif route == "easy_query":
            async for ev in _serve_easy_query(req, text, area_hint, hist, confidence, reply_parts, pending_lessons, turn):
                yield ev
        # --- general_qa / expert: chat proxy ------------------------------
        elif route in ("general_qa", "expert"):
            async for ev in _serve_expert(req, text, route, knowledge, stt_suspect, direct_download, reply_parts):
                yield ev
        # --- complex_logic: L2 CodeAgent ----------------------------------
        else:
            async for ev in _serve_complex(req, text, hist, reply_parts, pending_lessons, turn):
                yield ev
        route = turn["route"]
        ctx = turn["ctx"]
        error_emitted = turn["error"]
    except Exception as e:
        # Any handler failure degrades to an error event + done instead of a
        # hung stream — a voice turn must always terminate.
        logger.exception("route handler failed")
        error_emitted = True
        yield _sse({"type": "error", "message": str(e)[:300]})

    # --- P4: fire-and-forget memory write (before the final yield so a
    # client disconnect at `done` cannot skip it) --------------------------
    reply = " ".join(reply_parts)
    if reply:
        # Short-term ring FIRST (sync, in-process): the next turn of this
        # satellite must see this one even if the Qdrant write below fails.
        history.push(stream_key, raw_text, reply)
        asyncio.create_task(
            memory.save_turn(
                raw_text, reply, route, confidence, req.session_id, req.stream_name
            )
        )
    active_id = await _commit_turn_lessons(
        pending_lessons, reply, error_emitted, repeated_lesson
    )
    # Remember the id that was ACTUALLY used on this turn:
    # applied an existing rule has no `active_id`, but the user repeating the
    # same words must still quarantine that applied rule. A freshly committed
    # rule takes precedence over one that was applied.
    lessons.note_turn(stream_key, raw_text, active_id or learned_id or "")

    yield _sse(
        {"type": "done", "route": route,
         "elapsed": round(time.monotonic() - t0, 2)}
    )


@app.post("/route")
async def route_ep(req: RouteRequest):
    """Main SSE endpoint (the one main.py calls for every voice turn).

    Returns a StreamingResponse over the `_handle` generator; no auth on
    port 8091 is a deliberate LAN-only decision (see module header).
    """
    async def _styled(req: RouteRequest):
        """One choke point for Добби's wording. The device action has already
        happened by the time these events are emitted — styling is cosmetic.

        `_handle` yields complete SSE LINES (`data: {...}\\n\\n`), not dicts, so
        the event is parsed and re-serialized with the SAME `_sse` helper —
        the wire contract must stay byte-identical for every other event.
        """
        async for event in _handle(req):
            if (
                getattr(req, "persona", "") == "dobbi"
                and isinstance(event, str)
                and event.startswith("data: ")
            ):
                try:
                    obj = json.loads(event[6:].strip())
                except Exception:
                    yield event
                    continue
                if obj.get("type") == "sentence" and obj.get("text"):
                    obj["text"] = dobbi_style(
                        obj["text"], getattr(req, "honorific", "")
                    )
                    event = _sse(obj)
            yield event

    return StreamingResponse(
        _styled(req),
        media_type="text/event-stream",
        # no-cache + X-Accel-Buffering=no: any proxy/buffer in between would
        # hold sentences back and turn a streaming answer into a burst.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/weather")
async def weather_ep(text: str = ""):
    """Deterministic forecast for L2 (smolagents weather_forecast tool).

    Same open-meteo chain the easy_query weather branch uses — the worker
    calls this instead of duplicating WMO codes/coordinates logic. Empty
    sentences = upstream failed: the tool must report «не смог получить»
    rather than guess (L2 hallucinated a forecast on 25.09 before this).
    """
    parts = await weather.weather_sentences(text)
    return {"sentences": parts, "ok": bool(parts)}


@app.get("/health")
async def health():
    """Liveness probe for compose/monitoring and manual checks.

    `classifier_warmed` distinguishes "up but degrading to L2 on every turn"
    from "fully functional"; `routes` is read from the classifier module at
    call time so a routes change needs no restart of this handler.
    """
    return {
        "status": "ok",
        "classifier_warmed": classifier.warmed,
        "routes": list(__import__("classifier").ROUTES.keys()),
    }
