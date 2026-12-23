# =====================================================================================
# VOICE GATEWAY — main.py
# =====================================================================================
#
# PURPOSE
#   FastAPI gateway for the smart-home voice stack. It terminates the WebSocket of
#   every ESP32 satellite speaker, ingests their Opus audio, runs server-side VAD +
#   STT, forwards the recognised text into the LLM cascade and streams the spoken
#   answer back as Opus frames. It also serves the operator web UI
#   (templates/index.html), the REST/OTA API used by the firmware, and starts one
#   go2rtc camera session per configured stream (openWakeWord + camera TTS live in
#   camera_client.py).
#
# CASCADE PLACEMENT (this file is the gateway level below the router)
#   ESP32 satellite (device-side wake word, Opus capture)
#        |  WebSocket "/" : binary Opus frames + JSON control events
#        v
#   THIS FILE — silero VAD -> STT (WHISPER_URL) -> speaker ID -> backend dispatch
#        |  LLM_BACKEND=cascade : backends.CascadeBackend -> jev-router (L1,
#        |      ROUTER_URL, default :8091, SSE POST /route) -> smolagents-worker
#        |      (L2 smolagents CodeAgent on a free LLM) -> Hermes (L3 expert)
#        |      -> Home Assistant through MCP tools
#        |  LLM_BACKEND=hermes : backends.HermesBackend -> Hermes (L3) HTTP API
#        |      directly, skipping L1/L2
#        |  LLM_BACKEND=nanobot (default) : legacy backends.NanobotBackend -> the
#        |      Nanobot WebSocket brain (kept for compatibility)
#        v
#   TTS (TTS_URL, OpenAI-compatible) -> pydub resample -> Opus -> satellite speaker
#
# MAIN ENTRY POINTS
#   __main__            uvicorn.run(app, host 0.0.0.0, port 18792, ws_ping disabled —
#                       liveness is the manual ping/pong implemented in voice_ws()).
#   app (FastAPI)       also imported directly by tests (test_ota_auth, test_main).
#   on_startup/shutdown start/stop the go2rtc camera sessions.
#   voice_ws()          the satellite WebSocket; owns per-device session state.
#
# END-TO-END REQUEST / AUDIO LIFECYCLE
#   1. Auth + connect: voice_ws() checks ?token= or "Authorization: Bearer" against
#      DEVICE_TOKEN (legacy NANOBOT_TOKEN) with a constant-time compare, accepts, allocates a session_id
#      and a fresh per-session `state` dict (status IDLE), replies `hello` with the
#      audio contract (Opus 16 kHz mono, 60 ms frames) and asks the device for its
#      MCP tool list (tools/list, id 999).
#   2. Wake: device-side wake word -> JSON `listen:start` -> status LISTENING,
#      buffers cleared, VAD reset, screen 100% (ignored during the TTS cooldown so
#      the tail of our own playback cannot re-trigger us).
#   3. Capture: each binary WS message is one 60 ms Opus frame (v1 = raw,
#      v2 = 16-byte header, v3 = 4-byte header); decoded to PCM16@16k and scored by
#      VadEngine (Silero ONNX + adaptive energy floor) for the silence counter.
#   4. Cut: device `listen:stop` or server-side VAD (>VAD_SILENCE_FRAMES quiet
#      frames after real speech) -> status PROCESSING -> process_audio_and_send().
#   5. Gates: echo guard (camera_client.GLOBAL_TTS_UNTIL), min 15 frames,
#      ENERGY_THRESHOLD / MIN_SPEECH_RATIO, cross-device speaker lock — quiet or
#      noisy bursts never reach Whisper.
#   6. STT + identity: pack_ogg() then one round of parallel POSTs to WHISPER_URL
#      and SPEAKER_ID_URL; is_valid_text() (audio_utils.py) filters hallucinations
#      and mic echoes of our own TTS.
#   7. Dispatch: _handle_successful_transcription() echoes the text to the device
#      (`stt` event) and then either _dispatch_hermes() (cascade/hermes backends)
#      or the legacy Nanobot WS path; a WATCHDOG_TIMEOUT timer apologises and
#      re-opens the mic when the upstream AI stalls.
#   8. Speak-back: sentences land on an asyncio.Queue -> _hermes_player_task()
#      (sentence N+1 is synthesised while N plays) -> stream_tts_pcm() -> pydub ->
#      PCM 16 kHz mono -> Opus frames paced in real time -> device, bracketed by
#      `tts start`/`tts stop` control events plus a 1.5 s VAD cooldown afterwards.
#   9. Turn end: the finaliser probes the spoken reply for a question (the
#      HAS_QUESTION_* regexes via _reply_has_question()) and returns the state
#      machine to LISTENING for an adaptive follow-up window —
#      STANDBY_TIMEOUT_QUESTION after a question (screen back to 100%, dialogue
#      mode) or STANDBY_TIMEOUT_STATEMENT after a statement. Both backends share
#      it: NanobotResponseHandler._finalize_response() (legacy) and
#      _finalize_turn_followup() (shared by both — the cascade/hermes path used
#      to drop straight to standby, so a question was never followed up).
#      activity_monitor_task()
#      runs that window's timer and finally calls reset_to_standby().
#
# WEB UI / REST API (HTTP Basic auth via ADMIN_USERNAME/ADMIN_PASSWORD, 5 req/min/IP)
#   GET    /                          operator dashboard (templates/index.html)
#   GET    /health                    liveness probe, unauthenticated
#   GET    /api/devices               live sessions: session_id, mac, status, last_text
#   GET    /api/devices/config        device DB (devices.json) merged with online status
#   POST   /api/devices/config        create device; PUT/DELETE .../{mac} update/remove
#   POST   /mcp/{session_id}          MCP JSON-RPC passthrough to a satellite
#                                     ("latest" resolves to the most recent session)
#   POST   /api/tts                   speak arbitrary text on a satellite session
#   POST   /api/camera/tts            speak text through a go2rtc camera session
#   GET    /api/firmware              current firmware metadata
#   POST   /api/firmware/upload       upload a .bin (size-capped by MAX_FIRMWARE_SIZE)
#   GET|POST /ota                     ESP32 OTA handshake: WS URL, access token, update URL
#   GET    /firmware/*                static firmware files (source for the OTA URL)
#   WS     /                          satellite audio/control channel (token-authenticated)
#
# CONFIG — read from the environment / .env only. The repository is PUBLIC: never
# hardcode IPs, passwords or tokens in this file.
#   Cascade : LLM_BACKEND, ROUTER_URL, ROUTER_ACK_DELAY, HERMES_API_URL, HERMES_API_KEY
#   Device  : DEVICE_TOKEN (alias: NANOBOT_TOKEN)
#   Legacy  : NANOBOT_WS_URL, NANOBOT_SESSION_SALT
#   Media   : WHISPER_URL, SPEAKER_ID_URL, TTS_URL, TTS_MODEL, TTS_VOICE, TTS_API_KEY
#   Telegram: TELEGRAM_BOT_TOKEN, TELEGRAM_ALLOWED_CHAT_IDS, TELEGRAM_REPLY_VOICE,
#             TELEGRAM_ALLOW_GROUPS, TELEGRAM_MAX_VOICE_S, TELEGRAM_TURN_TIMEOUT,
#             TELEGRAM_COOLDOWN_S, TELEGRAM_API_BASE — the token and the chat
#             allowlist live in .env.voice_gateway (docker-compose `env_file`,
#             gitignored), NOT in this public repo; empty token = source off,
#             empty allowlist = nobody is served.
#   Auth    : ADMIN_USERNAME, ADMIN_PASSWORD (>= 8 chars and != username — enforced
#             at import time, the module refuses to start otherwise)
#   Tuning  : VAD_SILENCE_FRAMES, ENERGY_THRESHOLD, MIN_SPEECH_RATIO, WATCHDOG_TIMEOUT,
#             STANDBY_TIMEOUT_QUESTION, STANDBY_TIMEOUT_STATEMENT, CHAT_ID_TTL,
#             LOG_TRANSCRIPTIONS, MAX_FIRMWARE_SIZE
#   Cameras : DISABLE_CAMERAS, CAMERA_STREAMS, GO2RTC_HOST, GO2RTC_PORT,
#             GO2RTC_SOURCE_URL[_<NAME>], GO2RTC_HEAL_STALLS, WAKE_WORD,
#             WAKE_WORD_MODEL, WAKE_WORD_MODEL_<NAME>
#   Unused here: THINKING_SOUND_PATH, VAD_ADAPTIVE (declared for compatibility).
#
# THREADS / ASYNC INTERPLAY
#   One asyncio event loop owns the process. Blocking work is pushed off-loop:
#   Silero ONNX inference, device-DB writes and firmware file writes go through
#   asyncio.to_thread(), the chat_id cache save through loop.run_in_executor().
#   Watchdogs and buffer-flush timers are loop.call_later() handles stored in the
#   session `state`. Every background task is registered in state["tasks"] by
#   create_tracked_task() and cancelled in the voice_ws() finally block, so a
#   dropped satellite leaves no orphan tasks behind. The cross-session registries
#   (active_sessions, session_states, mcp_futures, _active_speaker_lock) are plain
#   module-level dicts mutated only from the loop — no locks are needed because
#   there is a single writer.
#
# TELEGRAM SOURCE (third request source, optional)
#   telegram_client.py polls the Bot API in one long-lived asyncio task started
#   in on_startup() and cancelled in on_shutdown() — same loop, no webhook, no
#   extra port. A turn is: voice note -> fetch_transcription() ->
#   llm_backend.generate_response() (the SAME backend object the devices use)
#   -> streamed text via editMessageText (+ optional TTS voice note through
#   synthesize_tts_mp3 -> ffmpeg ogg/opus). Deliberately NOT wired into the
#   device state machine: no wake word, VAD, echo guard or watchdog applies to
#   someone speaking into a phone — only TELEGRAM_TURN_TIMEOUT caps the turn.
#   Helpers are INJECTED into build_telegram_bot() (this module imports
#   telegram_client, never the other way round — that would be a cycle).
#
# KNOWN GOTCHAS / TODOs
#   * During a gateway restart a single `ERROR ... Error in device websocket loop`
#     line (old process logged it as voice_ws:1961) is a benign artifact of the
#     satellite connection dropping mid-shutdown, not a regression.
#   * camera_client.py (2683 lines) is a sibling module that reuses VadEngine,
#     pack_ogg and the TTS backends for go2rtc cameras; it is edited elsewhere —
#     this file only imports it (see start_camera_sessions()).
# =====================================================================================

import asyncio
import json
import os
import sys
import time
import uuid
import re
import base64
import glob
import socket
import subprocess
import tempfile
import faulthandler
import hashlib
import threading
import aiohttp
import secrets
import numpy as np
import onnxruntime as ort
import opuslib
import ami_events
import ari_client
import ari_media
import identity_client
from loguru import logger
from dataclasses import dataclass
from fastapi import (
    FastAPI,
    Request,
    Form,
    WebSocket,
    HTTPException,
    UploadFile,
    File,
    Depends,
)
from fastapi.responses import HTMLResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import limits
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import camera_client
from audio_utils import decode_mp3_to_pcm, env_float, env_int, pack_ogg, is_valid_text
from camera_client import CameraSession, CameraConfig
import backends
import providers
import face_greeting
import face_events
import voice_mcp
import nvr_events
import nvr_voice_config

# ==========================================
# CONFIGURATION & ENVIRONMENT VARIABLES
# Backend selection: one env var switches the whole reply path between the
# three-level cascade (L1 router / L2 CodeAgent / L3 Hermes), a direct Hermes
# call, OpenCode and the legacy Nanobot WebSocket. Read at import time only —
# flipping LLM_BACKEND requires a restart (the global `llm_backend` below is
# built once). Default when unset: cascade (the L1/L2 module path — a router
# that is not there degrades to the spoken apology, never to a hang).
LLM_BACKEND = os.getenv("LLM_BACKEND", "cascade").lower()
# Optional SECOND brain for the «добби» wake word. Empty = every word uses the
# normal backend (byte-for-byte old behaviour). Chosen once at import, like the
# primary backend; the choice is made per TURN from `CameraSession._wake_kind`.
LLM_BACKEND_DOBBI = os.getenv("LLM_BACKEND_DOBBI", "").lower()
# Hermes (L3) HTTP API — used when LLM_BACKEND=hermes. Defaults are overridable
# from .env; never hardcode credentials here (public repo).
# Empty = the OpenAI-compatible backend is unusable: selecting it fails at
# startup with a named error, and the default (cascade) never reads it.
HERMES_API_URL = os.getenv("HERMES_API_URL", "")
HERMES_API_KEY = os.getenv("HERMES_API_KEY", "")
# Model name for the OpenAI-compatible backend (LLM_BACKEND=openai|hermes|agent).
# Empty = backend default (HERMES_MODEL env, else the historical default).
LLM_MODEL = os.getenv("LLM_MODEL", "") or os.getenv("HERMES_MODEL", "")
# OpenCode server backend (LLM_BACKEND=opencode): `opencode serve` HTTP API.
# URL defaults to the serve convention (port 4096); password is the server's
# basic-auth password (OPENCODE_SERVER_PASSWORD is the server's own name).
# OPENCODE_MODEL is 'providerID/modelID'; OPENCODE_AGENT picks a server-side
# agent id (empty = server default agent).
OPENCODE_URL = os.getenv("OPENCODE_URL", "http://127.0.0.1:4096")
OPENCODE_PASSWORD = os.getenv("OPENCODE_PASSWORD", "") or os.getenv(
    "OPENCODE_SERVER_PASSWORD", ""
)
OPENCODE_MODEL = os.getenv("OPENCODE_MODEL", "")
OPENCODE_AGENT = os.getenv("OPENCODE_AGENT", "")
OPENCODE_ACK_DELAY = env_float("OPENCODE_ACK_DELAY", 3.0)
# Cascade mode (LLM_BACKEND=cascade): jev-router SSE endpoint
# (jev-router = L1 of the cascade; it classifies the utterance and forwards to
# the L2 smolagents worker or the L3 Hermes expert.)
# Separate Bearer token for the face-greeting source. Deliberately NOT the
# admin Basic credentials (voiceadmin) and NOT MCP_TOKEN/Hermes' key: a leak of
# this one can only make the hallway say a greeting. Empty = fail closed.
FACE_GREETING_TOKEN = os.getenv("FACE_GREETING_TOKEN", "")
# The one room a real arrival is greeted in (the front door).
FACE_GREETING_ROOM = os.getenv("FACE_GREETING_ROOM", "entrance1")

ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8091")
# Seconds to wait before speaking the filler ack «Секунду, занимаюсь…» on a
# slow L1/L2 turn — cancelled as soon as the first real sentence arrives, so
# fast paths never hear it (see backends.CascadeBackend).
ROUTER_ACK_DELAY = env_float("ROUTER_ACK_DELAY", 3.0)
# Nanobot WebSocket (legacy default backend) — also used as the auth token for
# the satellite WebSocket in voice_ws() and as the OTA access_token.
# Empty = the legacy Nanobot backend is unusable (startup error if selected).
NANOBOT_WS_URL = os.getenv("NANOBOT_WS_URL", "").rstrip("/")
def resolve_device_token(env=None) -> str:
    """The satellite/OTA auth secret: neutral name first, legacy alias after.

    NANOBOT_TOKEN is a historical name from when the Nanobot assistant was the
    brain; that service is retired, the token is the gateway's own device
    credential. Both names are read so existing deployments keep working.

    With no mapping given it reads the process environment through os.getenv,
    the form scripts/check_env_wiring.py recognises as a real read; tests pass
    a dict instead.
    """
    if env is None:
        return os.getenv("DEVICE_TOKEN", "") or os.getenv("NANOBOT_TOKEN", "")
    return env.get("DEVICE_TOKEN", "") or env.get("NANOBOT_TOKEN", "")


DEVICE_TOKEN = resolve_device_token()
# Salt mixed into the deterministic per-MAC chat_id (make_chat_id) so session
# ids cannot be guessed from a device MAC alone.
NANOBOT_SESSION_SALT = os.getenv("NANOBOT_SESSION_SALT", "")
# Speaker-recognition service: POST multipart (file) -> {user_id, confidence}.
# Empty = speaker recognition disabled (identity falls back to the local
# honorific map; STT proceeds either way).
SPEAKER_ID_URL = os.getenv("SPEAKER_ID_URL", "")
# Last identity answer for the ESP32/Telegram speaker; identity is the source
# of truth when it is configured, HONORIFIC_MAP stays the Phase A fallback.
_last_honorific = ""
# Mirror of camera_client._honorific_from_identity: identity is the source of
# truth only when it actually answered for THIS utterance. A failure (incl.
# 429) clears it so the Phase A local map decides for the new engine uid and a
# stale address cannot leak into a different speaker's reply.
_honorific_from_identity = False
_identity_refresh_task = None

def _current_honorific(uid: str = "") -> str:
    """ESP32 mirror of camera_client._current_honorific().

    An honorific FROM identity is authoritative — including an empty one (the
    UI deliberately cleared it). After an identity failure the local Phase A
    map decides for the NEW engine uid; a stale identity answer must not
    address a different speaker.
    """
    if _honorific_from_identity:
        return str(_last_honorific or "")
    return honorific_for_person(uid)


def _build_llm_backend(name: str):
    """One backend factory for the primary brain and the optional «добби» brain.

    `openai`/`agent` are aliases of `hermes`: any OpenAI-compatible agent
    endpoint. An unknown non-empty name raises — a typo in prod env must
    fail at startup, not silently fall back to a different brain. Empty
    keeps the legacy Nanobot default."""
    name = (name or "").lower()
    # An explicitly empty value is the same as unset: the default backend.
    if name == "":
        name = "cascade"
    if name in ("hermes", "openai", "agent"):
        if not HERMES_API_URL:
            raise ValueError(
                "HERMES_API_URL is required for LLM_BACKEND=hermes|openai|agent"
            )
        logger.info(f"🧠 LLM backend: OpenAI-compatible @ {HERMES_API_URL} model={LLM_MODEL or '(default)'}")
        return backends.HermesBackend(HERMES_API_URL, HERMES_API_KEY, model=LLM_MODEL)
    if name == "cascade":
        logger.info(f"🔀 LLM backend: Cascade @ {ROUTER_URL}")
        return backends.CascadeBackend(ROUTER_URL, ack_delay=ROUTER_ACK_DELAY)
    if name == "opencode":
        logger.info(
            f"🧠 LLM backend: OpenCode @ {OPENCODE_URL} "
            f"model={OPENCODE_MODEL or '(server default)'} agent={OPENCODE_AGENT or '(default)'}"
        )
        return backends.OpenCodeBackend(
            OPENCODE_URL, password=OPENCODE_PASSWORD, model=OPENCODE_MODEL,
            agent=OPENCODE_AGENT, ack_delay=OPENCODE_ACK_DELAY,
        )
    if name == "nanobot":
        if not NANOBOT_WS_URL:
            raise ValueError("NANOBOT_WS_URL is required for LLM_BACKEND=nanobot")
        logger.info(f"🤖 LLM backend: Nanobot @ {NANOBOT_WS_URL}")
        return backends.NanobotBackend(NANOBOT_WS_URL, DEVICE_TOKEN, NANOBOT_SESSION_SALT)
    raise ValueError(
        f"unknown LLM_BACKEND {name!r}: expected cascade|hermes|openai|agent|nanobot|opencode"
    )


# Global LLM backend (set at import; HermesBackend, CascadeBackend or NanobotBackend)
# Chosen once at import: every reply path (dispatch + camera sessions) reuses this
# object, so backend config changes need a container restart.
llm_backend = _build_llm_backend(LLM_BACKEND)

# OpenAI-compatible STT endpoint (speaches/whisper): multipart POST of the
# packed Ogg file -> {"text": ...}. language/model are set in fetch_transcription().
# Empty = no STT configured: the gateway still starts (devices, OTA, API) but
# a spoken command gets the logged no-op below instead of a call to nowhere.
WHISPER_URL = os.getenv("WHISPER_URL", "")

# OpenAI-compatible TTS endpoint (edge_tts sidecar): JSON in -> MP3 out.
# Empty = the legacy TTS path has no URL: a TTS_BACKEND preset (env-driven)
# or an explicit TTS_URL is required to speak. Unset speaks nothing rather
# than calling somebody else's host.
TTS_URL = os.getenv("TTS_URL", "")
TTS_MODEL = os.getenv("TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("TTS_VOICE", "ru-RU-SvetlanaNeural")
TTS_API_KEY = os.getenv("TTS_API_KEY", "")
# Streaming endpoint for LONG sentences (coqui /v1/audio/speech/stream).
# Empty => every sentence takes the whole-file path; the camera session
# falls back to it per sentence when the stream cannot start, so a typo
# here degrades to the old latency, never to silence.
TTS_STREAM_URL = os.getenv("TTS_STREAM_URL", "")

# --- Three switchable TTS backends (edge / coqui / silero) ------------------
# A preset rebinds the legacy TTS_* globals above, so every existing consumer
# keeps working unchanged: synthesize_tts_mp3 (ESP32 + Telegram) reads them at
# call time and start_camera_sessions() fills new CameraConfigs from them.
# Only coqui carries a stream_url — edge and silero are whole-file endpoints,
# and whole-file is also the stutter-free path (chunked bodies are consumed
# slower by the cameras' majestic: bytes x2.1, chunked x2.7..x5.2, 11.11.2026).
def _tts_presets_from_env() -> dict[str, dict[str, str]]:
    """Build the TTS presets from env: no LAN address is hardcoded anymore.

    URLs (and the coqui stream URL) come from TTS_<NAME>_URL /
    TTS_COQUI_STREAM_URL and default to empty — an unconfigured preset is
    refused by apply_tts_backend(). Voices/models keep neutral defaults
    (they name a voice inside the engine, not a host)."""
    return {
        "edge": {
            "url": os.getenv("TTS_EDGE_URL", ""),
            "stream_url": os.getenv("TTS_EDGE_STREAM_URL", ""),
            "voice": os.getenv("TTS_EDGE_VOICE", "ru-RU-SvetlanaNeural"),
            "model": os.getenv("TTS_EDGE_MODEL", "tts-1"),
        },
        "coqui": {
            "url": os.getenv("TTS_COQUI_URL", ""),
            "stream_url": os.getenv("TTS_COQUI_STREAM_URL", ""),
            "voice": os.getenv("TTS_COQUI_VOICE", "Zofija Kendrick"),
            "model": os.getenv(
                "TTS_COQUI_MODEL",
                "tts_models/multilingual/multi-dataset/xtts_v2",
            ),
        },
        "silero": {
            "url": os.getenv("TTS_SILERO_URL", ""),
            "stream_url": os.getenv("TTS_SILERO_STREAM_URL", ""),
            "voice": os.getenv("TTS_SILERO_VOICE", "baya"),
            "model": os.getenv("TTS_SILERO_MODEL", "v5_6_ru"),
        },
    }


TTS_BACKENDS: dict[str, dict[str, str]] = _tts_presets_from_env()
# Boot preset name. Empty/unset => the legacy env vars above win EXACTLY as
# before (zero regression when nobody switches); a name => the preset wins.
TTS_BACKEND = os.getenv("TTS_BACKEND", "")
TTS_BACKEND_ACTIVE = ""


def apply_tts_backend(name: str, voice: str | None = None) -> str:
    """Switch the TTS engine at runtime by rebinding the legacy globals.

    Rebinding is enough because both consumption paths read the globals at
    call time: synthesize_tts_mp3() for ESP32/Telegram, and the CameraConfig
    fill in start_camera_sessions() for every NEW session. LIVE camera
    sessions are updated in place below (tts_model is deliberately absent —
    the camera path hardcodes "tts-1", which every backend accepts or
    ignores; tts_api_key stays per-session too, all three backends tolerate
    a Bearer header).

    `voice` overrides the preset's speaker without losing which preset is
    active (e.g. silero + kseniya). An unknown `name` raises KeyError and
    changes NOTHING — callers turn that into a 404. A preset without a
    configured URL raises ValueError, also changing nothing.

    Returns the applied preset name.
    """
    global TTS_URL, TTS_MODEL, TTS_VOICE, TTS_STREAM_URL, TTS_BACKEND_ACTIVE
    preset = TTS_BACKENDS[name]  # KeyError on an unknown name: nothing changed
    if not preset["url"]:
        raise ValueError(
            f"TTS backend {name!r} has no URL configured; "
            f"set TTS_{name.upper()}_URL"
        )
    TTS_URL = preset["url"]
    TTS_MODEL = preset["model"]
    TTS_STREAM_URL = preset["stream_url"]
    TTS_VOICE = voice or preset["voice"]
    TTS_BACKEND_ACTIVE = name
    # Breaker state belongs to the OLD engine: a dead primary's cooldown
    # must not skip the newly selected one (13.12.2026 wave 2.3). The
    # singleton is defined further down; globals().get mirrors the
    # _camera_sessions handling below for boot-time application.
    globals()["_TTS_CHAIN"] = None
    # globals().get: boot application can run before _camera_sessions exists
    # (it is defined further down); at boot the list is empty anyway and new
    # sessions pick the preset up from the globals.
    for s in globals().get("_camera_sessions", []):
        s.tts_url = TTS_URL
        s.tts_voice = TTS_VOICE
        s.tts_stream_url = TTS_STREAM_URL
        # The Dobbi voice is Silero-only; keep the live backend flag in step so
        # switching to Coqui/edge cannot send them a 400 with that speaker.
        s.tts_backend = name
    logger.info(
        f"🔊 TTS backend -> {name} voice={TTS_VOICE!r} url={TTS_URL} "
        f"stream={'on' if TTS_STREAM_URL else 'off'} "
        f"({len(globals().get('_camera_sessions', []))} live session(s) updated)"
    )
    return name


def _boot_tts_backend() -> str:
    """Apply TTS_BACKEND once at boot. Empty => legacy envs win, no change."""
    if TTS_BACKEND:
        return apply_tts_backend(TTS_BACKEND)
    return ""


_boot_tts_backend()

# Web UI / REST API credentials. Both must be set or verify_auth() rejects every
# request with 401 "Authentication disabled".
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# Fail fast at import: a weak or identical password would otherwise only be
# discovered on the first login attempt (and the API would happily accept it).
if ADMIN_PASSWORD:
    if len(ADMIN_PASSWORD) < 8:
        raise ValueError(
            "ADMIN_PASSWORD must be at least 8 characters long for security reasons."
        )
    if ADMIN_PASSWORD == ADMIN_USERNAME:
        raise ValueError("ADMIN_PASSWORD cannot be the same as ADMIN_USERNAME.")

# Opt-in transcript logging: by default only redacted lengths are logged so
# spoken content stays out of the (shared) container logs.
LOG_TRANSCRIPTIONS = os.getenv("LOG_TRANSCRIPTIONS", "false").lower() == "true"

DB_FILE = "/app/config/devices.json"
# Server-side VAD: this many consecutive quiet frames cut the utterance.
VAD_SILENCE_FRAMES = env_int("VAD_SILENCE_FRAMES", 8)
# ESP32 utterance frame cap (~30 s at 60 ms/frame, 13.12.2026 wave 2.5):
# continuous "speech" (loud TV, stuck mic) reset the silence counter
# forever and grew state["frames"] without bound, never dispatching.
# The camera path has an equivalent max-duration cap.
_ESP32_MAX_FRAMES = 500
MAX_FIRMWARE_SIZE = env_int("MAX_FIRMWARE_SIZE", 10 * 1024 * 1024)
# Upstream AI silence limit: after this long without a reply, apologize + re-listen.
WATCHDOG_TIMEOUT = env_int("WATCHDOG_TIMEOUT", 90)
# Adaptive standby: keep the mic open longer after we asked the user a question
# (they need time to answer) than after a plain statement.
STANDBY_TIMEOUT_QUESTION = env_int("STANDBY_TIMEOUT_QUESTION", 30)
STANDBY_TIMEOUT_STATEMENT = env_int("STANDBY_TIMEOUT_STATEMENT", 10)
CHAT_ID_TTL = int(
    os.getenv("CHAT_ID_TTL", 604800)
)  # 7-day sliding window — Nanobot context lives a week
THINKING_SOUND_PATH = os.getenv("THINKING_SOUND_PATH", "")  # declared for compatibility; unused in this file

# VAD gates. ENERGY_THRESHOLD = mean RMS below which Whisper is skipped entirely;
# MIN_SPEECH_RATIO = share of frames Silero must call speech; VAD_ADAPTIVE is
# read for compatibility but not referenced further down.
ENERGY_THRESHOLD = env_float("ENERGY_THRESHOLD", 0.002)
MIN_SPEECH_RATIO = env_float("MIN_SPEECH_RATIO", 0.12)
VAD_ADAPTIVE = os.getenv("VAD_ADAPTIVE", "true").lower() == "true"

# Telegram source (telegram_client.py) — see the TELEGRAM SOURCE section in
# the header. The token and the chat allowlist come from .env.voice_gateway
# via the compose `env_file` (gitignored): an empty token disables the source
# entirely, an empty allowlist serves nobody (a leaked token must never buy
# access to the house by default).
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_ALLOWED_CHAT_IDS = {
    c.strip() for c in os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").split(",") if c.strip()
}
TELEGRAM_REPLY_VOICE = os.getenv("TELEGRAM_REPLY_VOICE", "true").lower() == "true"
TELEGRAM_ALLOW_GROUPS = os.getenv("TELEGRAM_ALLOW_GROUPS", "false").lower() == "true"
TELEGRAM_MAX_VOICE_S = env_int("TELEGRAM_MAX_VOICE_S", 60)
# Per-turn cap; mirrors the device paths' 120 s player wait_for.
TELEGRAM_TURN_TIMEOUT = env_int("TELEGRAM_TURN_TIMEOUT", 120)
TELEGRAM_COOLDOWN_S = env_float("TELEGRAM_COOLDOWN_S", 1.5)
TELEGRAM_API_BASE = os.getenv("TELEGRAM_API_BASE", "https://api.telegram.org")
# Per-chat prefs (/room binding, /voice toggle) persist next to devices.json.
TELEGRAM_STATE_FILE = os.path.join(os.path.dirname(DB_FILE), "telegram_chats.json")

# Shared helpers extracted to audio_utils.py (also reused by camera_client.py):
# pack_ogg() wraps the Opus frames into an Ogg container for the Whisper API,
# is_valid_text() rejects hallucinations and mic echoes of our own TTS.

# Telegram source module: imported here (main -> telegram_client) while the
# STT/TTS helpers below are injected INTO it at startup — never import main
# from telegram_client, that would close the cycle.
import telegram_client

# Hermes MCP server (proactive speech): same rule — voice_mcp must never
# import main. The live session list is handed over with set_sessions() in
# on_startup() instead.

# Fillers the user may say while deciding what to ask ("wait a second").
# _handle_successful_transcription() detects them in the transcript and only
# extends the listening window, so an utterance starting with a filler is not
# cut off mid-thought. NB: "momento" appears twice in the source (harmless).
HOLD_PHRASES = {
    "подожди",
    "мomento",
    "секундочку",
    "подожди-ка",
    "один момент",
    "мomento",
}

# Question detection driving the adaptive standby window — one implementation
# (_reply_has_question()) behind BOTH turn finalisers: the legacy
# NanobotResponseHandler._finalize_response() and the shared
# _finalize_turn_followup() that the cascade/hermes path calls.
# HAS_QUESTION_RE: does the reply end with "?" (ASCII or fullwidth "？").
HAS_QUESTION_RE = re.compile(r"[?？]\s*$")
# SENTENCE_END_RE: sentence boundary used by NanobotResponseHandler to cut the
# streaming LLM output into speakable chunks ('.', '!', '…'/ellipsis or newline).
SENTENCE_END_RE = re.compile(r"[.!?…](?:\s|$)|[\n]")
# HAS_QUESTION_WORDS_RE: Russian interrogatives and common imperatives — a reply
# phrased without a "?" still counts as a question so the mic stays open for the
# follow-up (applied case-insensitively to the whole reply text).
HAS_QUESTION_WORDS_RE = re.compile(
    r"\b(что|как|где|когда|почему|зачем|сколько|кто|какой|какая|какое|какие|чей|чья|чьё|чьи|куда|откуда|уточни|расскажи|напомни|объясни|повтори|скажи|покажи|подожди|помоги|ответь|напиши|сделай|включи|выключи|открой|закрой|дай|можешь|не знаю|не понимаю)\b",
    re.IGNORECASE,
)


def _reply_has_question(reply_text: str) -> bool:
    """Does the spoken reply ask something? Drives the follow-up window.

    Single source of truth for question detection, reached from both turn
    finalisers: the legacy NanobotResponseHandler._finalize_response() and the
    cascade/hermes path through the shared _finalize_turn_followup(). Keeping
    the verdict in one place is what makes the two backends behave identically
    (they used to diverge — the cascade path never looked at the reply at all
    and dropped straight to standby, so a question was never followed up).

    Args:
        reply_text: the FULL reply as spoken, already concatenated from the
            per-sentence accumulator; case is normalised here so callers may
            pass raw text.

    Returns:
        True when the reply ends with '?' (ASCII or fullwidth), contains the
        «повторите пожалуйста» apology, or matches any Russian interrogative /
        imperative of HAS_QUESTION_WORDS_RE — i.e. the mic should stay open
        for the answer instead of going to standby.
    """
    clean = reply_text.strip().lower()
    return (
        HAS_QUESTION_RE.search(clean) is not None
        or "повторите пожалуйста" in clean
        or HAS_QUESTION_WORDS_RE.search(clean) is not None
    )

SPEAKER_NAME_FILE = "/app/config/speaker_names.json"
# Dashboard-set display names, kept apart from the SpeakerID uid map: writing
# a name into the engine map made the People card claim a voice enrollment
# that never happened (phantom class, 2026-12-21).
DISPLAY_NAME_FILE = "/app/config/person_display_names.json"
HONORIFIC_FILE = "/app/config/person_honorifics.json"
# Telegram chat id -> person key. Deployment data, not code: the map is
# edited from the dashboard and persisted to TG_PERSON_FILE (gitignored),
# and an identity service can replace it entirely. The seed is empty so a
# fresh clone carries nobody's personal chat ids.
TG_PERSON_DEFAULTS = {}
TG_PERSON_FILE = "/app/config/telegram_people.json"


def load_telegram_people() -> dict:
    """Seed map overlaid with the dashboard-edited file (chat id -> person)."""
    try:
        with open(TG_PERSON_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Error loading telegram people: {e}")
    return dict(TG_PERSON_DEFAULTS)


TG_PERSON = load_telegram_people()


def load_honorifics() -> dict:
    """person key -> honorific (сэр / мэм). Missing file = no address at all,
    which is the safe direction: Добби drops the address rather than guessing."""
    try:
        with open(HONORIFIC_FILE) as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Error loading person honorifics: {e}")
        return {}


def _save_json(path: str, data: dict) -> None:
    """Atomic JSON write (tmp + rename): a crash mid-write must not leave a
    truncated people file that fails to load on next boot."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_speaker_names() -> dict:
    """Load the uid -> display-name map used when labelling speaker IDs.

    Returns:
        dict: {speaker_uid: human-readable name}. Returns {} if the file is
        missing or malformed — a missing names file must never prevent the
        gateway from starting, so every error is swallowed into a warning.
    """
    try:
        with open(SPEAKER_NAME_FILE) as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Error loading speaker names: {e}")
        return {}


# Snapshot taken once at import; speaker names change rarely, so the file is
# not re-read per utterance (edit requires a restart).
SPEAKER_NAME_MAP = load_speaker_names()


def load_display_names() -> dict:
    """Dashboard-set display names (person -> name), separate from the
    SpeakerID map. Missing file = no names beyond the engine's own."""
    try:
        with open(DISPLAY_NAME_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


DISPLAY_NAME_MAP = load_display_names()
# Voices the SpeakerID engine knew at boot. Dashboard edits must not grow
# this: only a real enrollment can, so `voice_enrolled` stays honest.
VOICE_UIDS = frozenset(SPEAKER_NAME_MAP)
HONORIFIC_MAP = load_honorifics()


def honorific_for_person(person: str) -> str:
    return str(HONORIFIC_MAP.get(str(person or "").lower(), "") or "")


def honorific_for_chat(chat: str) -> str:
    """Address for a Telegram chat. Identity is consulted at CALL time (its
    profile cache has a 30 s TTL), so an edit in the UI takes effect without
    recreating the gateway; the Phase A chat map is the fallback."""
    ident = identity_client.IDENTITY
    if ident is not None:
        try:
            person = ident.chat_map().get(str(chat).strip(), "")
            if person:
                # The honorific comes from the profile, NOT from the
                # import-time Phase A map — otherwise a UI edit never lands.
                return ident.honorific_for(person)
        except Exception as exc:
            logger.warning(f"identity chat map failed: {exc!r}")
    return honorific_for_person(TG_PERSON.get(str(chat).strip(), ""))


async def identity_refresh_loop(interval: float = 15.0):
    """Keep the identity profile cache warm so UI edits reach every source.

    The client refuses to refetch inside its 30 s TTL, so polling at half that
    costs one small GET per interval and never blocks a turn. Failures are
    logged; the last good cache keeps serving.
    """
    while True:
        try:
            await identity_client.IDENTITY.profiles()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"identity profile refresh failed: {exc!r}")
        await asyncio.sleep(interval)


# chat_id -> {chat_id, ts} cache: keeps each satellite's Nanobot conversation
# context across reconnects and container rebuilds (persists to JSON on disk).
CHAT_ID_CACHE = {}
CHAT_ID_CACHE_FILE = "/app/config/chat_id_cache.json"


def load_chat_id_cache():
    """Loads chat_id cache from disk (survives container rebuild).

    Side effects: replaces the module-level CHAT_ID_CACHE. Entries older than
    CHAT_ID_TTL (7 days) are dropped on load; any read/parse error silently
    resets the cache to empty rather than raising.
    """
    global CHAT_ID_CACHE
    if os.path.exists(CHAT_ID_CACHE_FILE):
        try:
            with open(CHAT_ID_CACHE_FILE, "r") as f:
                data = json.load(f)
            now = time.time()
            # Filter expired entries on load
            CHAT_ID_CACHE = {
                mac: entry
                for mac, entry in data.items()
                if now - entry.get("ts", 0) < CHAT_ID_TTL
            }
        except Exception:
            CHAT_ID_CACHE = {}


def save_chat_id_cache(cache_data: dict = None):
    """Persist the chat_id cache to disk.

    Args:
        cache_data: snapshot to write; when None the live CHAT_ID_CACHE is
            shallow-copied first — the copy avoids "dictionary changed size
            during iteration" if another coroutine mutates the cache while a
            background thread serialises it.

    Failure mode: IO errors are logged, never raised (the cache is a
    performance/continuity aid, losing a write only costs a re-handshake).
    """
    if cache_data is None:
        # Shallow copy to avoid "dictionary changed size during iteration" in bg thread
        cache_data = dict(CHAT_ID_CACHE)
    try:
        with open(CHAT_ID_CACHE_FILE, "w") as f:
            json.dump(cache_data, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save chat_id cache: {e}")


def get_cached_chat_id(mac: str) -> str | None:
    """Return the still-fresh chat_id for a MAC, or None if absent/expired.

    Params:
        mac: device MAC (lower-cased before lookup).
    Returns:
        str | None: the deterministic chat_id or None outside CHAT_ID_TTL.
    """
    # Adding a small comment to ensure the tests verify the function in the file
    entry = CHAT_ID_CACHE.get(mac.lower())
    if entry and time.time() - entry["ts"] < CHAT_ID_TTL:
        return entry["chat_id"]
    return None


# Timestamp of the last disk write — set_cached_chat_id() throttles persistence
# to at most one write per 5 s (wake words would otherwise hammer the fs).
_chat_id_last_save = 0.0


def set_cached_chat_id(mac: str, chat_id: str):
    """Cache chat_id for a MAC and (throttled) persist it to disk.

    Side effects: mutates CHAT_ID_CACHE; schedules save_chat_id_cache() on the
    running loop's executor at most every 5 s. Falls back to a synchronous
    write when no event loop is running (called from tests / import time).
    """
    global _chat_id_last_save
    CHAT_ID_CACHE[mac.lower()] = {"chat_id": chat_id, "ts": time.time()}
    now = time.time()
    # Rate-limit disk writes: one per 5 s is plenty for a sliding TTL window.
    if now - _chat_id_last_save > 5.0:
        _chat_id_last_save = now
        cache_copy = dict(CHAT_ID_CACHE)
        try:
            loop = asyncio.get_running_loop()
            loop.run_in_executor(None, save_chat_id_cache, cache_copy)
        except RuntimeError:
            # No running loop (plain sync call): write inline instead.
            save_chat_id_cache(cache_copy)


def make_chat_id(mac: str) -> str:
    """Deterministic chat_id from MAC address in UUID format (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx).
    Nanobot reuses the session across reconnects.

    The MAC is salted with NANOBOT_SESSION_SALT and hashed (sha256), so the
    conversation id cannot be forged from a physically visible MAC address.
    """
    h = hashlib.sha256(f"{mac.lower()}{NANOBOT_SESSION_SALT}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


load_chat_id_cache()  # Load on startup (drops entries older than CHAT_ID_TTL)

# slowapi rate limiter keyed by client IP; wired into FastAPI app.state and used
# directly by verify_auth() (which is a dependency, not a route, so it needs the
# manual limiter._limiter.hit() call below).
limiter = Limiter(key_func=get_remote_address)
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# HTTP Basic scheme with auto_error=False: missing credentials produce None
# instead of an automatic 401, letting verify_auth() craft its own responses
# ("auth disabled" vs "auth required").
security = HTTPBasic(auto_error=False)


def verify_auth(
    request: Request, credentials: HTTPBasicCredentials | None = Depends(security)
):
    """FastAPI dependency: HTTP Basic auth for every UI/REST endpoint.

    Args:
        request: used for the per-IP rate limit key.
        credentials: parsed Basic header, or None when absent.
    Returns:
        str: the authenticated username (callers compare it with ADMIN_USERNAME
        for per-device ownership checks).
    Raises:
        HTTPException: 429 when the IP exceeds 5 FAILED attempts/minute,
        401 when credentials are unset/missing/wrong (with
        WWW-Authenticate so the browser prompts).

    Non-obvious behaviour: auth *disabled* (no ADMIN_* configured) still
    raises 401 — the API is never silently left open; the message only tells
    the operator that credentials were not configured.

    The limiter counts FAILURES only (13.12.2026 wave 2.5): it used to
    count every request, so the dashboard's own 5 s polling of /api/devices
    (12/min) self-inflicted 429s after ~25 s on the Sessions tab.
    """
    def _fail(detail: str):
        limit = limits.parse("5/minute")
        if not limiter._limiter.hit(limit, get_remote_address(request), "verify_auth"):
            raise HTTPException(status_code=429, detail="Too many requests")
        raise HTTPException(
            status_code=401, detail=detail,
            headers={"WWW-Authenticate": "Basic"},
        )

    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        _fail("Authentication disabled (credentials not configured)")
    if credentials is None:
        _fail("Authentication required")
    # Constant-time comparison: prevents timing attacks that could reveal
    # how many leading characters of the stored password match.
    is_user_ok = secrets.compare_digest(credentials.username, ADMIN_USERNAME)
    is_pass_ok = secrets.compare_digest(credentials.password, ADMIN_PASSWORD)
    if not (is_user_ok and is_pass_ok):
        _fail("Incorrect email or password")
    return credentials.username


# Firmware staging area for OTA updates; /firmware is mounted as a static route
# because the /ota handshake hands the satellite a direct download URL.
FIRMWARE_DIR = "/app/config/firmware"
os.makedirs(FIRMWARE_DIR, exist_ok=True)  # must exist before StaticFiles mounts
FIRMWARE_META = "/app/config/firmware.json"
app.mount("/firmware", StaticFiles(directory=FIRMWARE_DIR), name="firmware")

# Camera snapshots shown on a satellite screen: the firmware can only fetch a
# URL, so the gateway hosts the JPEG it got from the router and sends the URL.
PREVIEW_DIR = "/app/config/preview"
PREVIEW_KEEP = 5
os.makedirs(PREVIEW_DIR, exist_ok=True)
app.mount("/preview", StaticFiles(directory=PREVIEW_DIR), name="preview")

# Single-page operator dashboard (device list, status badges, MCP console, OTA).
templates = Jinja2Templates(directory="templates")


# ==========================================
# VAD ENGINE (Voice Activity Detection)
# ==========================================
class VadEngine:
    """Server-side voice activity detector: Silero VAD (ONNX) + energy fallback.

    Wraps silero_vad.onnx (16 kHz, 512-sample chunks) and scores PCM16 buffers.
    Two independent signals are combined with OR:
      * ONNX speech probability > onnx_threshold (input pre-amplified by
        onnx_gain to compensate quiet microphones);
      * RMS energy above max(ENERGY_THRESHOLD, adaptive noise floor * 1.2),
        where the floor is an exponential moving average of recent levels.

    Stateful: the recurrent `state`/`context` tensors and the sample `buffer`
    carry history between calls, so reset() MUST be called at every utterance
    boundary (wake, standby, watchdog) — otherwise one utterance's residual
    energy biases the next one's decision.

    Failure modes: exceptions are caught and reported as (False, 0.0) — a VAD
    error should read as "silence", never as a phantom wake.
    """

    def __init__(
        self,
        energy_fallback: bool = True,
        energy_threshold: float = 0.01,
        onnx_threshold: float = 0.02,
        vad_adaptive: bool | None = None,
        rms_noise_floor: float = 0.10,
        rms_alpha: float = 0.05,
        onnx_gain: float = 20.0,
    ):
        """Create the ONNX session and default buffers.

        Args:
            energy_fallback: enable the RMS-based second opinion.
            energy_threshold: static RMS gate (raised to the adaptive floor
                when the floor is higher).
            onnx_threshold: Silero speech-probability cut-off.
            vad_adaptive: accepted for API compatibility, unused (see module
                header "Unused here").
            rms_noise_floor: initial EMA of the ambient noise level.
            rms_alpha: EMA weight for the noise floor (0 = frozen floor —
                used by camera sessions on already-normalised audio).
            onnx_gain: linear pre-gain applied before Silero, because quiet
                camera/satellite mics otherwise score below the threshold.
        """
        logger.info("Loading Silero VAD (ONNX) model...")
        opts = ort.SessionOptions()
        # Single-threaded ONNX: inference runs off-loop via asyncio.to_thread;
        # capping threads keeps latency predictable and avoids starving the
        # event loop on the shared CPU.
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            "silero_vad.onnx", sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.buffer = np.array([], dtype=np.float32)
        self.energy_fallback = energy_fallback
        self.energy_threshold = energy_threshold
        self._last_debug_log = 0.0
        self.onnx_gain = onnx_gain

        self.onnx_threshold = onnx_threshold
        self.rms_noise_floor = rms_noise_floor
        self.rms_alpha = rms_alpha
        self._context_size = 64  # official Silero VAD context prefix

        self.reset()

    def reset(self):
        """Zero the recurrent state, context window and sample buffer.

        Call at every utterance boundary. No I/O; safe from any coroutine.
        """
        # Silero's hidden state (2x1x128) and 64-sample context prefix — the
        # shapes are fixed by the ONNX graph, do not change them.
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)
        self.buffer = np.array([], dtype=np.float32)

    def _run_onnx(
        self, chunk: np.ndarray, state: np.ndarray, context: np.ndarray
    ) -> tuple:
        """Run one 512-sample chunk through the model (blocking — call from a
        thread). Returns (probabilities, next_state) as the graph outputs them.

        The context is prepended because Silero expects a (1, 64+512) window,
        not a bare chunk.
        """
        full_input = np.concatenate([context, chunk[np.newaxis, :]], axis=1)  # (1, 576)
        return self.session.run(
            None,
            {
                "input": full_input,
                "state": state,
                "sr": np.array([16000], dtype=np.int64),
            },
        )

    async def is_speech(
        self, pcm: bytes, precomputed_rms: float | None = None
    ) -> tuple[bool, float]:
        """Score one PCM16 chunk.

        Args:
            pcm: raw int16 little-endian samples (one 60 ms frame = 960 samples).
            precomputed_rms: RMS already computed by the caller, saved to avoid
                a second numpy pass over the same buffer.

        Returns:
            (speech_detected, rms): True when either the ONNX probability or
            the energy gate fires.

        Side effects: consumes/extends self.buffer, advances the recurrent
        state, and adapts the noise-floor EMA. Inference is offloaded with
        asyncio.to_thread so the event loop is not blocked.
        Failure mode: any exception -> (False, 0.0) plus an error log.
        """
        try:
            audio_float32 = (
                np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            )
            if precomputed_rms is not None:
                rms = precomputed_rms
            else:
                rms = float(np.sqrt(np.mean(np.square(audio_float32))))

            # ONNX-based detection (apply gain to compensate for quiet camera audio)
            speech_onnx = False
            onnx_max = 0.0
            onnx_input = audio_float32 * self.onnx_gain
            self.buffer = np.concatenate((self.buffer, onnx_input))
            # The model only accepts 512-sample windows: drain whole windows
            # and keep the remainder for the next call (input may be 960 samples).
            while len(self.buffer) >= 512:
                chunk = self.buffer[:512]
                self.buffer = self.buffer[512:]
                out, self._state = await asyncio.to_thread(
                    self._run_onnx, chunk, self._state, self._context
                )
                # Update context: last 64 samples of (context + chunk)
                self._context = np.concatenate(
                    [self._context, chunk[np.newaxis, :]], axis=1
                )[:, -self._context_size :]
                onnx_max = max(onnx_max, out[0][0])
                if out[0][0] > self.onnx_threshold:
                    speech_onnx = True

            # Energy-based detection with adaptive threshold
            speech_energy = False
            if self.energy_fallback:
                # Never let the gate drop below the static threshold, and
                # require ~20% above the learned ambient floor so a slowly
                # rising noise level cannot keep the gate permanently open.
                energy_thresh = max(self.energy_threshold, self.rms_noise_floor * 1.2)
                if rms > energy_thresh:
                    speech_energy = True

            speech_detected = speech_onnx or speech_energy

            # EMA of the ambient level: tracks fans/TV drifting over minutes.
            self.rms_noise_floor = (
                1 - self.rms_alpha
            ) * self.rms_noise_floor + self.rms_alpha * rms

            return speech_detected, rms
        except Exception as e:
            logger.error(f"❌ VAD Error: {e}")
            return False, 0.0

    async def is_speech_batch(
        self, pcms: list[bytes], rms_list: list[float]
    ) -> list[bool]:
        """Process a batch of PCM chunks in a single thread to avoid N+1 async delays.

        Params:
            pcms: PCM16 chunks (None-safe order preserved by the caller).
            rms_list: pre-computed RMS per chunk.
        Returns:
            list[bool]: per-chunk speech flags, same order as pcms.

        Why batch: is_speech() pays one asyncio.to_thread hop per chunk (~1 ms
        each), which added up to a noticeable cut latency on a 100-frame
        utterance; running the whole batch in one thread keeps the model state
        sequential (the ONNX session is stateful and NOT thread-safe) and pays
        a single hop. Per-chunk errors are recorded as False instead of
        aborting the batch.
        """

        def process_all():  # runs entirely in one worker thread (see docstring)
            results = []
            for pcm, precomputed_rms in zip(pcms, rms_list):
                try:
                    audio_float32 = (
                        np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    )
                    rms = precomputed_rms

                    # ONNX-based detection (apply gain to compensate for quiet camera audio)
                    speech_onnx = False
                    onnx_max = 0.0
                    onnx_input = audio_float32 * self.onnx_gain
                    self.buffer = np.concatenate((self.buffer, onnx_input))
                    while len(self.buffer) >= 512:
                        chunk = self.buffer[:512]
                        self.buffer = self.buffer[512:]
                        out, self._state = self._run_onnx(
                            chunk, self._state, self._context
                        )
                        # Update context: last 64 samples of (context + chunk)
                        self._context = np.concatenate(
                            [self._context, chunk[np.newaxis, :]], axis=1
                        )[:, -self._context_size :]
                        onnx_max = max(onnx_max, out[0][0])
                        if out[0][0] > self.onnx_threshold:
                            speech_onnx = True

                    # Energy-based detection with adaptive threshold
                    speech_energy = False
                    if self.energy_fallback:
                        energy_thresh = max(
                            self.energy_threshold, self.rms_noise_floor * 1.2
                        )
                        if rms > energy_thresh:
                            speech_energy = True

                    speech_detected = speech_onnx or speech_energy

                    self.rms_noise_floor = (
                        1 - self.rms_alpha
                    ) * self.rms_noise_floor + self.rms_alpha * rms

                    results.append(speech_detected)
                except Exception as e:
                    logger.error(f"❌ VAD Error in batch: {e}")
                    results.append(False)
            return results

        return await asyncio.to_thread(process_all)


# ==========================================
# UTILS & AUDIO PACKING
# ==========================================
# Module-level cache of devices.json: load_db() is called on every REST request
# (device config, OTA, MCP auth) and save_db() invalidates it. The cache makes
# reads lock-free; all mutation goes through save_db() so there is a single
# writer path (still loop-serialised — no threading lock required).
_DB_CACHE = None


def load_db() -> dict:
    """Return the device DB (devices.json), loading it lazily and caching it.

    Returns:
        dict: {MAC: {friendly_name, ws_url, allowed, owner}}; {} when the file
        is missing or unparseable (a warning is logged, callers treat that as
        an empty DB rather than an error).
    """
    global _DB_CACHE
    if _DB_CACHE is not None:
        return _DB_CACHE
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "r") as f:
                _DB_CACHE = json.load(f)
                return _DB_CACHE
        except Exception as e:
            logger.warning(f"⚠️ [DB] Failed to load {DB_FILE}: {e}")
    _DB_CACHE = {}
    return _DB_CACHE


async def save_db(db: dict):
    """Update the in-memory device DB and persist it off-loop.

    Args:
        db: the complete dict to store (callers pass load_db() after mutation).
    Side effects: replaces _DB_CACHE immediately (readable before the write
    finishes), then serialises to disk in a worker thread so a slow fs never
    stalls the event loop.

    The payload is snapshotted to a STRING here, on the loop
    (13.12.2026 wave 2.5): serialising the live dict in the thread raced
    with loop-side mutation ("dictionary changed size during iteration")
    AFTER the file was truncated — an empty devices.json. An
    unserialisable dict now raises before the file is touched at all.
    """
    global _DB_CACHE
    _DB_CACHE = db
    payload = json.dumps(db, indent=4)
    await asyncio.to_thread(_write_db_atomic, payload)


def _ws_url_from_host(host: str) -> str:
    """Public ws URL for the device registry, from the Host header.

    The satellite's Host header may carry no port (it connected to us on
    18792 anyway), so a bare host is completed with the gateway's port.
    """
    host = (host or "").strip()
    if not host:
        return ""
    if ":" not in host:
        host += ":18792"
    return f"ws://{host}/"


async def _register_connected_device(mac: str, ws_url: str) -> None:
    """Keep the Devices registry in step with reality.

    A satellite that passed WS auth but was absent from devices.json stayed
    invisible on the dashboard (one ESP listed while two were connected).
    Registration is bookkeeping, not authorisation: the WS handshake is the
    gate, and `allowed` stays the operator's toggle.
    """
    mac = normalize_mac(mac) if mac and mac != "unknown" else ""
    if not mac:
        return
    db = load_db()
    if mac in db:
        return
    db[mac] = {
        "friendly_name": f"Device {mac[-5:]}",
        "ws_url": ws_url,
        "allowed": True,
    }
    await save_db(db)
    logger.info(f"📇 [DB] device registered on connect: {mac}")


def _write_db_atomic(payload: str):
    """Blocking JSON write (runs in a worker thread via asyncio.to_thread).

    Writes a sibling temp file then os.replace()s it over DB_FILE, so a
    crash mid-write can never leave a truncated database behind. IO
    errors propagate to save_db's caller as an unhandled exception, which
    REST endpoints surface as a 500 — a failed device-DB write should be
    visible, not silent.
    """
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    tmp = DB_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write(payload)
    os.replace(tmp, DB_FILE)


# ==========================================
# HARDWARE CONTROL (MCP Tools)
# ==========================================
# Three loop-owned registries (single writer = the event loop, no locks):
#   active_sessions : session_id -> satellite WebSocket (REST/MCP routing)
#   session_states  : session_id -> the per-device `state` dict (status, VAD,
#                     tasks, timings — the state machine of voice_ws())
#   mcp_futures     : request_id -> Future, matching MCP replies to callers
active_sessions = {}
session_states = {}
mcp_futures = {}

# Speaker ID lock: prevents duplicate processing when two devices hear the same speaker
# (a kitchen and a corridor satellite both hear one person; only the first
# may run the turn — the other one drops it as a duplicate.)
_active_speaker_lock: dict | None = None  # {"uid": str, "sid": str, "expires": float}


def _clean_stale_futures():
    """Drop finished or expired entries from mcp_futures.

    Entries are keyed by epoch-ms ids, so anything older than 30 s is assumed
    abandoned (its waiter already timed out) and is cancelled — otherwise a
    chatty device would leak futures forever. Called opportunistically before
    each new MCP exchange instead of on a timer (cheap, no extra task).
    """
    now = time.time()
    stale = [
        rid for rid, f in mcp_futures.items() if f.done() or (rid < (now - 30) * 1000)
    ]
    for rid in stale:
        f = mcp_futures.pop(rid, None)
        if f and not f.done():
            f.cancel()


async def send_mcp_cmd(
    device_ws: WebSocket,
    session_id: str,
    tool_name: str,
    arguments: dict,
    req_id: int = None,
):
    """Send a JSON-RPC tools/call to the satellite (fire-and-forget).

    Args:
        device_ws: the device's WebSocket.
        session_id: satellite session id, echoed so the firmware can route it.
        tool_name: MCP tool, e.g. "self.screen.set_brightness".
        arguments: JSON-serialisable tool arguments.
        req_id: correlation id; defaults to epoch ms. Pass an explicit id when
            a reply is awaited (see handle_device_tool_call / execute_mcp).

    Failure mode: send errors are logged as warnings, never raised — device
    disconnection is routine and the caller (screen dimming, volume set) must
    not crash the session over it.
    """
    if req_id is None:
        req_id = int(time.time() * 1000)

    # JSON-RPC 2.0 envelope wrapped in the gateway's own {"session_id","type"}
    # frame — this is the wire format the ESP32 firmware understands.
    payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
        "id": req_id,
    }
    try:
        await device_ws.send_json(
            {"session_id": session_id, "type": "mcp", "payload": payload}
        )
    except Exception as e:
        logger.warning(f"⚠️ [MCP] send_mcp_cmd failed: {e}")


def _has_device_tool(state: dict, tool_name: str) -> bool:
    """Whether the satellite advertised an MCP tool in its tools/list reply."""
    return any(
        (tool or {}).get("name") == tool_name
        for tool in state.get("available_tools") or []
    )


def _may_have_device_tool(state: dict, tool_name: str) -> bool:
    """Like _has_device_tool, but optimistic while the catalogue is unknown.

    tools/list is answered asynchronously right after `hello`; the first wake
    can arrive before it lands. Treating that gap as "no tool" sent only a
    brightness command, so a panel switched off by power-save stayed dark.
    Once the list is known, a missing tool really means the old firmware.
    """
    if state.get("available_tools"):
        return _has_device_tool(state, tool_name)
    return True


async def set_screen_power(device_ws: WebSocket, state: dict, on: bool):
    """Turn the ESP screen fully on/off.

    New firmware exposes self.screen.set_power_save, which switches the LCD
    panel and its backlight off. Older firmware only has set_brightness, where
    0 means off; keep that as the fallback so mixed fleets keep working.
    """
    if _may_have_device_tool(state, "self.screen.set_power_save"):
        # The firmware's `on` means power SAVE on (panel + backlight off),
        # the opposite of our screen-on flag: invert at the boundary.
        await send_mcp_cmd(
            device_ws, state["sid"], "self.screen.set_power_save", {"on": not on}
        )
        if on:
            # The firmware restores the pre-off level, which may be dimmed.
            await send_mcp_cmd(
                device_ws,
                state["sid"],
                "self.screen.set_brightness",
                {"brightness": 100},
            )
    else:
        await send_mcp_cmd(
            device_ws,
            state["sid"],
            "self.screen.set_brightness",
            {"brightness": 100 if on else 0},
        )


async def request_mcp_tools(device_ws: WebSocket, session_id: str):
    """Ask the satellite for its MCP tool catalogue once, right after `hello`.

    Uses the sentinel request id 999: handle_ws_text_message() recognises it
    and stores the returned tool list in state["available_tools"] instead of
    matching it against a pending future (nobody waits for this reply).

    Failure mode: logged, never raised — a device that speaks an older
    protocol may simply ignore tools/list.
    """
    logger.info("🛠 [MCP] Requesting available tools from ESP32...")
    payload = {
        "jsonrpc": "2.0",
        "method": "tools/list",
        "params": {"cursor": "", "withUserTools": True},
        "id": 999,
    }
    try:
        await device_ws.send_json(
            {"session_id": session_id, "type": "mcp", "payload": payload}
        )
    except Exception as e:
        logger.error(f"❌ [MCP] Failed to request tools: {e}")


async def handle_device_tool_call(
    nano_ws: aiohttp.ClientWebSocketResponse, device_ws: WebSocket, state: dict, d: dict
):
    """Bridge a tool call from the LLM brain to the satellite and back.

    Flow: LLM emits `device_tool_call` -> we forward it as an MCP tools/call
    over the device WS -> await the matching reply (correlated by req_id in
    mcp_futures) -> return the result to the brain as `device_tool_result`.

    Args:
        nano_ws: upstream WS to the brain (carries the result).
        device_ws: the satellite WS (carries the tool call).
        state: session state (provides sid).
        d: the decoded `device_tool_call` event from the brain.

    Failure modes: 10 s timeout -> a structured {"error": ...} result is sent
    so the LLM can react instead of hanging; any other exception is only
    logged (the brain then relies on its own timeout). The future is always
    removed in `finally`.
    """
    tc = d.get("tool_call", {})
    tool_name = tc.get("name", "")
    arguments = tc.get("arguments", {})
    tool_call_id = tc.get("id", "")
    logger.info(f"🔧 [DeviceTool] AI calling ESP32 tool: {tool_name}({arguments})")
    req_id = int(time.time() * 1000)
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    # Register the future BEFORE sending: a reply could otherwise arrive while
    # we are still awaiting and find no waiter. Bound the map at 200 entries
    # (cancel the oldest) so lost replies cannot grow it without limit.
    _clean_stale_futures()
    if len(mcp_futures) > 200:
        oldest = min(mcp_futures.keys())
        old_fut = mcp_futures.pop(oldest, None)
        if old_fut and not old_fut.done():
            old_fut.cancel()
    mcp_futures[req_id] = future
    try:
        await send_mcp_cmd(device_ws, state["sid"], tool_name, arguments, req_id)
        # 10 s cap: on-device tools (relays, sensors) answer in milliseconds;
        # a longer wait would just stall the LLM turn on a dead satellite.
        result = await asyncio.wait_for(future, timeout=10.0)
        await nano_ws.send_json(
            {
                "type": "device_tool_result",
                "chat_id": d.get("chat_id"),
                "tool_call_id": tool_call_id,
                "result": result,
            }
        )
        logger.info(f"✅ [DeviceTool] ESP32 tool {tool_name} completed")
    except asyncio.TimeoutError:
        logger.warning(f"⏱ [DeviceTool] ESP32 tool {tool_name} timed out")
        await nano_ws.send_json(
            {
                "type": "device_tool_result",
                "chat_id": d.get("chat_id"),
                "tool_call_id": tool_call_id,
                "result": {"error": "ESP32 tool call timed out"},
            }
        )
    except Exception as e:
        logger.error(f"❌ [DeviceTool] Error calling ESP32 tool {tool_name}: {e}")
    finally:
        mcp_futures.pop(req_id, None)


def create_tracked_task(coro, state, name=""):
    """Spawn an asyncio task that is registered in state["tasks"] and
    auto-unregistered when it finishes.

    Why: voice_ws()'s finally block cancels every task in that set when the
    satellite disconnects, so background work (pipeline, TTS, monitor) never
    outlives its session or writes to a dead WebSocket.
    """
    task = asyncio.create_task(coro, name=name)
    state["tasks"].add(task)
    task.add_done_callback(lambda _: state["tasks"].discard(task))
    return task


async def activity_monitor_task(device_ws: WebSocket, state: dict):
    """Monitors idle: dims screen but does NOT close the connection.
    Persistent mode — WS/context lives while ESP32 is on.

    Runs for the whole session (1 Hz tick) and implements two behaviours:

    * Adaptive standby: while LISTENING, if nothing arrives within
      STANDBY_TIMEOUT_QUESTION (after an AI question) or
      STANDBY_TIMEOUT_STATEMENT (after a statement), reset_to_standby() is
      scheduled. A wake with no audio at all is logged as a diagnostic.
    * Screen dimming: IDLE for >10 s -> brightness 25%; any active status
      re-arms `dim_sent` so the next idle period dims again.

    Timers are frozen while status is PROCESSING/SPEAKING (last_activity is
    refreshed each tick) so a long TTS answer cannot expire the turn.
    Cancellation: exits silently on CancelledError (session teardown).
    """
    await send_mcp_cmd(
        device_ws, state["sid"], "self.audio_speaker.set_volume", {"volume": 100}
    )
    # Do NOT switch the screen off here: the session usually opens on a wake,
    # and an unconditional off would race the wake handler and blank the
    # display while the device is answering. The idle branch below turns it
    # off once the device has really been idle.
    dim_sent = False

    try:
        while state["sid"] in session_states:
            now = time.time()

            # Freeze timer while the speaker is active (thinking/speaking)
            if state["status"] in ["PROCESSING", "SPEAKING"]:
                state["last_activity"] = now

            time_idle = now - state["last_activity"]

            # Adaptive standby: 30s after question, 10s after statement
            if state["status"] == "LISTENING":
                timeout = (
                    STANDBY_TIMEOUT_QUESTION
                    if state.get("last_ai_had_question")
                    else STANDBY_TIMEOUT_STATEMENT
                )
                if time_idle > timeout:
                    if not state.get("_wake_audio_received"):
                        logger.warning(
                            f"🔇 [Diag] Listening window expired — no audio received in {int(time_idle)}s"
                        )
                    logger.info(
                        f"💤 [Timeout] {int(time_idle)}s idle (limit {timeout}s). Standby."
                    )
                    create_tracked_task(reset_to_standby(device_ws, state), state)
            # Dim screen when idle (device powered on but no interaction)
            elif state["status"] == "IDLE" and time_idle > 10:
                if not dim_sent:
                    logger.info(f"💤 [Idle] {int(time_idle)}s idle — screen off")
                    await set_screen_power(device_ws, state, False)
                    # Safety net for a device left in Listening: close its mic.
                    await stop_device_listening(device_ws, state)
                    dim_sent = True
            elif state["status"] not in ("IDLE", "LISTENING"):
                dim_sent = False  # Reset when activity resumes

            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Error in monitor task: {e}")


def _preview_base_url(device_ws) -> str:
    """http://<our-address>:18792 as seen from the satellite (or "").

    The device gets a URL, so it must be OUR address on the interface that
    reaches it. Deriving it from the connection (UDP connect picks the route,
    sends nothing) keeps the code free of home addresses.
    """
    peer = ""
    client = getattr(device_ws, "client", None)
    if client is not None:
        peer = str(getattr(client, "host", "") or "")
    if not peer:
        return ""
    host = ""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((peer, 9))
            host = probe.getsockname()[0]
    except OSError:
        host = ""
    return f"http://{host}:18792" if host else ""


def _jpeg_to_png(jpeg: bytes) -> bytes:
    """Downscale a JPEG and re-encode it as PNG for the satellite screen.

    The firmware's LVGL build has the PNG decoder only (no JPEG one), so a
    JPEG downloads fine and is then rejected as invalid. 120x160 is the
    preview widget's own size, which keeps the ESP's decode buffers small.
    """
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.jpg")
        dst = os.path.join(tmp, "out.png")
        with open(src, "wb") as fh:
            fh.write(jpeg)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
             "-vf", "scale=120:160:force_original_aspect_ratio=decrease",
             dst],
            check=True, timeout=20,
        )
        with open(dst, "rb") as fh:
            return fh.read()


async def show_preview(device_ws: WebSocket, state: dict, item) -> None:
    """Host one JPEG from the cascade and show it on the satellite screen."""
    try:
        raw = base64.b64decode(item.data)
    except Exception as e:
        logger.warning(f"⚠️ [Preview] bad image data: {e}")
        return
    try:
        png = _jpeg_to_png(raw)
    except Exception as e:
        logger.warning(f"⚠️ [Preview] cannot convert the image: {e}")
        return
    try:
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        name = f"preview-{int(time.time() * 1000)}.png"
        with open(os.path.join(PREVIEW_DIR, name), "wb") as fh:
            fh.write(png)
        for old in sorted(glob.glob(os.path.join(PREVIEW_DIR, "preview-*.png")))[:-PREVIEW_KEEP]:
            try:
                os.remove(old)
            except OSError:
                pass
    except OSError as e:
        logger.warning(f"⚠️ [Preview] cannot store the image: {e}")
        return
    base = _preview_base_url(device_ws)
    if not base:
        logger.warning("⚠️ [Preview] cannot determine our address for the device")
        return
    await send_mcp_cmd(
        device_ws, state["sid"], "self.screen.preview_image",
        {"url": f"{base}/preview/{name}"},
    )
    # The picture IS the answer: the turn finaliser must not switch the
    # screen off right after it (that showed as a black screen, 21.12.2026).
    state["preview_shown"] = True


_ami_task = None
_ari_task = None
_ari_client = None
# Extensions busy with a call the gateway itself placed: their AMI DialBegin
# is not a visitor ringing the doorbell.
_self_call_exts: dict = {}
_ARI_APP = "dobby"


def call_rtp_frames(pcm: bytes, seq: int = 1, ts: int = 0, ssrc: int = 0x5EED):
    """20 ms slin16 RTP frames (640-byte payload) from a PCM stream.

    The last frame is zero-padded: Asterisk expects whole 20 ms frames.
    """
    if not pcm:
        return
    chunk = 640
    for i in range(0, len(pcm), chunk):
        frame = pcm[i:i + chunk]
        if len(frame) < chunk:
            frame += b"\x00" * (chunk - len(frame))
        yield ari_media.build_rtp(frame, seq=seq, timestamp=ts, ssrc=ssrc)
        seq = (seq + 1) & 0xFFFF
        ts = (ts + 320) & 0xFFFFFFFF


async def _call_tts_pcm(text: str) -> bytes:
    """One TTS line as 16 kHz s16le PCM for the call."""
    mp3 = await synthesize_tts_mp3(text, {})
    if not mp3:
        return b""
    return await asyncio.to_thread(decode_mp3_to_pcm, mp3, 16000)


async def _send_call_pcm(sock, target, pcm: bytes) -> None:
    """Pace RTP frames to Asterisk in real time."""
    loop = asyncio.get_running_loop()
    for packet in call_rtp_frames(pcm):
        await loop.sock_sendto(sock, packet, target)
        await asyncio.sleep(0.02)


async def handle_dobby_call(channel_id: str, channel_name: str) -> None:
    """Answer a house SIP call as Добби: greet, listen, transcribe, repeat.

    The media bridge is ARI externalMedia over UDP (proven 23.12.2026), so
    STT and TTS run in-process: the gateway owns the audio.
    """
    client = _ari_client
    if client is None:
        return
    loop = asyncio.get_running_loop()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    sock.setblocking(False)
    port = sock.getsockname()[1]
    ext_id = ""
    try:
        await client.answer(channel_id)
        ext_id = await client.external_media(f"127.0.0.1:{port}")
        if not ext_id:
            logger.warning("☎️ [DobbyCall] no external media channel")
            return
        bridge = await client.create_bridge()
        await client.add_to_bridge(bridge, channel_id)
        await client.add_to_bridge(bridge, ext_id)
        # The first RTP packet teaches us Asterisk's address; the camera's
        # stream is continuous, so it arrives at once.
        try:
            data, target = await asyncio.wait_for(
                loop.sock_recvfrom(sock, 4096), 3.0)
        except asyncio.TimeoutError:
            logger.warning("☎️ [DobbyCall] no RTP from Asterisk")
            return
        logger.info(f"☎️ [DobbyCall] media up: {channel_name} -> {target}")
        greeting = await _call_tts_pcm("Домовой слушает. Говорите.")
        if greeting:
            await _send_call_pcm(sock, target, greeting)
        pcm = bytearray(ari_media.parse_rtp(data))
        end = time.time() + 8.0
        while time.time() < end:
            try:
                data, _ = await asyncio.wait_for(
                    loop.sock_recvfrom(sock, 4096), 0.5)
            except asyncio.TimeoutError:
                continue
            pcm += ari_media.parse_rtp(data)
        text = ""
        if pcm:
            encoder = opuslib.Encoder(16000, 1, "voip")
            frames = []
            raw = bytes(pcm)
            for i in range(0, len(raw), 1920):
                block = raw[i:i + 1920]
                if len(block) < 1920:
                    block += b"\x00" * (1920 - len(block))
                frames.append(encoder.encode(block, 960))
            async with aiohttp.ClientSession() as sess:
                text = await fetch_transcription(pack_ogg(frames), sess)
        reply = f"Я услышала: {text}." if text else "Не расслышала."
        pcm_out = await _call_tts_pcm(reply)
        if pcm_out:
            await _send_call_pcm(sock, target, pcm_out)
    except Exception as e:
        logger.warning(f"☎️ [DobbyCall] failed: {type(e).__name__}")
    finally:
        sock.close()
        for channel in (ext_id, channel_id):
            if channel:
                try:
                    await client.delete_channel(channel)
                except Exception:
                    pass


async def on_ari_event(ev: dict) -> None:
    """ARI hook: call-control events of the Stasis app."""
    etype = str(ev.get("type") or "")
    if etype not in ("StasisStart", "StasisEnd", "Dial", "ChannelStateChange"):
        return
    channel = ev.get("channel") or {}
    name = str(channel.get("name") or "")
    logger.info(f"📞 [ARI] {etype} {name} state={channel.get('state') or ''}")
    if etype != "StasisStart":
        return
    ext = name.split("/", 1)[-1].split("-", 1)[0] if "/" in name else ""
    now = time.time()
    if ext in _self_call_exts and _self_call_exts[ext] > now:
        return  # our own originated leg (a voice-placed call)
    channel_id = str(channel.get("id") or "")
    if channel_id:
        create_tracked_task(
            handle_dobby_call(channel_id, name), {"tasks": set()})


def room_frame_url(room: str) -> str:
    """go2rtc's live JPEG for one room stream (empty host -> "")."""
    host = os.getenv("GO2RTC_HOST", "")
    if not host:
        return ""
    port = os.getenv("GO2RTC_PORT", "1984")
    return f"http://{host}:{port}/api/frame.jpeg?src={room}"


async def fetch_room_frame(room: str) -> bytes | None:
    """One live JPEG from the room's go2rtc stream, or None."""
    url = room_frame_url(room)
    if not url:
        return None
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    return None
                return await resp.read()
    except Exception as e:
        logger.warning(f"⚠️ [SIP] no frame for {room}: {type(e).__name__}")
        return None


async def announce_sip_call(name: str) -> None:
    """Speak an incoming SIP call in every live satellite and show the frame.

    Deliberately bypasses voice_mcp's quiet-hours guard: a doorbell at 3 AM
    is exactly when it must be heard. ESP sessions only (they are the always-on
    speakers); a camera room would need its play_audio path.
    """
    text = f"Звонок: {name}."
    targets = []
    for sid, ws in list(active_sessions.items()):
        state = session_states.get(sid)
        if state:
            targets.append((sid, ws, state))
    for sid, ws, state in targets:
        create_tracked_task(generate_and_stream_tts(text, ws, sid, state), state)
    if not targets:
        return
    frame = await fetch_room_frame(name)
    if not frame:
        return
    sid, ws, state = targets[-1]  # newest session (dict keeps insertion order)
    await show_preview(
        ws, state, backends.PreviewImage(data=base64.b64encode(frame).decode())
    )
    bot = _telegram_bot
    if bot is None:
        return
    chats = TELEGRAM_ALLOWED_CHAT_IDS or set(TG_PERSON)
    for chat in sorted(chats):
        try:
            await bot.api.send_photo(chat, frame, caption=f"Звонок: {name}")
        except Exception as e:
            logger.warning(f"⚠️ [SIP] photo to {chat} failed: {type(e).__name__}")


async def on_ami_event(ev) -> None:
    """AMI hook: announce calls from cameras and intercoms."""
    if ev.event != "DialBegin":
        return
    extensions = ami_events.extensions_of(ev)
    now = time.time()
    if any(
        ext in _self_call_exts and _self_call_exts[ext] > now
        for ext in extensions
    ):
        logger.debug(f"☎️ [SIP] own call event ignored for {extensions}")
        return
    ext = extensions[0] if extensions else ""
    if ext.startswith("3"):
        return  # operator app lines are not house events
    name = (
        str(ev.fields.get("CallerIDName") or "").strip()
        or str(ev.fields.get("DestCallerIDName") or "").strip()
        or ext
    )
    if not name:
        return
    # Ringing masks the voice in that room's mic: the wake matcher relaxes.
    camera_client.note_ringing(name)
    logger.info(f"☎️ [SIP] incoming call from {name} ({ext})")
    await announce_sip_call(name)


async def answer_call(item) -> None:
    """Answer a ringing SIP call on the room's line (ARI control).

    Only channels already Ringing on that extension are touched: an idle or
    already-bridged line is left alone, so a stray «возьми трубку» cannot
    disturb a call in progress.
    """
    client = _ari_client
    if client is None or not item.ext:
        logger.warning("⚠️ [SIP] cannot answer: no ARI client or extension")
        return
    try:
        channels = await client.list_channels()
    except Exception as e:
        logger.warning(f"⚠️ [SIP] channel list failed: {type(e).__name__}")
        return
    prefix = f"PJSIP/{item.ext}-"
    ringing = [
        channel for channel in channels
        if str(channel.get("name") or "").startswith(prefix)
        and str(channel.get("state") or "") == "Ring"
    ]
    for channel in ringing:
        try:
            await client.answer(str(channel.get("id") or ""))
        except Exception as e:
            logger.warning(f"⚠️ [SIP] answer failed: {type(e).__name__}")
    logger.info(f"☎️ [SIP] answered {len(ringing)} ringing line(s) for {item.ext}")


async def place_sip_call(item) -> None:
    """Connect two SIP lines for a voice-requested call (ARI control only).

    The cameras talk to each other inside Asterisk; the gateway originates
    both legs, bridges them one at a time (a two-channel add silently drops
    one) and hangs up when the call time is over.
    """
    client = _ari_client
    if client is None:
        logger.warning("⚠️ [SIP] no ARI client; cannot place the call")
        return
    first = second = ""
    until = time.time() + (item.duration_s or 0) + 20
    for ext in (item.from_ext, item.to_ext):
        _self_call_exts[str(ext)] = until
    step = "originate"
    try:
        first = await client.originate(f"PJSIP/{item.from_ext}")
        step = f"originate {item.to_ext}"
        second = await client.originate(f"PJSIP/{item.to_ext}")
        step = "create bridge"
        bridge = await client.create_bridge()
        step = "add first"
        await client.add_to_bridge(bridge, first)
        step = "add second"
        await client.add_to_bridge(bridge, second)
        logger.info(f"☎️ [SIP] call {item.from_ext} <-> {item.to_ext} bridged")
        if item.duration_s:
            await asyncio.sleep(item.duration_s)
    except Exception as e:
        logger.warning(
            f"⚠️ [SIP] call failed at {step}: {type(e).__name__}: {str(e)[:160]}"
        )
    finally:
        for chan in (first, second):
            if chan:
                try:
                    await client.delete_channel(chan)
                except Exception:
                    pass


async def _handle_side_item(session, item) -> None:
    """Queue items that are not speech, arriving on a camera turn.

    The same events the ESP player handles (call request/action) must run
    from a camera turn too -- a camera hears «позвони на балкон» just as
    well as a satellite does.
    """
    if isinstance(item, backends.CallRequest):
        await place_sip_call(item)
    elif isinstance(item, backends.CallAction):
        await answer_call(item)
    else:
        logger.info(f"[{session.stream_name}] side item skipped: {type(item).__name__}")


camera_client.SIDE_ITEM_HOOK = _handle_side_item


async def deliver_link(state: dict, item) -> None:
    """Send a media link to the speaker's Telegram chat.

    The satellite screen cannot play video, so the clip link goes where the
    family actually watches media. Best effort: no bot or no chat for the
    speaker is logged, never raised into the turn.
    """
    bot = _telegram_bot
    uid = str(state.get("last_uid") or "").lower()
    chat = next(
        (c for c, p in TG_PERSON.items() if str(p).lower() == uid), "")
    if bot is None or not chat:
        logger.warning(
            "🔗 [Link] not delivered (%s, chat=%r)",
            "no telegram bot" if bot is None else "no chat for the speaker",
            chat,
        )
        return
    text = f"{item.title}: {item.url}" if item.title else item.url
    try:
        await bot.api.send_message(chat, text)
        logger.info(f"🔗 [Link] sent to the telegram chat of {uid or '?'}")
    except Exception as e:
        logger.warning(f"🔗 [Link] send failed: {type(e).__name__}")


async def stop_device_listening(device_ws: WebSocket, state: dict) -> None:
    """Tell the satellite to leave Listening (server-side listen:stop).

    In realtime mode the firmware keeps the microphone open indefinitely after
    a turn, so the device shows Listening while the gateway is already IDLE and
    drops its audio (21.12.2026). The new firmware handles this message as
    Listening -> Idle; old firmware logs an unknown message and ignores it.
    """
    try:
        await device_ws.send_json(
            {"session_id": state["sid"], "type": "listen", "state": "stop"}
        )
    except Exception as e:
        logger.warning(f"⚠️ [Listen] Failed to stop device listening: {e}")


async def reset_to_standby(device_ws: WebSocket, state: dict):
    """Switches the speaker to standby: dims screen, stops listening.
    Keeps WS open — MCP tools (temperature monitoring) continue working.

    Side effects: releases this session's claim on the global speaker lock,
    clears buffers/silence counters, resets the VAD state, forgets the
    "AI asked a question" flag, bumps last_activity and cancels the watchdog
    (nothing is pending anymore). Safe to call from any task of the session.
    """
    # Note: no has_speech guard here — last_activity timer already protects
    # against interrupting active speech. has_speech can be stuck True by
    # VAD false positives on background noise, permanently blocking standby.
    global _active_speaker_lock
    if _active_speaker_lock and _active_speaker_lock["sid"] == state.get("sid"):
        _active_speaker_lock = None
    logger.info("💤 Standby — screen off, stop listening")
    state["status"] = "IDLE"
    state["frames"] = []
    state["silence"] = 0
    state["has_speech"] = False

    await set_screen_power(device_ws, state, False)
    # The firmware stays in Listening by design in realtime mode; without
    # this the device would keep the mic open while the gateway is IDLE.
    await stop_device_listening(device_ws, state)
    state["vad"].reset()

    state["last_ai_had_question"] = False
    state["last_activity"] = time.time()

    if state.get("watchdog"):
        state["watchdog"].cancel()
        state["watchdog"] = None


async def _finalize_turn_followup(
    device_ws: WebSocket, state: dict, spoken_text: str
) -> bool:
    """End of a turn: judge the spoken reply and open the follow-up window.

    Single implementation of the post-turn transition, shared by the legacy
    NanobotResponseHandler._finalize_response() and the cascade/hermes
    _dispatch_hermes(). The two paths used to diverge: the cascade one called
    reset_to_standby() unconditionally, so the satellite went IDLE immediately
    after the reply — including right after the gateway itself asked the
    user a question, which is why the answer never arrived (the firmware's own
    post-TTS `listen:start` was additionally rejected as a false wake).

    Args:
        device_ws: satellite WebSocket, used for the dialogue-mode screen cmd.
        state: session state, mutated in place.
        spoken_text: the FULL reply as spoken; question detection itself is
            case-insensitive and lives in _reply_has_question().

    Returns:
        True when the reply was judged a question (the caller may want it for
        logging; the verdict is also stored in state["last_ai_had_question"]).

    Side effects: status -> LISTENING in BOTH branches, frames/silence cleared,
    TTS cooldown trimmed to 0.2 s (mic ready for the answer, still deaf to the
    tail of our own playback), last_ai_had_question stored for
    activity_monitor_task()'s window choice (STANDBY_TIMEOUT_QUESTION 30 s vs
    STANDBY_TIMEOUT_STATEMENT 10 s), VAD reset. A question additionally lights
    the screen to 100 % (dialogue mode); a statement disarms the pending
    watchdog. The cross-device speaker lock is deliberately NOT touched — as in
    legacy, reset_to_standby() releases it when the window expires.
    """
    if state.pop("stop_requested", False):
        # The user asked us to shut up: do not open a listening window, say
        # the one-line confirmation and go dark.
        logger.info("🛑 [Stop] turn cancelled; speaking the confirmation")
        await generate_and_stream_tts(
            camera_client._STOP_CONFIRM_PHRASE, device_ws, state["sid"], state
        )
        await reset_to_standby(device_ws, state)
        return False
    has_question = _reply_has_question(spoken_text) or bool(
        state.pop("preview_shown", False)
    )
    state["last_ai_had_question"] = has_question
    state.update(
        {"status": "LISTENING", "frames": [], "silence": 0, "has_speech": False}
    )
    state["tts_cooldown_until"] = time.time() + 0.2
    # A fresh listening window opened: no audio received YET. This makes the
    # monitor's "no audio received" warning truthful instead of always-on.
    state["_wake_audio_received"] = False
    if has_question:
        logger.info("💡 [Brightness] Dialogue mode — screen 100%")
        await set_screen_power(device_ws, state, True)
    else:
        if state.get("watchdog"):
            state["watchdog"].cancel()
            state["watchdog"] = None
        # Reply finished, nothing to answer on screen: turn the display OFF
        # instead of leaving it lit until the idle monitor dims it.
        logger.info("💡 [Brightness] Reply finished, no question — screen off")
        await set_screen_power(device_ws, state, False)
    state["last_activity"] = time.time()
    state["vad"].reset()
    return has_question


async def watchdog_timeout(device_ws: WebSocket, state: dict):
    """Fired by the WATCHDOG_TIMEOUT timer when the upstream AI goes silent.

    Apologises over TTS, then immediately re-opens the microphone so the user
    can repeat the request without a new wake word. Sets watchdog_fired = True,
    which makes _hermes_player_task() drop any late sentences (they would
    contradict the apology) and makes listen_to_nanobot_task() ignore stray
    late replies.

    Side effects: status -> SPEAKING -> LISTENING, buffers cleared, VAD reset,
    short TTS cooldown (0.3 s) so our own apology cannot re-trigger the VAD,
    screen back to 100%. TTS failure is logged but does not stop the re-arm.
    """
    logger.warning("⏱ [Watchdog] Upstream AI timed out.")
    state["watchdog_fired"] = True
    state["status"] = "SPEAKING"
    try:
        await generate_and_stream_tts(
            "Прости, я затупила. Повтори пожалуйста.", device_ws, state["sid"], state
        )
    except Exception as e:
        logger.error(f"❌ [Watchdog] TTS failed: {e}")
    # If synthesis never produced audio the apology did not close the stream
    # either, so close it here — "keeping mic open" is only true once the
    # satellite has seen `tts stop`. Edge-TTS outage case (2026-09-27 15:11):
    # every synthesis failed, no stop was sent, the device stayed in SPEAKING
    # and the re-opened window expired with "no audio received".
    await send_tts_stop(device_ws, state)

    logger.info("🎤 [Watchdog] Keeping mic open for repeat.")
    state.update(
        {"status": "LISTENING", "frames": [], "silence": 0, "has_speech": False}
    )
    state["last_activity"] = time.time()  # Reset timer
    state["vad"].reset()
    state["tts_cooldown_until"] = time.time() + 0.3  # Short cooldown after apology
    # New listening window: no audio received YET, otherwise the monitor's
    # warning would be silenced by frames from the previous window.
    state["_wake_audio_received"] = False
    await set_screen_power(device_ws, state, True)


# ==========================================
# ASYNC PIPELINE (STT & SPEAKER ID)
# ==========================================
async def fetch_speaker_id(audio: bytes, sess: aiohttp.ClientSession) -> str:
    """Identify the speaker by voice via the SPEAKER_ID_URL service.

    Args:
        audio: Ogg/Opus utterance (pack_ogg output).
        sess: shared aiohttp session (30 s total timeout from voice_ws).
    Returns:
        str: recognised uid, or "unknown" on low confidence (<= 0.1), HTTP
        errors or service downtime — STT must proceed without identity rather
        than fail (speaker names are optional decoration for the transcript).
    """
    global _last_honorific, _honorific_from_identity
    try:
        ident = identity_client.IDENTITY
        if ident is not None:
            try:
                person, honorific, conf = await ident.identify(audio)
                if person and person != "unknown" and conf <= 0.1:
                    # The engine is guessing. Same floor as the direct
                    # SpeakerID path below; a rejected match must not leave a
                    # stale address behind for the next speaker.
                    logger.info(
                        f"👤 [Identity] Rejected low confidence: {person} ({conf:.2f})"
                    )
                    _last_honorific = ""
                    _honorific_from_identity = False
                    return "unknown"
                _last_honorific = honorific or ""
                _honorific_from_identity = True
                if person and person != "unknown":
                    logger.info(f"✅ [Identity] Recognized: {person} ({conf:.2f})")
                return person or "unknown"
            except Exception as e:
                # A failed identity lookup must not let the previous answer
                # address this new utterance. The local map decides instead.
                _last_honorific = ""
                _honorific_from_identity = False
                if getattr(e, "status", None) == 429:
                    # The ENGINE is rate-limiting (10/60s), so a direct call
                    # hits the same wall — exactly the camera path's rule.
                    logger.warning(
                        "⚠️ [Identity] rate-limited (429); not retrying "
                        "SpeakerID directly"
                    )
                    return "unknown"
                logger.warning(f"⚠️ [Identity] lookup failed, using SpeakerID directly: {e!r}")
        if not SPEAKER_ID_URL:
            # No speaker-ID service configured: identity stays "unknown" and
            # the local honorific map decides. Not an error worth a warning.
            logger.debug("👤 [SpeakerID] not configured; skipping")
            return "unknown"
        form = aiohttp.FormData()
        form.add_field("file", audio, filename="audio.ogg", content_type="audio/ogg")
        async with sess.post(SPEAKER_ID_URL, data=form, timeout=10) as r:
            if r.status == 200:
                json_resp = await r.json()
                uid, conf = json_resp.get("user_id", "unknown"), json_resp.get(
                    "confidence", 0.0
                )
                # Confidence floor: below 0.1 the service is guessing, so the
                # uid is discarded instead of attributing the utterance.
                if uid != "unknown" and conf > 0.1:
                    logger.info(f"✅ [SpeakerID] Recognized: {uid} ({conf:.2f})")
                    return uid
                else:
                    logger.debug(f"👤 [SpeakerID] Rejected: {uid} ({conf:.2f})")
    except Exception as e:
        logger.warning(f"⚠️ [SpeakerID] Request failed: {e}")
    return "unknown"


async def fetch_transcription(audio: bytes, sess: aiohttp.ClientSession) -> str:
    """Speech-to-text: POST the Ogg utterance to the Whisper-compatible API.

    Args:
        audio: Ogg/Opus bytes from pack_ogg().
        sess: shared aiohttp session.
    Returns:
        str: transcript text, or "" on HTTP errors / exceptions (callers run
        the result through is_valid_text(), so an empty string simply becomes
        a rejected turn). Non-200 bodies are logged for diagnosis.
    """
    if not WHISPER_URL:
        logger.error("❌ [Whisper] no WHISPER_URL configured; cannot transcribe")
        return ""
    try:
        form = aiohttp.FormData()
        form.add_field("file", audio, filename="a.ogg")

        # REQUIRED field for speaches (OpenAI API), otherwise 422 error
        # Exact downloaded model name
        form.add_field("model", "koekaverna/faster-whisper-podlodka-turbo")
        form.add_field("language", "ru")
        form.add_field("temperature", "0.0")

        async with sess.post(WHISPER_URL, data=form, timeout=30) as r:
            if r.status == 200:
                return (await r.json()).get("text", "").strip()
            else:
                error_body = await r.text()
                logger.error(f"❌ [Whisper] HTTP {r.status}: {error_body}")
    except Exception as e:
        logger.error(f"❌ [Whisper] Error: {e}")
    return ""


def calculate_rms(pcm_data: bytes) -> float:
    """Calculate RMS energy from PCM16 audio data.

    Returns:
        float: RMS in 0..1 (int16 scaled to float); 0.0 for empty or
        malformed buffers — a silent frame must never raise into the pipeline.
    """
    try:
        if not pcm_data:
            return 0.0
        audio_int16 = np.frombuffer(pcm_data, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(audio_float32))))
        return rms
    except Exception:
        return 0.0


async def decode_opus_frames(
    frames: list, decoder: opuslib.Decoder, vad: VadEngine
) -> tuple[bytes, list[float], list[bool]]:
    """Decode Opus frames to PCM and return (combined_pcm, rms_list, vad_results).

    Args:
        frames: 60 ms Opus packets as received from the satellite.
        decoder: stateful opuslib decoder (16 kHz mono) — reused across calls
            so packet-loss concealment stays continuous within a session.
        vad: engine that scores every decoded chunk in one batch.
    Returns:
        (combined PCM bytes, per-frame RMS, per-frame speech flag).

    Non-obvious: a frame that fails to decode contributes 0.0/False but keeps
    its position in the result lists (index alignment with `frames` is what
    the caller relies on); the VAD batch only sees the frames that decoded.
    """
    all_pcm = bytearray()
    rms_list = []
    pcm_list = []

    for frame in frames:
        try:
            # 960 samples = 60 ms at 16 kHz — the frame duration negotiated
            # in the `hello` audio_params.
            pcm = decoder.decode(frame, 960)
            all_pcm.extend(pcm)

            rms = calculate_rms(pcm)
            rms_list.append(rms)
            pcm_list.append(pcm)
        except Exception:
            rms_list.append(0.0)
            pcm_list.append(None)

    valid_pcms = []
    valid_rms = []
    for pcm, rms in zip(pcm_list, rms_list):
        if pcm is not None:
            valid_pcms.append(pcm)
            valid_rms.append(rms)

    if valid_pcms:
        batch_results = await vad.is_speech_batch(valid_pcms, valid_rms)
    else:
        batch_results = []

    vad_results = []
    batch_idx = 0
    for pcm in pcm_list:
        if pcm is not None:
            vad_results.append(batch_results[batch_idx])
            batch_idx += 1
        else:
            vad_results.append(False)

    return bytes(all_pcm), rms_list, vad_results


async def _process_audio_metrics_and_gates(
    frames: list, state: dict, decoder: opuslib.Decoder = None
) -> tuple[bool, float, float, opuslib.Decoder]:
    """Decode the utterance and apply the cheap pre-STT gates.

    Returns:
        (passed, avg_rms, speech_ratio, decoder): `passed` is False when the
        audio is too quiet (ENERGY_THRESHOLD) or too little of it is speech
        (MIN_SPEECH_RATIO) — in that case Whisper is skipped entirely, saving
        a network round trip on every background-noise burst.

    The decoder is created lazily and always returned, so the caller can keep
    reusing one decoder per session (opus state must survive between cuts).
    """
    dec = decoder or opuslib.Decoder(16000, 1)
    _, rms_list, vad_results = await decode_opus_frames(frames, dec, state["vad"])

    avg_rms = sum(rms_list) / len(rms_list) if rms_list else 0.0
    speech_frames = sum(1 for v in vad_results if v)
    speech_ratio = speech_frames / len(vad_results) if vad_results else 0.0

    if avg_rms < ENERGY_THRESHOLD:
        logger.info(
            f"🔇 [Energy Gate] RMS={avg_rms:.4f} < {ENERGY_THRESHOLD}, skipping Whisper"
        )
        return False, avg_rms, speech_ratio, dec

    if speech_ratio < MIN_SPEECH_RATIO and not state.get("_barge_only"):
        # In barge mode the audio is dominated by our own TTS, so the ratio
        # says nothing about the user's «заткнись»; STT decides instead
        # (anything but the stop word is discarded afterwards).
        logger.info(
            f"🔇 [Speech Ratio] {speech_ratio:.1%} < {MIN_SPEECH_RATIO}, skipping Whisper"
        )
        return False, avg_rms, speech_ratio, dec

    return True, avg_rms, speech_ratio, dec


def _check_speaker_lock(uid: str, sid: str) -> bool:
    """Claim the global speaker turn for one session (cross-device de-dup).

    Two satellites often hear the same person at once; without a lock both
    would run the pipeline and the LLM would answer twice.

    Args:
        uid: recognised speaker id ("unknown" counts as its own speaker).
        sid: session that wants to speak.
    Returns:
        bool: True when this session may proceed (it also acquires/refreshes
        the lock, 30 s TTL); False when the same uid is already active on a
        *different* session — the duplicate is dropped.
    Side effects: module-global _active_speaker_lock; expired locks are
    cleared on the way in, so a crashed session cannot block the system.
    """
    global _active_speaker_lock
    now = time.time()
    if _active_speaker_lock and _active_speaker_lock["expires"] < now:
        _active_speaker_lock = None
    if (
        _active_speaker_lock
        and _active_speaker_lock["uid"] == uid
        and _active_speaker_lock["sid"] != sid
    ):
        logger.info(
            f"🔇 [Multi] Speaker '{uid}' already active on {_active_speaker_lock['sid']}, skipping duplicate"
        )
        return False
    _active_speaker_lock = {"uid": uid, "sid": sid, "expires": now + 30}
    return True


_STOP_WAKE_PREFIXES = ("компьютер", "комп", "домовой", "добби")


def is_stop_command(text: str) -> bool:
    """True for the emergency stop word, with an optional wake prefix.

    One word, no synonyms (the camera path's rule): «заткнись» and
    «компьютер, заткнись!» stop; «молчи» / «хватит» stay ordinary commands.
    """
    clean = re.sub(r"[^\w\s]", " ", str(text or "").lower()).split()
    while clean and clean[0] in _STOP_WAKE_PREFIXES:
        clean.pop(0)
    return clean == [camera_client.STOP_WORD]


async def _esp_emergency_stop(device_ws: WebSocket, state: dict) -> bool:
    """Cancel the current ESP turn on the stop word; True if one was active.

    Nothing is cancelled here directly: the flag makes the TTS streamer stop
    within one frame and the player drain without playing, and the turn's own
    finaliser speaks the confirmation and returns to standby (so the audio
    never interleaves). With no active turn the confirmation is spoken right
    away.
    """
    active = (
        state.get("status") == "SPEAKING" or bool(state.get("tts_started"))
    )
    logger.info(f"🛑 [Stop] stop word on ESP (active turn: {active})")
    state["stop_requested"] = True
    wd = state.get("watchdog")
    if wd is not None:
        try:
            wd.cancel()
        except Exception:
            pass
        state["watchdog"] = None
    if not active:
        state["stop_requested"] = False
        await generate_and_stream_tts(
            camera_client._STOP_CONFIRM_PHRASE, device_ws, state["sid"], state
        )
        await reset_to_standby(device_ws, state)
    return active


async def _handle_successful_transcription(
    txt: str, uid: str, state: dict, device_ws: WebSocket, _t0: float, _t_stt: float
):
    """Run the accepted transcript through the LLM dispatch paths.

    Args:
        txt: validated transcript.
        uid: speaker id from fetch_speaker_id().
        state: session state (mutated: status, last_text, watchdog, timing).
        device_ws: satellite WebSocket.
        _t0: timestamp of the pipeline start (VAD trigger), for latency logs.
        _t_stt: timestamp right after STT returned.

    Behaviour by backend:
      * LLM_BACKEND in (hermes, cascade) -> _dispatch_hermes() streams the
        reply through the queue player.
      * legacy Nanobot -> text pushed over nano_ws, watchdog armed; if the
        brain is connected but has no chat_id yet, the user is told the
        system is not ready; if it is not connected at all, the transcript
        itself is spoken back as a fallback so the turn never ends in silence.
    Early exit: a failed `stt` send to the device (disconnected) aborts
    before any LLM work is done.
    """
    state["_rejected_count"] = 0
    _t_transcribed = time.time()
    state["_stt_time"] = _t_transcribed
    # Transcript logging is opt-in; by default only the length is logged so
    # what the user said stays out of the shared container logs.
    if LOG_TRANSCRIPTIONS:
        logger.info(f"🗣 [User: {uid}] Transcribed: '{txt}'")
    else:
        logger.info(f"🗣 [User: {uid}] Transcribed: [REDACTED] ({len(txt)} chars)")
    state["last_activity"] = _t_transcribed
    state["last_text"] = txt
    # The media-link delivery (clip) needs the speaker's Telegram chat.
    state["last_uid"] = uid

    if is_stop_command(txt):
        await _esp_emergency_stop(device_ws, state)
        return

    # A barge-in utterance (heard while this satellite was speaking) is only
    # allowed to say «заткнись»; anything else is our own echo and must not
    # reach the LLM as a command.
    if state.pop("_barge_only", False):
        logger.info("🔇 [Barge] not a stop word; ignoring")
        state["status"] = "LISTENING"
        return

    if state.get("nanobot_chat_id"):
        set_cached_chat_id(state["mac"].lower(), state["nanobot_chat_id"])

    # Fillers ("подожди", "один момент"...) buy the user time instead of
    # ending the turn — refresh the idle timer so standby does not cut them.
    if any(p in txt.lower() for p in HOLD_PHRASES):
        logger.info("🛑 [Hold] Detected hold phrase, extending listening")
        state["last_activity"] = time.time()

    # Show the transcript on the satellite display (subtitle). If the device
    # is gone there is nothing to answer — abort before touching the LLM.
    try:
        await device_ws.send_json(
            {"type": "stt", "text": txt, "session_id": state["sid"]}
        )
    except Exception:
        return

    # --- LLM dispatch: Hermes/Cascade backend or legacy Nanobot ---
    if LLM_BACKEND in ("hermes", "cascade") and llm_backend is not None:
        await _dispatch_hermes(txt, uid, state, device_ws, _t0, _t_stt)
    else:
        nano_ws = state.get("nano_ws")
        if nano_ws and not nano_ws.closed:
            chat_id = state.get("nanobot_chat_id")
            if not chat_id:
                logger.warning(
                    "⚠️ [Pipeline] Nanobot connected but no chat_id yet, waiting..."
                )
                state["status"] = "SPEAKING"
                await generate_and_stream_tts(
                    "Система не готова, повторите.", device_ws, state["sid"], state
                )
                await reset_to_standby(device_ws, state)
                return

            speaker_name = (
                DISPLAY_NAME_MAP.get(uid) or SPEAKER_NAME_MAP.get(uid, uid)
            )
            payload = {
                "type": "message",
                "chat_id": chat_id,
                "content": txt,
                "user_id": uid,
                "user_name": speaker_name,
                "voice_reply": True,
            }
            if state.get("handler"):
                state["handler"].reset_timing()
            await nano_ws.send_json(payload)
            _t_nano = time.time()
            logger.info(
                f"⏱ [Timing] Sent to Nanobot: {_t_nano-_t_stt:.2f}s after STT | "
                f"total={_t_nano-_t0:.2f}s since VAD trigger"
            )

            try:
                await device_ws.send_json(
                    {"type": "tts", "state": "start", "session_id": state["sid"]}
                )
            except Exception:
                return
            state["status"] = "SPEAKING"
            state["tts_started"] = True
            state["watchdog_fired"] = False

            if state.get("watchdog"):
                state["watchdog"].cancel()
            # Arm the watchdog (call_later handle lives in state so any later
            # chunk can cancel it): if the brain stays silent for
            # WATCHDOG_TIMEOUT seconds, watchdog_timeout() apologises and
            # re-opens the mic instead of leaving dead air.
            state["watchdog"] = asyncio.get_event_loop().call_later(
                WATCHDOG_TIMEOUT,
                lambda: create_tracked_task(watchdog_timeout(device_ws, state), state),
            )
        else:
            logger.warning(
                "⚠️ [Pipeline] Nanobot not connected, falling back to direct TTS"
            )
            state["status"] = "SPEAKING"
            await generate_and_stream_tts(txt, device_ws, state["sid"], state)
            await reset_to_standby(device_ws, state)




async def _dispatch_hermes(txt, uid, state, device_ws, _t0, _t_stt):
    """Send transcribed text to HermesBackend and stream the reply to TTS.

    Used for LLM_BACKEND=hermes and =cascade (backends.CascadeBackend is the
    L1-router entry point of the three-level cascade).

    Steps: notify the device that speech starts, arm the watchdog, create a
    sentence queue + player task, hand the queue to the backend (it pushes
    sentences and finally None), wait for playback to drain (120 s hard cap),
    then open the follow-up window instead of going to standby.

    Turn end parity: this used to end with an unconditional reset_to_standby(),
    which put the satellite IDLE right after the reply — including after the
    gateway itself asked a question, so the answer had nowhere to land (the
    firmware's own post-TTS `listen:start` was in addition rejected as a false
    wake by the 1.5 s cooldown). It now runs _finalize_turn_followup(), the
    same finaliser the legacy Nanobot path uses: question -> 30 s of LISTENING
    with the screen at 100 %, statement -> 10 s of LISTENING.

    Side effects: state status/tts_started/watchdog/reply_sentences are
    mutated; the turn's single closing `tts stop` is emitted from the playback
    `finally` below on every exit path, so the satellite always leaves
    SPEAKING;
    on completion _finalize_turn_followup() always opens a LISTENING window
    (question -> 30 s, statement -> 10 s, post-watchdog apology ->
    10 s), so a reply — or the watchdog's own "repeat please" — is always
    answerable without a fresh wake word.
    Failure modes: a dead device WS is tolerated (send errors swallowed), a
    stalled player is cancelled by the timeout.
    """
    # Fallback chat_id: deterministic per MAC so context survives even when
    # the legacy Nanobot session never announced one.
    chat_id = state.get("nanobot_chat_id") or make_chat_id(state["mac"])
    try:
        await device_ws.send_json(
            {"type": "tts", "state": "start", "session_id": state["sid"]}
        )
    except Exception:
        pass
    state["status"] = "SPEAKING"
    state["tts_started"] = True
    state["watchdog_fired"] = False
    # Spoken-reply accumulator for question detection: _hermes_player_task()
    # appends every sentence it actually plays, _finalize_turn_followup()
    # consumes it. Initialised per turn so a leftover from a previous turn
    # (e.g. one abandoned by a timeout) can never skew the new verdict.
    state["reply_sentences"] = []
    # Watchdog for the whole turn; the first played sentence cancels it
    # (see _hermes_player_task.play), so a long-but-alive reply never
    # triggers the apology.
    if state.get("watchdog"):
        state["watchdog"].cancel()
    state["watchdog"] = asyncio.get_event_loop().call_later(
        WATCHDOG_TIMEOUT,
        lambda: create_tracked_task(watchdog_timeout(device_ws, state), state),
    )

    # Producer/consumer: the backend pushes sentences into q and finally None;
    # _hermes_player_task consumes them. The player is awaited in `finally`
    # so a backend exception still drains (or cancels) the playback task —
    # otherwise audio could keep streaming after the turn was abandoned.
    q: asyncio.Queue = asyncio.Queue()
    player_task = asyncio.create_task(_hermes_player_task(q, device_ws, state))
    try:
        # Backstop (13.12.2026 wave 2.2): bound the await by the backend's
        # own total + margin so a hung backend cannot park the satellite's
        # receive loop forever (its watchdog apology already fired, but
        # this await never returned). The finally below puts the None
        # sentinel the player is waiting for.
        await asyncio.wait_for(
            llm_backend.generate_response(
                text=txt,
                session_id=chat_id,
                stream_name=state.get("mac", "device"),
                response_queue=q,
                # ESP32 has no per-turn wake kind (unlike a camera's _wake_kind),
                # so it always uses the single primary backend: no Dobbi persona.
                # The honorific still travels with the turn so the router can
                # address the speaker when a Dobbi persona is supplied by a source
                # that has one (camera/Telegram).
                persona="",
                honorific=_current_honorific(uid),
            ),
            timeout=backends.call_budget(llm_backend),
        )
    except (asyncio.TimeoutError, TimeoutError):
        logger.warning("backend call timed out; ending the ESP32 turn")
    finally:
        # A cancelled backend cannot send its None sentinel; put one so
        # the player drains and exits instead of hanging to its own cap.
        try:
            q.put_nowait(None)
        except Exception:
            pass
        # 120 s playback cap: far above any single reply, but bounded so a
        # stuck Opus stream cannot wedge the session forever.
        try:
            await asyncio.wait_for(player_task, timeout=120.0)
        except asyncio.TimeoutError:
            player_task.cancel()
        # Always emit the ONE closing `tts stop` of this turn, on every exit
        # path (normal end, backend exception, playback cancel). It is the
        # signal that lets the satellite re-arm its microphone; the follow-up
        # window opened below is unreachable for the user without it.
        await send_tts_stop(device_ws, state)
    _t_done = time.time()
    logger.info(
        f"⏱ [Timing] Hermes reply done: {_t_done-_t_stt:.2f}s after STT | "
        f"total={_t_done-_t0:.2f}s since VAD trigger"
    )
    # Turn end: open the follow-up window (question -> 30 s, statement -> 10 s)
    # instead of dropping to standby, so the satellite can answer the reply we
    # just produced without a fresh wake word.
    #
    # Runs UNCONDITIONALLY, watchdog apology included. The old code called
    # reset_to_standby() here unconditionally as well, which cut dead the very
    # LISTENING window watchdog_timeout() had just opened for its apology.
    # _finalize_turn_followup() re-opens LISTENING in both of its branches, so
    # that window survives — only the idle timer is refreshed and the question
    # verdict re-judged (post-watchdog it is almost always a statement: play()
    # cancels the watchdog on the FIRST sentence attempt, so the watchdog can
    # only fire before anything was appended to reply_sentences; the apology
    # itself goes through generate_and_stream_tts(), never through the player).
    spoken_reply = "".join(state.pop("reply_sentences", []))
    has_question = await _finalize_turn_followup(device_ws, state, spoken_reply)
    logger.info(
        f"👂 [Hermes] Follow-up window: {'question -> 30s' if has_question else 'statement -> 10s'}"
        + (" (post-watchdog)" if state.get("watchdog_fired") else "")
    )


async def _hermes_player_task(q: asyncio.Queue, device_ws, state):
    """Play reply sentences back-to-back with one-ahead synth prefetch.

    Sentence N+1 is synthesized while sentence N plays, hiding Edge-TTS
    latency (sequential synth-then-play left 1-4 s of silence between
    sentences — heard as stutter). Sentences that arrive after the
    watchdog apology are dropped instead of played stale.

    Every sentence that actually reaches the speaker is also appended to
    state["reply_sentences"] — _finalize_turn_followup() probes that text for
    a question to pick the follow-up window (30 s vs 10 s), mirroring what
    NanobotResponseHandler.full_response_text does for the legacy backend.
    Only played sentences count: dropped/stale ones never reached the user.
    """

    def start_synth(text):
        """Start (do not await) MP3 synthesis for one sentence, returning the task.

        The queue item may be a TTSentence carrying .speed (emotion -> speed
        map in backends.py); a plain str — ack, apology — reads as neutral.
        """
        return asyncio.create_task(
            synthesize_tts_mp3(text, state, getattr(text, "speed", 1.0))
        )

    async def play(mp3_data, text: str):
        """Stream one sentence to the device and disarm the watchdog.

        The watchdog is cancelled only AFTER audio actually flows: proof that
        the upstream L1/L2/L3 chain is alive, so a slow tail of the reply can
        no longer trigger a duplicate apology. `text` is appended to
        state["reply_sentences"] only when the stream actually succeeded, so
        question detection judges exactly what the user heard.
        """
        streamed = False
        try:
            # send_stop=False: the WHOLE turn is one audio unit, the closing
            # `tts stop` is emitted once by _dispatch_hermes() (send_tts_stop).
            # The satellite re-arms its microphone by itself on `tts stop`
            # (it then sends `listen:start`), but only while it still counts
            # itself as LISTENING — it drops to IDLE after ~10 s with no `stt`
            # reply from us, and a `tts stop` from IDLE does NOT re-arm it.
            # Stopping after every sentence therefore stranded the device in
            # LISTENING between sentences (it timed out, then ignored the
            # FINAL stop as well), so the follow-up window opened by
            # _finalize_turn_followup() received zero frames — observed on
            # 2026-09-27: 1-2-sentence replies followed up fine, the 8-sentence
            # 104 s reply did not. One start / one stop keeps the device in
            # SPEAKING for exactly as long as we are speaking.
            streamed = await stream_tts_pcm(
                mp3_data, device_ws, state["sid"], state, send_stop=False
            )
        except Exception as e:
            logger.error(f"❌ [Hermes] TTS player error: {e}")
        # Audio is flowing — upstream proved alive, drop the guard so a
        # slow tail of the reply can't trigger a duplicate apology.
        wd = state.get("watchdog")
        if wd is not None:
            try:
                wd.cancel()
            except Exception:
                pass
            state["watchdog"] = None
        # Remember what the user actually heard: question detection at turn
        # end reads exactly this, never the raw (unspoken) queue contents.
        if streamed and text:
            state.setdefault("reply_sentences", []).append(text + " ")

    async def prefetch_next():
        """Take the NEXT queue item and start its synthesis right away.

        Runs CONCURRENTLY with the playback of the current sentence. The old
        shape awaited this item BEFORE play(), i.e. it gated sentence N on
        sentence N+1: the ack «Секунду, занимаюсь…» (11:39:26) stayed unsaid
        for 12 s — until L2 produced its first sentence at 11:39:38 — which
        is exactly the silence the ack exists to cover. Waiting here while
        the current sentence streams keeps the one-ahead property (N+1's
        Edge-TTS latency is hidden under N's playback) without holding N
        hostage to N+1.

        Returns (text, synth_task); a None item or an already-fired watchdog
        yields no task — nothing to synthesise, nothing to play.
        """
        while True:
            item = await q.get()
            if isinstance(item, backends.PreviewImage):
                # Not speech: show it and keep draining for the next sentence.
                await show_preview(device_ws, state, item)
                continue
            if isinstance(item, backends.LinkItem):
                await deliver_link(state, item)
                continue
            if isinstance(item, backends.CallRequest):
                create_tracked_task(place_sip_call(item), state)
                continue
            if isinstance(item, backends.CallAction):
                create_tracked_task(answer_call(item), state)
                continue
            if item is None or state.get("watchdog_fired"):
                return item, None
            return item, start_synth(item)

    first, first_synth = await prefetch_next()
    if first is None:
        return  # backend produced nothing (empty reply or early error)
    synth_task = first_synth
    # Text belonging to the in-flight synth task; travels alongside it because
    # the queue only carries strings, not the (text, mp3) pairing.
    synth_text = first if synth_task is not None else None
    nxt_get: asyncio.Task | None = None
    try:
        while True:
            # Started BEFORE the current sentence is awaited: while we wait
            # for (and then play) sentence N, sentence N+1's text arrives
            # here and its synthesis begins — the overlap the pipeline wants,
            # now without delaying this sentence's playback.
            nxt_get = asyncio.create_task(prefetch_next())
            mp3 = await synth_task if synth_task is not None else None
            synth_task, spoken_text = None, synth_text
            synth_text = None
            if state.get("stop_requested"):
                # Shut up: drop the rest of the reply without playing it.
                nxt, nxt_task = await nxt_get
                if nxt_task is not None:
                    nxt_task.cancel()
                if nxt is None:
                    return
                continue
            if state.get("watchdog_fired"):
                nxt, nxt_task = await nxt_get
                if nxt_task is not None:
                    nxt_task.cancel()
                if nxt is None:
                    return
                continue  # stale: apology already spoken, keep draining
            # Play THIS sentence as soon as it is ready; the next queue item
            # is awaited afterwards (see prefetch_next).
            if mp3 is not None:
                await play(mp3, spoken_text)
            nxt, synth_task = await nxt_get
            synth_text = nxt if synth_task is not None else None
            if state.get("watchdog_fired") and synth_task is not None:
                synth_task.cancel()  # stale: apology already spoken
                synth_task, synth_text = None, None
            if nxt is None:
                return  # None is the backend's end-of-stream marker
    finally:
        # A timeout/cancel from _dispatch_hermes must not strand a pending
        # q.get() task (child tasks are not cancelled with their parent).
        if nxt_get is not None and not nxt_get.done():
            nxt_get.cancel()


async def _handle_rejected_transcription(
    txt: str,
    uid: str,
    state: dict,
    device_ws: WebSocket,
    avg_rms: float,
    speech_ratio: float,
    frames_len: int,
):
    state.pop("_barge_only", None)
    """Handle a turn whose transcript failed is_valid_text() (or was empty).

    Args mirror the diagnostics: avg_rms/speech_ratio/frames_len explain WHY
    the cut was suspicious, `txt` shows what Whisper produced (empty text =
    likely noise, gibberish = likely echo/hallucination). The rejection counter
    (_rejected_count) makes consecutive failures visible in the logs.

    Side effect: returns the device to standby — the user must wake it again,
    which is the cheapest way to shake off a false cut.
    """
    _rej_count = state.get("_rejected_count", 0) + 1
    state["_rejected_count"] = _rej_count
    if not txt:
        logger.warning(
            f"🔇 [Diag] Whisper returned EMPTY — RMS={avg_rms:.4f}, speech_ratio={speech_ratio:.2f}, "
            f"frames={frames_len}, rejected#{_rej_count}"
        )
    else:
        logger.warning(
            f"⚠ [Pipeline] Rejected transcription (text='{txt}') from user '{uid}' "
            f"(rejected#{_rej_count})"
        )
    await reset_to_standby(device_ws, state)


ESP_STOP_BARGE = os.getenv("ESP_STOP_BARGE", "false").strip().lower() in (
    "1", "true", "yes", "on"
)


async def process_audio_and_send(
    frames: list, state: dict, device_ws: WebSocket, decoder: opuslib.Decoder = None
):
    """The STT pipeline: one cut utterance from VAD to LLM dispatch.

    Args:
        frames: Opus frames accumulated between wake and cut.
        state: session state (status transitions PROCESSING -> LISTENING /
        SPEAKING, timing stamps for the latency logs).
        device_ws: satellite WebSocket.
        decoder: reuse the session's Opus decoder (stateful).

    Gate order (cheapest first, so noise costs nothing):
      1. echo guard — skip while our own TTS is still playing (the mic would
         hear the speaker);
      2. min frame count (15 ≈ 0.9 s) — too short to be a command;
      3. energy + speech-ratio thresholds (_process_audio_metrics_and_gates);
      4. after STT: speaker-lock de-dup, then is_valid_text().
    Side effects: spawns the emotion "thinking" animation plus parallel
    speaker-ID and Whisper tasks; any unexpected exception returns the
    device to standby instead of leaving it stuck in PROCESSING.
    """
    _t0 = time.time()
    if time.time() < camera_client.GLOBAL_TTS_UNTIL:
        if ESP_STOP_BARGE:
            # Barge-in: transcribe anyway, but only a stop word may act on it
            # (anything else is our own tail, discarded after STT). This also
            # covers the 3 s margin AFTER playback, where the user usually
            # says «заткнись» and the old status==SPEAKING test dropped it.
            state["_barge_only"] = True
        else:
            # GLOBAL_TTS_UNTIL is set by stream_tts_pcm() for playback + 3 s;
            # the guard keeps the satellite from transcribing its own voice.
            logger.info("🔇 [Pipeline] Skipping — TTS playback active (echo guard)")
            state["status"] = "LISTENING"
            return
    if len(frames) < 15:
        logger.info(
            f"🔇 [Pipeline] Too few frames ({len(frames)}), likely noise — skipping STT"
        )
        # Every early exit clears the stop-only flag: a leaked one would
        # silently discard the next real command as "barge echo".
        state.pop("_barge_only", None)
        state["status"] = "LISTENING"
        return
    try:
        passed, avg_rms, speech_ratio, dec = await _process_audio_metrics_and_gates(
            frames, state, decoder
        )
        logger.info(
            f"📊 [Timing] VAD→ready: {time.time()-_t0:.2f}s | RMS={avg_rms:.4f}, speech_ratio={speech_ratio:.2f}, frames={len(frames)}"
        )
        if not passed:
            state.pop("_barge_only", None)
            state["status"] = "LISTENING"
            return

        audio = pack_ogg(frames)
        _t_packed = time.time()

        # Speaker ID and Whisper run concurrently: two independent HTTP calls
        # whose combined latency dominates the turn, so overlap them.
        create_tracked_task(trigger_emotion("thinking", device_ws, state["sid"]), state)
        sess = state["http_session"]
        uid_task = create_tracked_task(fetch_speaker_id(audio, sess), state)
        stt_task = create_tracked_task(fetch_transcription(audio, sess), state)
        uid, txt = await asyncio.gather(uid_task, stt_task)
        _t_stt = time.time()

        logger.info(
            f"⏱ [Timing] Pack={_t_packed-_t0:.2f}s STT+ID={_t_stt-_t_packed:.2f}s | "
            f"{len(audio)} bytes, rms={avg_rms:.4f}, speech_ratio={speech_ratio:.2f}"
        )

        if is_stop_command(txt):
            # Before the speaker lock and validity gates: «заткнись» from a
            # second person must stop the dialogue even while someone else
            # holds the turn lock (21.12.2026: the lock dropped it).
            await _esp_emergency_stop(device_ws, state)
            return

        if not _check_speaker_lock(uid, state["sid"]):
            state["status"] = "LISTENING"
            return

        if is_valid_text(txt):
            await _handle_successful_transcription(
                txt, uid, state, device_ws, _t0, _t_stt
            )
        else:
            await _handle_rejected_transcription(
                txt, uid, state, device_ws, avg_rms, speech_ratio, len(frames)
            )

    except Exception as e:
        logger.error(f"❌ Pipeline Error: {e}")
        state.pop("_barge_only", None)
        await reset_to_standby(device_ws, state)


# ==========================================
# TTS & EMOTION
# ==========================================
async def _synthesize_tts_mp3_url(
    text: str, state: dict, speed: float = 1.0, url: str = "",
) -> bytes | None:
    """Synthesize text to MP3 via one TTS endpoint (`url=""` => TTS_URL).

    Args:
        text: sentence to speak (already stripped of emotion tags).
        state: session state — only state["http_session"] is used.
        speed: playback speed (emotion -> speed map in backends.py, carried
            on TTSentence). The `speed` key is added to the payload ONLY
            when it differs from 1.0, so the edge_tts fallback keeps the
            exact payload it always got.
    Returns:
        bytes | None: MP3 payload, or None on non-200 responses/errors.

    The OpenAI-style /v1/audio/speech contract (model, voice, response_format)
    is used so any compatible server (edge_tts sidecar here) can be swapped in
    via TTS_URL. "Cannot call" errors are filtered from the log because they
    are the expected noise of a device that disconnected mid-turn.
    """
    logger.info(f"🔊 [TTS] Synthesizing: '{text}'")
    try:
        sess = state["http_session"]
        payload = {
            "model": TTS_MODEL,
            "input": text,
            # Per-source override (Telegram speaks as Добби). Empty keeps the
            # global voice, so ESP32 and the default path are byte-identical.
            "voice": state.get("tts_voice") or TTS_VOICE,
            "response_format": "mp3",
        }
        if speed and speed != 1.0:
            payload["speed"] = speed
        headers = {"Content-Type": "application/json"}
        if TTS_API_KEY:
            headers["Authorization"] = f"Bearer {TTS_API_KEY}"
        async with sess.post(url or TTS_URL, json=payload, headers=headers, timeout=30) as r:
            if r.status == 200:
                return await r.read()
            logger.error(f"❌ [TTS] API Error: {await r.text()}")
    except Exception as e:
        if "Cannot call" not in str(e):
            logger.error(f"❌ [TTS] Error: {e}")
    return None


_TTS_CHAIN = None


def _tts_chain():
    """The persistent TTS provider chain (module singleton since 13.12.2026
    wave 2.3). Built ONCE so breaker state (failure counters, cooldown)
    survives across calls — a fresh chain per synthesis reset it every
    time and the breaker could never trip. The closures read the TTS_*
    globals at CALL time, so apply_tts_backend's rebinding still takes
    effect; switching engines resets the singleton explicitly there."""
    global _TTS_CHAIN
    if _TTS_CHAIN is None:
        async def primary(t, s, sp):
            got = await _synthesize_tts_mp3_url(t, s, sp, TTS_URL)
            if got is None:
                raise RuntimeError("primary TTS returned no audio")
            return got

        async def backup(t, s, sp):
            fb = os.getenv("TTS_FALLBACK_URL", "").strip()
            got = await _synthesize_tts_mp3_url(t, s, sp, fb)
            if got is None:
                raise RuntimeError("fallback TTS returned no audio")
            return got

        _TTS_CHAIN = providers.ProviderChain("tts", [
            providers.Provider("primary", primary),
            providers.Provider("fallback", backup),
        ])
    return _TTS_CHAIN


async def synthesize_tts_mp3(text: str, state: dict, speed: float = 1.0) -> bytes | None:
    """Public entry point: the TTS chain when a backup endpoint is configured.

    Without TTS_FALLBACK_URL this is exactly the old single-call path, so the
    ESP32 and Telegram sources are unchanged. With one, a failed or empty
    primary serves from the backup and the downgrade is logged by name — no
    more 'the room said nothing' with no line saying which engine died.
    """
    fallback = os.getenv("TTS_FALLBACK_URL", "").strip()
    if not TTS_URL and not fallback:
        # No primary, no preset URL and no backup: speak nothing, log by name.
        # The caller turns None into the spoken apology. (With only a backup
        # configured the chain below still runs and uses it.)
        logger.error("❌ [TTS] no TTS_URL configured (set TTS_URL or TTS_<NAME>_URL + TTS_BACKEND)")
        return None
    if not fallback:
        return await _synthesize_tts_mp3_url(text, state, speed, TTS_URL)

    try:
        res = await _tts_chain().call(text, state, speed)
        return res.value
    except Exception as exc:                                       # noqa: BLE001
        logger.error(f"❌ [TTS] all providers failed: {exc!r}")
        return None


async def _telegram_tts(text: str, sess: aiohttp.ClientSession | None) -> bytes | None:
    """Adapter for telegram_client: synthesize_tts_mp3() reads its session
    from state["http_session"], the bot passes a bare one. The whole Telegram
    source speaks as Добби (user's decision 25.11), so its voice is aidar —
    the same speaker the camera uses for Dobbi turns, not the global baya.
    The bot re-encodes the MP3 to ogg/opus itself."""
    # aidar is a Silero speaker. On edge/coqui it would 400 and cost a whole
    # sentence, exactly the man's-voice incident of 10.11 in reverse.
    silero = (
        TTS_BACKEND_ACTIVE == "silero"
        or ":5053" in TTS_URL or ":5054" in TTS_URL
    )
    dobbi_voice = (os.getenv("TTS_VOICE_DOBBI", "") or "aidar") if silero else ""
    return await synthesize_tts_mp3(
        text, {"http_session": sess, "tts_voice": dobbi_voice}
    )


async def stream_tts_pcm(
    mp3_data: bytes,
    device_ws: WebSocket,
    session_id: str,
    state: dict,
    send_stop: bool = True,
) -> bool:
    """Stream pre-synthesized MP3 to the device. Returns True on success.

    Pipeline: pydub decodes the MP3 -> re-samples to 16 kHz mono s16 (the
    contract negotiated in `hello`) -> Opus-encodes 60 ms frames -> sends them
    as binary WS messages, paced against a virtual clock so the speaker plays
    at real time instead of being flooded.

    Args:
        mp3_data: complete MP3 of one utterance.
        session_id: satellite session id echoed in the control events.
        state: session state; only used when truthy (a bare `None` is
            tolerated so shared helpers can call this without a session).
        send_stop: send the closing `tts stop` event — False while more
            segments of the SAME utterance follow (the continuous legacy
            Nanobot stream and the cascade/hermes sentence player), so the
            device keeps one open audio unit and only sees a single `tts stop`
            at the very end of the turn. Only that final stop makes the
            satellite re-arm its microphone for the follow-up window.

    Side effects: sets camera_client.GLOBAL_TTS_UNTIL (echo guard for the
    whole gateway) and state["tts_cooldown_until"] (+1.5 s) so VAD ignores
    the loudness tail of our own playback.
    Failure modes: returns False on send failures or decode errors; "Cannot
    call" errors (device already closed) are suppressed from the logs.
    """
    try:
        if not state or not state.get("tts_started"):
            # Announce the start exactly once per utterance; without it the
            # firmware does not open the speaker path.
            try:
                await device_ws.send_json(
                    {"type": "tts", "state": "start", "session_id": session_id}
                )
            except Exception:
                return False
            if state:
                state["tts_started"] = True

        # Decode off the loop thread (13.12.2026 wave 2.1): pydub shells
        # out to ffmpeg synchronously.
        pcm_data = await asyncio.to_thread(decode_mp3_to_pcm, mp3_data, 16000)

        # Extend the gateway-wide echo guard by the exact playback duration
        # (bytes / (16000 samples/s * 2 bytes/sample)) plus a 3 s margin for
        # the room's reverb tail.
        camera_client.GLOBAL_TTS_UNTIL = time.time() + len(pcm_data) / (16000 * 2) + 3.0

        # Encoder cached in the session (setdefault): creating it per call
        # would reset internal state and cost a fresh codec instance each
        # sentence. "voip" mode trades bitrate for low delay.
        enc = state.setdefault("tts_encoder", opuslib.Encoder(16000, 1, "voip"))
        frame_size = 960          # samples per Opus packet (60 ms @ 16 kHz)
        chunk_size = frame_size * 2  # int16 -> 2 bytes per sample
        _tts_start = time.time()

        start_stream = time.perf_counter()
        next_chunk_time = start_stream

        for i in range(0, len(pcm_data), chunk_size):
            if state and state.get("stop_requested"):
                logger.info("🛑 [TTS] stopped by the stop word")
                # The guard was sized for the whole sentence; only a reverb
                # tail of what played is left, so other rooms must not stay
                # deaf for the unplayed remainder.
                camera_client.GLOBAL_TTS_UNTIL = time.time() + 0.3
                break
            chunk = pcm_data[i : i + chunk_size]
            if len(chunk) < chunk_size:
                chunk += b"\x00" * (chunk_size - len(chunk))
            opus_frame = enc.encode(chunk, frame_size)

            try:
                await device_ws.send_bytes(opus_frame)
            except Exception as e:
                logger.error(f"❌ [TTS] Send failed mid-stream: {e}")
                return False

            # Real-time pacing: advance a virtual clock by the frame's
            # duration (60 ms) and sleep the remainder, so frames leave the
            # gateway at playback speed. Sending faster would just buffer in
            # the firmware (and defeat the echo guard timing above).
            next_chunk_time += 0.06
            sleep_duration = next_chunk_time - time.perf_counter()
            if sleep_duration > 0:
                await asyncio.sleep(sleep_duration)

        _tts_end = time.time()
        logger.info(f"⏱ [Timing] TTS done: {_tts_end - _tts_start:.1f}s playback")
        logger.info("✅ [TTS] Audio stream completed smoothly.")
        # Set TTS cooldown to prevent VAD triggering on our own output
        if state:
            state["tts_cooldown_until"] = time.time() + 1.5
        if send_stop:
            # Each standalone utterance is a self-contained audio unit.
            if state:
                state["tts_started"] = False
            try:
                await device_ws.send_json(
                    {"type": "tts", "state": "stop", "session_id": session_id}
                )
            except Exception:
                pass
        return True
    except Exception as e:
        if "Cannot call" not in str(e):
            logger.error(f"❌ [TTS] Error: {e}")
        return False


async def send_tts_stop(device_ws, state: dict) -> None:
    """Close the turn's open TTS stream (one `tts stop` control event).

    The satellite treats `tts start` -> `tts stop` as a single audio unit: it
    opens the speaker path on start and re-arms the microphone on stop (which
    is what makes the follow-up window answerable without a wake word). The
    closing stop must therefore be sent EXACTLY once per turn and always —
    including turns where nothing reached the speaker at all (every Edge-TTS
    call failed, the backend produced no sentence, playback was cancelled by
    the 120 s cap). Without it the satellite stays in SPEAKING with the mic
    shut and the LISTENING window we open next expires without a single frame,
    as happened on 2026-09-27 15:11 ("no audio received in 10s").

    No-op when no stream is open (tts_started False) — duplicate stops are
    ignored by the firmware, but a stray one would splice the next utterance
    onto a stream the caller believes is closed.

    Failure modes: a dead device WebSocket is swallowed; only the satellite's
    state is stale then, the gateway state is reset regardless.
    """
    if not state.get("tts_started"):
        return
    state["tts_started"] = False
    try:
        await device_ws.send_json(
            {"type": "tts", "state": "stop", "session_id": state["sid"]}
        )
    except Exception:
        pass


async def generate_and_stream_tts(
    text: str, device_ws: WebSocket, session_id: str, state: dict = None
):
    """Compatibility wrapper: synthesize then stream a single utterance.

    Args:
        text: sentence to speak.
        device_ws/session_id: where to send it.
        state: session state; must be provided (it carries the HTTP session
        and the Opus encoder) — without it the call is a logged no-op rather
        than a crash, e.g. during teardown of an already-closed session.
    Silently does nothing when synthesis fails (synthesize_tts_mp3 -> None).
    """
    if not state:
        logger.error("❌ [TTS] generate_and_stream_tts called without state")
        return
    mp3_data = await synthesize_tts_mp3(text, state)
    if mp3_data is not None:
        await stream_tts_pcm(mp3_data, device_ws, session_id, state)


async def trigger_emotion(
    emotion: str, device_ws: WebSocket, session_id: str, logger=logger
):
    """Ask the satellite to switch its display face (`llm` + emotion event).

    The `text: " "` payload is required by the firmware's message schema even
    though no speech follows. Fire-and-forget: a device that already
    disconnected ("Cannot call send") is ignored silently, other failures are
    only warned — cosmetics must never break the audio turn.
    """
    logger.info(f"💡 [Emotion] Setting display face to: '{emotion}'")
    try:
        await device_ws.send_json(
            {"session_id": session_id, "type": "llm", "emotion": emotion, "text": " "}
        )
    except Exception as e:
        if "Cannot call send" not in str(e):
            logger.warning(f"⚠️ [Emotion] Failed to set emotion '{emotion}': {e}")


# ==========================================
# NANOBOT WEBSOCKET RESPONSE HANDLER
# ==========================================
# Emotion tags the brain wraps around sentences ("[neutral]", "[thinking]"...)
# are extracted and sent to the display, then stripped from the spoken text.
EMOTION_REGEX = re.compile(r"\[([a-zA-Z0-9_]+)\]")

class NanobotResponseHandler:
    """Buffers a streaming LLM reply and turns it into speech, sentence by sentence.

    One instance per device connection (stored in state["handler"]). It owns:
      * `buffer` — text chunks not yet spoken;
      * a flush timer (call_later) that bounds how long a partial sentence
        may sit unspoken;
      * a TTS audio queue + single player task, so synthesis of sentence N+1
        overlaps playback of sentence N;
      * `_synth_tasks` — in-flight synthesis jobs awaited before finalising.

    Lifecycle: handle_chunk() per incoming text chunk -> flush() on a complete
    sentence or timer expiry -> _handle_tts() -> after the buffer drains,
    _finalize_response() decides follow-up listening vs standby.

    Failure modes: a dead device WebSocket surfaces as send errors that are
    swallowed per message; if playback fails, _tts_player() stops and the
    next _ensure_tts_player() restarts it.
    """

    def __init__(self, device_ws, state):
        """Bind the handler to one device connection and its session state."""
        self.device_ws = device_ws
        self.state = state
        self.buffer = []           # pending text chunks (not yet spoken)
        self.full_response_text = []  # everything spoken this turn (question detection)
        self.timer = None          # call_later handle for delayed flushes
        self.emotion_regex = EMOTION_REGEX
        self.is_flushing = False   # re-entrancy guard: flush() must not overlap
        self._first_chunk_time = None
        self._last_chunk_time = None
        self._chunk_count = 0
        self.tts_audio_queue: asyncio.Queue = asyncio.Queue()
        self.tts_player_task = None
        self._synth_tasks: set = set()

    async def _tts_player(self):
        """Play pre-synthesized segments back-to-back as one continuous
        stream (no stop/start between segments, so audio is gapless).

        Sends every segment with send_stop=False; the matching single stop is
        emitted later by _await_tts_drained(). Exits on the None sentinel or
        as soon as a send fails (device gone) — _ensure_tts_player() respawns
        it for the next turn.
        """
        while True:
            mp3_data = await self.tts_audio_queue.get()
            if mp3_data is None:
                self.tts_audio_queue.task_done()
                return
            ok = await stream_tts_pcm(
                mp3_data,
                self.device_ws,
                self.state["sid"],
                self.state,
                send_stop=False,
            )
            self.tts_audio_queue.task_done()
            if not ok:
                break
            await asyncio.sleep(0.1)

    async def _send_tts_stop(self):
        """Close the continuous TTS stream (single `tts stop` event).

        Thin wrapper over the shared send_tts_stop() helper — the legacy
        Nanobot path and the cascade/hermes path must agree on the wire
        protocol: no-op when no stream is open (tts_started False), otherwise
        one `tts stop` per audio unit.
        """
        await send_tts_stop(self.device_ws, self.state)

    async def _enqueue_tts(self, text: str):
        """Synthesize in background; player picks it up when ready."""
        mp3_data = await synthesize_tts_mp3(text, self.state)
        if mp3_data is not None:
            await self.tts_audio_queue.put(mp3_data)

    def _ensure_tts_player(self):
        """Start the background player task if it is missing or has finished.

        Lazy start (rather than one per connection) so a session that never
        speaks pays nothing; after a failure the next sentence revives it.
        """
        if self.tts_player_task is None or self.tts_player_task.done():
            self.tts_player_task = create_tracked_task(self._tts_player(), self.state)

    async def _await_tts_drained(self):
        """Wait until all background synthesis and playback has finished,
        then close the continuous TTS stream with a single stop message.

        Order matters: synthesis tasks first (they push into the queue), then
        queue.join() (playback drained), then the stop event. The 30 s timeout
        guarantees a stuck playback cannot block the end of the turn — the
        stop is sent either way.
        """
        while self._synth_tasks:
            await asyncio.sleep(0.05)
        try:
            await asyncio.wait_for(self.tts_audio_queue.join(), timeout=30)
        except asyncio.TimeoutError:
            logger.error("❌ [TTS] Timed out waiting for playback to finish")
        await self._send_tts_stop()

    def reset_timing(self):
        """Clear the per-turn chunk timing stats (called when a new request is
        dispatched so the latency logs describe this turn only)."""
        self._first_chunk_time = None
        self._last_chunk_time = None
        self._chunk_count = 0

    async def handle_chunk(self, chunk: str):
        """Consume one text chunk streamed from the LLM brain.

        Cancels the watchdog (the upstream is demonstrably alive), records
        timing stats and schedules a flush: immediately when the buffer ends
        on a sentence boundary with balanced brackets, otherwise after a
        1.5-2.0 s quiet timer (longer when an emotion tag is still open, so a
        chunk split inside "[neutral]" is never spoken as literal text).
        """
        if self.state.get("watchdog"):
            self.state["watchdog"].cancel()
            self.state["watchdog"] = None
        now = time.time()
        # Log first chunk timing
        if not self._first_chunk_time:
            self._first_chunk_time = now
            self._chunk_count = 0
            t_since_stt = now - self.state.get("_stt_time", now)
            logger.info(
                f"⏱ [Timing] First Nanobot chunk: +{t_since_stt:.1f}s after STT"
            )
        self._chunk_count += 1
        self._last_chunk_time = now
        self.buffer.append(chunk)
        if self.timer:
            self.timer.cancel()
        # Sentence-level flush: start TTS as soon as a complete sentence has
        # arrived instead of waiting for the whole LLM response to finish.
        # Chunks arrive every ~60ms, so a pending timer would be cancelled by
        # the next chunk before it fires; launch the flush immediately instead.
        buffer_str = "".join(self.buffer)
        brackets_balanced = buffer_str.count("[") == buffer_str.count("]")
        delay = 2.0 if not brackets_balanced else 1.5
        self.timer = asyncio.get_event_loop().call_later(
            delay, lambda: create_tracked_task(self.flush(), self.state)
        )
        if brackets_balanced and SENTENCE_END_RE.search(buffer_str) and not self.is_flushing:
            self.timer.cancel()
            self.timer = None
            create_tracked_task(self.flush(), self.state)

    def _process_buffer(self) -> str | None:
        """Take the speakable prefix out of the buffer.

        Returns:
            str | None: the text up to and including the last complete
            sentence (trailing partial text is pushed back into the buffer so
            phrases are never cut mid-thought), or None when an emotion tag
            is still unbalanced — the caller then waits for more chunks.

        Synchronous and deliberately side-effecting: consumes `buffer` and,
        in the None case, re-arms a 0.5 s retry timer.
        """
        text = "".join(self.buffer)
        self.buffer = []

        # If emotion tag is still incomplete, wait for next chunk
        if text.count("[") > text.count("]"):
            self.buffer = [text]
            self.timer = asyncio.get_event_loop().call_later(
                0.5, lambda: create_tracked_task(self.flush(), self.state)
            )
            return None

        # Flush only up to the last complete sentence; any trailing partial
        # text stays in the buffer so phrases are not cut mid-thought and
        # continuation words ("Или", "Если"...) keep flowing into the next
        # segment naturally.
        sentence_matches = list(SENTENCE_END_RE.finditer(text))
        if sentence_matches:
            last_match = sentence_matches[-1]
            trailing = text[last_match.end() :]
            if trailing.strip():
                text = text[: last_match.end()]
                self.buffer = [trailing] + self.buffer

        return text

    async def _handle_disconnect(self, clean_text: str) -> bool:
        """Honour a `[disconnect]` command emitted by the brain.

        The tag means "the user asked to end the session": any text before it
        is spoken first (so the acknowledgement is heard), then the device
        WebSocket is closed.

        Returns:
            bool: True when the tag was present (the caller must stop
            processing this flush); False means normal speech continues.
        """
        if "[disconnect]" not in clean_text:
            return False

        clean_text = clean_text.replace("[disconnect]", "").strip()
        if clean_text:
            logger.info(
                f"📝 [TTS Input] Sending to TTS: '{clean_text[:100]}...' (len={len(clean_text)})"
            )
            try:
                await self.device_ws.send_json(
                    {
                        "type": "tts",
                        "state": "sentence_start",
                        "text": clean_text,
                        "session_id": self.state["sid"],
                    }
                )
            except Exception:
                pass
            mp3_data = await synthesize_tts_mp3(clean_text, self.state)
            if mp3_data is not None:
                await stream_tts_pcm(
                    mp3_data, self.device_ws, self.state["sid"], self.state
                )
        # Close session — user explicitly requested disconnect
        logger.info("🔌 [Disconnect] User requested disconnect — closing session")
        try:
            await self.device_ws.close()
        except Exception:
            pass
        return True

    async def _handle_tts(self, clean_text: str):
        """Speak one sentence chunk.

        Notifies the device (`tts sentence_start` + text for the subtitle),
        accumulates full_response_text (used later for question detection)
        and queues background synthesis while the previous segment is still
        playing — this pipeline is what makes the reply sound continuous.
        Send failures are swallowed: the queue drain is what actually gates
        the end of the turn.
        """
        if not clean_text:
            return

        t_flush = time.time()
        t_since_first = t_flush - (self._first_chunk_time or t_flush)
        t_since_last = t_flush - (self._last_chunk_time or t_flush)
        logger.info(
            f"📝 [TTS Input] Sending to TTS: '{clean_text[:100]}...' (len={len(clean_text)})"
        )
        logger.info(
            f"⏱ [Timing] Flush→TTS: +{t_since_first:.1f}s after first chunk, "
            f"+{t_since_last:.1f}s after last chunk, "
            f"{self._chunk_count} chunks"
        )
        self.full_response_text.append(clean_text + " ")
        try:
            await self.device_ws.send_json(
                {
                    "type": "tts",
                    "state": "sentence_start",
                    "text": clean_text,
                    "session_id": self.state["sid"],
                }
            )
        except Exception:
            pass

        # Pipeline TTS: synthesize in background while the previous
        # segment is still playing, so phrases flow without gaps.
        self._ensure_tts_player()
        # _synth_tasks tracks in-flight synthesis so _await_tts_drained() can
        # wait for it; the done-callback unregisters it (no manual cleanup).
        task = create_tracked_task(self._enqueue_tts(clean_text), self.state)
        self._synth_tasks.add(task)
        task.add_done_callback(self._synth_tasks.discard)

    async def _finalize_response(self):
        """End of a turn: drain audio, then choose follow-up listening or standby.

        Waits for all playback, then delegates to the shared
        _finalize_turn_followup(), which probes the full reply for a question
        (trailing '?', the «повторите пожалуйста» apology, or any Russian
        interrogative / imperative from HAS_QUESTION_WORDS_RE) and stores the
        verdict in state["last_ai_had_question"] — activity_monitor_task()
        reads it to pick the standby timeout (30 s vs 10 s).

        Delegating keeps the legacy Nanobot backend and the cascade backend on
        one code path: they used to each carry their own copy of this
        transition, and only this one had the follow-up window.
        """
        await self._await_tts_drained()

        # Question detection runs on the SPOKEN text (tags already stripped).
        await _finalize_turn_followup(
            self.device_ws, self.state, "".join(self.full_response_text)
        )
        self.full_response_text = []

    async def flush(self):
        """Cut the buffer into speech: emotions, disconnect, TTS, finalisation.

        Re-entrancy: guarded by is_flushing, so a timer firing while a flush
        is in progress exits immediately (the active flush re-schedules
        itself if more text arrived meanwhile).

        Steps: extract speakable text -> fire display emotions for every
        [tag] -> handle [disconnect] -> queue TTS -> if the brain is still
        streaming, schedule the next flush in 150 ms; only when the buffer is
        empty does the turn finalise (question check, standby).
        """
        if self.is_flushing or not "".join(self.buffer).strip():
            return
        self.is_flushing = True
        # Speech means the turn is active again: unpause the idle accounting.
        self.state["status"] = "SPEAKING"

        text = self._process_buffer()
        if text is None:
            self.is_flushing = False
            return

        # Emotion tags are shown on the display and then stripped from the
        # text — the TTS must never read "[neutral]" aloud.
        emotions = self.emotion_regex.findall(text)
        for emotion in emotions:
            create_tracked_task(
                trigger_emotion(emotion, self.device_ws, self.state["sid"]), self.state
            )

        clean_text = self.emotion_regex.sub("", text).strip()

        if await self._handle_disconnect(clean_text):
            self.is_flushing = False
            return

        await self._handle_tts(clean_text)

        # End of flush: if the LLM is still streaming, flush the remaining
        # content shortly after; only finalize (dialogue mode check, return
        # to standby) once the whole response has been produced.
        self.is_flushing = False
        if "".join(self.buffer).strip():
            self.timer = asyncio.get_event_loop().call_later(
                0.15, lambda: create_tracked_task(self.flush(), self.state)
            )
            return

        await self._finalize_response()


# ==========================================
# WEB UI
# ==========================================
@app.get("/health")
async def health():
    """Liveness probe for the container/monitoring — unauthenticated by design
    (it exposes nothing beyond process liveness)."""
    return {"status": "ok"}


@app.post("/api/identity/capture")
async def api_identity_capture(req: Request):
    """Record N seconds from a camera's LIVE mic for voice enrollment.

    Own narrow Bearer token (IDENTITY_CAPTURE_TOKEN), fail closed when empty:
    this is a write-capable audio tap, never the gateway's admin Basic auth.
    The session's own _feed_audio supplies the bytes, so no second ffmpeg
    consumer competes with the camera's single media thread.
    """
    token = os.getenv("IDENTITY_CAPTURE_TOKEN", "")
    header = req.headers.get("authorization", "")
    if not token or not header.startswith("Bearer ") or not secrets.compare_digest(header[7:], token):
        raise HTTPException(401, "invalid capture token")
    try:
        body = await req.json()
    except Exception:
        raise HTTPException(400, "JSON body required")
    room = str(body.get("room", "")).strip()
    try:
        seconds = float(body.get("seconds", 6))
    except (TypeError, ValueError):
        raise HTTPException(400, "bad seconds")
    seconds = max(2.0, min(30.0, seconds))
    session = next((s for s in _camera_sessions if s.stream_name == room), None)
    if session is None:
        raise HTTPException(404, f"no camera session: {room}")
    try:
        wav = await session.record_sample(seconds)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    logger.info(f"[identity] captured {len(wav)} bytes from {room} ({seconds:g}s)")
    return Response(content=wav, media_type="audio/wav")


@app.get("/", response_class=HTMLResponse)
async def web_index(req: Request, username: str = Depends(verify_auth)):
    """Render the operator dashboard (templates/index.html).

    Requires HTTP Basic auth (401 otherwise); `username` is only used by the
    dependency, the template itself fetches the /api/* endpoints with the
    browser's cached credentials.
    """
    return templates.TemplateResponse(req, "index.html")


# ==========================================
# MAIN FASTAPI WEBSOCKET GATEWAY
# ==========================================
async def listen_to_nanobot_task(
    device_ws: WebSocket, state: dict, nano_session: aiohttp.ClientSession
):
    """Maintain the upstream Nanobot WS and dispatch every event it emits.

    Started lazily on the device `hello` (legacy backend only — Hermes/
    Cascade never use nano_ws, see handle_ws_text_message) and loops until
    the session disappears from session_states.

    Reconnect policy: connection failure -> retry after 10 s; connection lost
    mid-read -> retry after 5 s. Each new connection gets a fresh
    NanobotResponseHandler (buffers/queues of the old one are abandoned with
    the socket).

    Event handling:
      * `ready`      -> cache the deterministic chat_id for this MAC;
      * `error`      -> speak the apology and re-arm listening (except the
                        benign "unknown type" protocol warning);
      * `device_tool_call` -> bridge to the satellite (handle_device_tool_call);
      * `text`       -> strip provider errors (apology path) or feed the
                        sentence flusher; replies arriving after the watchdog
                        apology are dropped as stale.
    Every text event re-arms the WATCHDOG_TIMEOUT timer.

    Failure modes: malformed JSON is logged and skipped; any exception in the
    read loop is caught to schedule the reconnect instead of killing the task.
    """
    nano_ws = state.get("nano_ws")
    handler = NanobotResponseHandler(device_ws, state)
    state["handler"] = handler
    while state["sid"] in session_states:
        if nano_ws is None or nano_ws.closed:
            try:
                mac_key = state["mac"].lower()
                det_chat_id = make_chat_id(mac_key)
                # Token + deterministic chat_id go in the query string — that
                # is the auth/routing contract of the Nanobot WS endpoint, and
                # the stable chat_id is what preserves conversation context
                # across reconnects.
                auth_url = (
                    f"{NANOBOT_WS_URL}?token={DEVICE_TOKEN}&chat_id={det_chat_id}"
                )
                nano_ws = await nano_session.ws_connect(auth_url)
                state["nano_ws"] = nano_ws
                handler = NanobotResponseHandler(device_ws, state)
                state["handler"] = handler
                logger.info(f"✅ [Nanobot] Connected (chat_id={det_chat_id})")
            except Exception as e:
                logger.warning(
                    f"🔁 [Nanobot] Connection failed ({e}), retrying in 10s..."
                )
                if state["sid"] not in session_states:
                    break
                await asyncio.sleep(10)
                continue
        try:
            async for msg in nano_ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    # Any inbound text proves the upstream chain is alive:
                    # slide the watchdog deadline forward instead of letting
                    # a long-but-streaming reply be interrupted.
                    if state.get("watchdog"):
                        state["watchdog"].cancel()
                        state["watchdog"] = asyncio.get_event_loop().call_later(
                            WATCHDOG_TIMEOUT,
                            lambda: create_tracked_task(
                                watchdog_timeout(device_ws, state), state
                            ),
                        )

                    try:
                        d = json.loads(msg.data)
                    except json.JSONDecodeError as e:
                        logger.error(
                            f"❌ [Nanobot] Invalid JSON from Nanobot: {e}, data={msg.data[:200]}"
                        )
                        continue

                    if d.get("event") == "ready":
                        nano_chat_id = d.get("chat_id")
                        # Ignore the id the brain just minted: ours is
                        # deterministic per MAC, so context survives a gateway
                        # or Nanobot restart (logged alongside for debugging).
                        state["nanobot_chat_id"] = make_chat_id(state["mac"])
                        mac_key = state["mac"].lower()
                        set_cached_chat_id(mac_key, state["nanobot_chat_id"])
                        logger.info(
                            f"💾 [Nanobot] Cached deterministic chat_id for {mac_key}: {state['nanobot_chat_id']} (Nanobot assigned: {nano_chat_id})"
                        )
                        if state["available_tools"]:
                            logger.info(
                                f"🛠 [MCP] Tools available: {len(state['available_tools'])} (managed by nanobot in v0.3.0)"
                            )
                    elif d.get("event") == "error":
                        detail = d.get("detail", "")
                        if "unknown type" in detail:
                            logger.warning(f"⚠️ Nanobot protocol: {detail}")
                        else:
                            logger.error(f"❌ Nanobot Error: {detail}")
                            if state.get("watchdog"):
                                state["watchdog"].cancel()
                                state["watchdog"] = None
                            state["status"] = "SPEAKING"
                            await generate_and_stream_tts(
                                "Прости, я затупила. Повтори пожалуйста.",
                                device_ws,
                                state["sid"],
                                state,
                            )
                            state.update(
                                {
                                    "status": "LISTENING",
                                    "frames": [],
                                    "silence": 0,
                                    "has_speech": False,
                                    "last_activity": time.time(),
                                }
                            )
                            state["vad"].reset()
                            await set_screen_power(device_ws, state, True)
                    elif d.get("event") == "device_tool_call":
                        create_tracked_task(
                            handle_device_tool_call(nano_ws, device_ws, state, d),
                            state,
                        )
                    elif (
                        "text" in d
                        and d.get("type") not in ["stt", "listen"]
                        and d.get("event") != "reasoning_delta"
                    ):
                        text_content = d["text"]
                        if (
                            "Error from provider" in text_content
                            or text_content.startswith("Error:")
                        ):
                            logger.error(f"❌ Nanobot Error in text: {text_content}")
                            if state.get("watchdog"):
                                state["watchdog"].cancel()
                                state["watchdog"] = None
                            state["status"] = "SPEAKING"
                            await generate_and_stream_tts(
                                "Прости, я затупила. Повтори пожалуйста.",
                                device_ws,
                                state["sid"],
                                state,
                            )
                            state.update(
                                {
                                    "status": "LISTENING",
                                    "frames": [],
                                    "silence": 0,
                                    "has_speech": False,
                                    "last_activity": time.time(),
                                }
                            )
                            state["vad"].reset()
                            await set_screen_power(device_ws, state, True)
                        else:
                            if state.get("watchdog_fired"):
                                logger.info(
                                    "⏱️ [Watchdog] Ignoring late Nanobot response"
                                )
                                continue
                            await handler.handle_chunk(text_content)
        except Exception as e:
            logger.warning(f"🔁 [Nanobot] Connection lost ({e}), reconnecting in 5s...")
            await asyncio.sleep(5)


@dataclass
class WSContext:
    """Bundle of per-connection objects the WS message handlers need.

    Passed as one argument so handle_ws_text_message/handle_ws_audio_message
    stay testable and the voice_ws() locals do not multiply into a 10-arg
    signature. All fields refer to live state owned by voice_ws().
    """
    d: dict
    state: dict
    device_ws: WebSocket
    session_id: str
    dec: opuslib.Decoder
    nano_session: aiohttp.ClientSession
    nano_listener_task: asyncio.Task | None


async def handle_ws_text_message(ctx: WSContext):
    d = ctx.d
    state = ctx.state
    device_ws = ctx.device_ws
    dec = ctx.dec
    nano_session = ctx.nano_session
    nano_listener_task = ctx.nano_listener_task
    if d.get("type") == "mcp":
        _clean_stale_futures()
        payload = d.get("payload", {})
        req_id = payload.get("id")

        if req_id == 999 and "result" in payload and "tools" in payload["result"]:
            state["available_tools"] = payload["result"]["tools"]
            tool_names = [t.get("name") for t in state["available_tools"]]
            logger.info(f"🛠 [MCP] ESP32 returned tools: {tool_names}")
            logger.info(
                f"🛠 [MCP] Tools available: {len(state['available_tools'])}"
            )
            return nano_listener_task, True

        if req_id in mcp_futures and not mcp_futures[req_id].done():
            mcp_futures[req_id].set_result(payload)
        elif req_id is None and payload.get("method"):
            nano_ws = state.get("nano_ws")
            if nano_ws and not nano_ws.closed and state.get("nanobot_chat_id"):
                try:
                    await nano_ws.send_json(
                        {
                            "type": "device_event",
                            "chat_id": state["nanobot_chat_id"],
                            "event": payload["method"],
                            "data": payload.get("params", {}),
                        }
                    )
                except Exception as e:
                    logger.error(
                        f"❌ [MCP] Failed to forward device_event to Nanobot: {e}"
                    )

    elif d.get("type") == "hello":
        state["version"] = d.get("version", 1)
        logger.info(f"🤝 [Device] Hello received (v{state['version']})")
        # In Hermes/Cascade mode the LLM reply path (_dispatch_hermes) never
        # uses nano_ws, so don't open a pointless reconnect loop to Nanobot.
        if nano_listener_task is None and not (
            LLM_BACKEND in ("hermes", "cascade") and llm_backend is not None
        ):
            nano_listener_task = create_tracked_task(
                listen_to_nanobot_task(device_ws, state, nano_session), state
            )

    elif d.get("type") == "listen" and d.get("state") == "start":
        # Skip false wake word immediately after TTS (audio tail)
        if time.time() < state.get("tts_cooldown_until", 0):
            logger.info(
                "👂 [Wake] Ignoring listen:start during TTS cooldown (false wake)"
            )
            return nano_listener_task, False
        logger.info("👂 [Wake] listen:start — wake word detected, entering LISTENING")
        state["status"] = "LISTENING"
        # A stop flag left over from a turn whose finaliser never ran must not
        # cancel this fresh dialogue the moment it starts.
        state.pop("stop_requested", None)
        state.pop("_barge_only", None)
        state["frames"] = []
        state["silence"] = 0
        state["has_speech"] = False
        state["last_activity"] = time.time()
        state["vad"].reset()
        state["post_wake_cooldown_until"] = time.time() + 0.3
        # Fresh window: the monitor's "no audio received" warning is only
        # meaningful if the flag is cleared on every new listening session.
        state["_wake_audio_received"] = False
        state["watchdog_fired"] = False
        state["tts_started"] = False
        try:
            await set_screen_power(device_ws, state, True)
        except Exception as e:
            logger.warning(f"⚠️ [Wake] Failed to light screen: {e}")

    elif d.get("type") == "listen" and d.get("state") == "stop":
        if state["status"] == "LISTENING" and len(state["frames"]) >= 10:
            state["status"] = "PROCESSING"
            frames_to_process, state["frames"] = list(state["frames"]), []
            create_tracked_task(
                process_audio_and_send(frames_to_process, state, device_ws, dec), state
            )

    return nano_listener_task, False


async def handle_ws_audio_message(
    byte_data: bytes, state: dict, device_ws: WebSocket, dec: opuslib.Decoder
):
    if state["status"] == "IDLE":
        return
    if state["status"] in ["PROCESSING", "SPEAKING"]:
        return
    if time.time() < state.get("tts_cooldown_until", 0):
        return
    if time.time() < state.get("post_wake_cooldown_until", 0):
        return
    state["status"] = "LISTENING"

    f = (
        byte_data
        if state["version"] == 1
        else (byte_data[16:] if state["version"] == 2 else byte_data[4:])
    )
    state["frames"].append(f)
    # The device IS streaming: silence the monitor's "no audio received"
    # warning for this listening window (it read the flag but nothing ever
    # set it before, so the warning fired unconditionally).
    state["_wake_audio_received"] = True

    try:
        pcm = dec.decode(f, 960)
        audio_int16 = np.frombuffer(pcm, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        frame_rms = float(np.sqrt(np.mean(np.square(audio_float32))))
        if frame_rms < 0.003:
            is_sp = False
        else:
            is_sp, _ = await state["vad"].is_speech(pcm, frame_rms)
        if is_sp:
            state["silence"] = 0
            state["has_speech"] = True
            state["last_activity"] = time.time()
        else:
            state["silence"] += 1
    except Exception:
        state["silence"] += 1

    if state["silence"] > VAD_SILENCE_FRAMES:
        if state["has_speech"]:
            logger.info("🔪 Server VAD triggered.")
            state["status"] = "PROCESSING"
            frames_to_process, state["frames"] = list(state["frames"]), []
            state["silence"] = 0
            state["has_speech"] = False
            create_tracked_task(
                process_audio_and_send(frames_to_process, state, device_ws, dec), state
            )
        else:
            state["frames"], state["silence"] = [], 0
            state["vad"].reset()

    if len(state["frames"]) >= _ESP32_MAX_FRAMES:
        # Speech never stopped: force the dispatch the silence trigger
        # would have done, instead of growing the buffer forever.
        logger.warning(
            f"⚠️ ESP32 frames cap {_ESP32_MAX_FRAMES} reached — forcing processing"
        )
        if state["has_speech"]:
            state["status"] = "PROCESSING"
            frames_to_process, state["frames"] = list(state["frames"]), []
            state["silence"] = 0
            state["has_speech"] = False
            create_tracked_task(
                process_audio_and_send(frames_to_process, state, device_ws, dec), state
            )
        else:
            state["frames"], state["silence"] = [], 0
            state["vad"].reset()


@app.websocket("/")
async def voice_ws(device_ws: WebSocket):
    global _active_speaker_lock

    token = device_ws.query_params.get("token")
    if not token:
        auth_header = device_ws.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

    if not token or not DEVICE_TOKEN or not isinstance(token, str) or not secrets.compare_digest(token, DEVICE_TOKEN):
        await device_ws.close(code=1008, reason="Unauthorized")
        return

    await device_ws.accept()

    fwd_headers = {k.lower(): v for k, v in device_ws.headers.items()}
    mac_addr = fwd_headers.get("device-id", fwd_headers.get("mac", "unknown"))
    # The registry is the dashboard's source: a connected device that is not
    # in it would stay invisible (two ESPs connected, one listed).
    await _register_connected_device(
        mac_addr, _ws_url_from_host(fwd_headers.get("host", ""))
    )
    session_id = str(uuid.uuid4())
    active_sessions[session_id] = device_ws

    state = {
        "status": "IDLE",
        "frames": [],
        "silence": 0,
        "has_speech": False,
        "sid": session_id,
        "mac": mac_addr,
        "version": 1,
        "watchdog": None,
        "nanobot_chat_id": make_chat_id(mac_addr),
        "last_text": "",
        "last_activity": time.time(),
        "available_tools": [],
        "tts_cooldown_until": 0.0,
        "vad": VadEngine(
            rms_noise_floor=0.008, rms_alpha=0.005, energy_threshold=0.008
        ),
        "tasks": set(),
        "last_receive": time.time(),
        "tts_started": False,
        "watchdog_fired": False,
    }
    session_states[session_id] = state
    logger.info(f"🔌 [WS] Device connected. Session: {session_id}")

    monitor_task = asyncio.create_task(activity_monitor_task(device_ws, state))
    state["tasks"].add(monitor_task)
    monitor_task.add_done_callback(lambda _: state["tasks"].discard(monitor_task))

    await device_ws.send_json(
        {
            "type": "hello",
            "transport": "websocket",
            "session_id": session_id,
            "audio_params": {
                "format": "opus",
                "sample_rate": 16000,
                "channels": 1,
                "frame_duration": 60,
            },
        }
    )

    await request_mcp_tools(device_ws, session_id)

    dec = opuslib.Decoder(16000, 1)
    state["vad"].reset()
    nano_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
    http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    state["http_session"] = http_session
    nano_ws = None
    nano_listener_task = None

    try:
        while True:
            try:
                m = await asyncio.wait_for(device_ws.receive(), timeout=600)
                state["last_receive"] = time.time()
            except asyncio.TimeoutError:
                try:
                    await device_ws.send_json(
                        {"type": "ping", "session_id": session_id}
                    )
                    m = await asyncio.wait_for(device_ws.receive(), timeout=5)
                    state["last_receive"] = time.time()
                    if m.get("text"):
                        d = json.loads(m["text"])
                        if d.get("type") == "pong":
                            continue
                except Exception:
                    pass
                logger.warning(
                    f"🔌 [WS] No data from device for 600s, closing session {session_id}"
                )
                break
            # --- TEXT EVENTS ---
            text_data = m.get("text")
            if text_data:
                state["last_activity"] = time.time()
                d = json.loads(text_data)
                ctx = WSContext(
                    d=d,
                    state=state,
                    device_ws=device_ws,
                    session_id=session_id,
                    dec=dec,
                    nano_session=nano_session,
                    nano_listener_task=nano_listener_task
                )
                nano_listener_task, should_continue = await handle_ws_text_message(ctx)
                if should_continue:
                    continue

            # --- AUDIO BYTES ---
            byte_data = m.get("bytes")
            if byte_data:
                await handle_ws_audio_message(byte_data, state, device_ws, dec)

    except Exception as e:
        logger.error(f"Error in device websocket loop: {e}")
    finally:
        if _active_speaker_lock and _active_speaker_lock["sid"] == session_id:
            _active_speaker_lock = None
        monitor_task.cancel()
        for t in list(state.get("tasks", set())):
            t.cancel()
        if state.get("watchdog"):
            state["watchdog"].cancel()
        if session_id in active_sessions:
            del active_sessions[session_id]
        if session_id in session_states:
            del session_states[session_id]
        if nano_listener_task:
            nano_listener_task.cancel()
        if nano_ws:
            await nano_ws.close()
        await nano_session.close()
        await http_session.close()


# ==========================================
# REST API & OTA
# ==========================================
@app.get("/api/devices")
async def api_get_devices(username: str = Depends(verify_auth)):
    """List live WS sessions: id, device MAC, status and last transcript."""
    return [
        {
            "session_id": sid,
            "mac": st["mac"],
            "status": st["status"],
            "last_text": st["last_text"],
        }
        for sid, st in session_states.items()
    ]


@app.post("/mcp/{session_id}")
async def execute_mcp(
    session_id: str, req: Request, username: str = Depends(verify_auth)
):
    try:
        data = await req.json()
        req_id = data.get("id")
        if session_id == "latest" and active_sessions:
            session_id = list(active_sessions.keys())[-1]
        if session_id in active_sessions:
            ws = active_sessions[session_id]

            # Authorize MCP command
            state = session_states.get(session_id)
            if state and "mac" in state:
                mac = normalize_mac(state["mac"])
                db = load_db()
                device_config = db.get(mac, {})
                owner = device_config.get("owner")

                # Check authorization
                if username != ADMIN_USERNAME:
                    if not owner or owner != username:
                        return {"error": "Forbidden: Not device owner"}

            if ws.client_state.name == "DISCONNECTED":
                active_sessions.pop(session_id, None)
                return {"error": "Device disconnected"}
            if req_id is not None:
                internal_id = int(time.time() * 1000)
                data["id"] = internal_id
                loop = asyncio.get_running_loop()
                future = loop.create_future()
                mcp_futures[internal_id] = future
                await ws.send_json(
                    {"session_id": session_id, "type": "mcp", "payload": data}
                )
                try:
                    return await asyncio.wait_for(future, timeout=10.0)
                except asyncio.TimeoutError:
                    mcp_futures.pop(internal_id, None)
                    return {"error": "Timeout"}
            else:
                await ws.send_json(
                    {"session_id": session_id, "type": "mcp", "payload": data}
                )
                return {"status": "sent"}
        return {"error": "Offline"}
    except asyncio.CancelledError:
        logger.warning("⏰ [MCP] execute_mcp cancelled (device disconnected)")
        return {"error": "Cancelled"}
    except Exception as e:
        logger.error(f"❌ [MCP] execute_mcp error: {e}")
        return {"error": str(e)}


@app.post("/api/tts")
async def api_tts(req: Request, username: str = Depends(verify_auth)):
    """Speak `text` on a connected device (dashboard "TTS" button).

    session_id="latest" targets the most recent session. Returns a dict
    error ({"error": ...}) instead of raising for the routine cases — the
    web UI branches on the field. Ownership check: a non-admin user may
    only push TTS to a device whose `owner` in devices.json is them.
    """
    data = await req.json()
    session_id = data.get("session_id", "latest")
    text = data.get("text", "").strip()
    if not text:
        return {"error": "Missing text"}
    if session_id == "latest" and active_sessions:
        session_id = list(active_sessions.keys())[-1]
    if session_id not in active_sessions:
        return {"error": "Offline"}
    state = session_states.get(session_id)
    if not state:
        return {"error": "No state"}

    if "mac" in state:
        mac = normalize_mac(state["mac"])
        db = load_db()
        device_config = db.get(mac, {})
        owner = device_config.get("owner")
        if username != ADMIN_USERNAME:
            if not owner or owner != username:
                return {"error": "Forbidden: Not device owner"}

    device_ws = active_sessions[session_id]

    if state.get("status") == "PLAYING":
        return {"error": "Busy"}

    state["last_activity"] = time.time()

    try:
        await set_screen_power(device_ws, state, True)
    except Exception:
        pass

    async def _tts_with_cleanup():
        await generate_and_stream_tts(text, device_ws, session_id, state)
        state["last_activity"] = time.time()

    create_tracked_task(_tts_with_cleanup(), state)
    return {"status": "sent"}


_firmware_meta_cache = None


def load_firmware_meta() -> dict:
    """Read config/firmware.json through a process-lifetime cache.

    Returns {"version": "", "filename": "", "timestamp": 0} when the file
    or the .bin it points at is missing/unreadable, so every caller can
    treat "no update available" as a plain empty-version answer instead of
    catching exceptions.
    """
    global _firmware_meta_cache
    if _firmware_meta_cache is not None:
        return _firmware_meta_cache
    try:
        with open(FIRMWARE_META) as f:
            meta = json.load(f)
            fpath = os.path.join(FIRMWARE_DIR, meta.get("filename", ""))
            if not os.path.isfile(fpath):
                _firmware_meta_cache = {"version": "", "filename": "", "timestamp": 0}
            else:
                _firmware_meta_cache = meta
            return _firmware_meta_cache
    except Exception:
        _firmware_meta_cache = {"version": "", "filename": "", "timestamp": 0}
        return _firmware_meta_cache


def save_firmware_meta(version: str, filename: str):
    """Write firmware.json (with millisecond timestamp) and refresh the cache.

    Returns the meta dict so the upload handler can echo it back verbatim.
    """
    global _firmware_meta_cache
    meta = {
        "version": version,
        "filename": filename,
        "timestamp": int(time.time() * 1000),
    }
    with open(FIRMWARE_META, "w") as f:
        json.dump(meta, f)
    _firmware_meta_cache = meta
    return meta


@app.post("/api/firmware/upload")
async def firmware_upload(
    file: UploadFile = File(...),
    version: str = Form(""),
    username: str = Depends(verify_auth),
):
    """Store an uploaded ESP32 firmware .bin and update firmware.json.

    Guards, in order: version charset, `.bin` extension, basename-only
    filename (no path traversal), and a MAX_FIRMWARE_SIZE cap enforced
    while streaming in a worker thread (a too-big file is deleted, not
    left as a truncated artifact). Raises 400/413 on violations.
    """
    if version and not re.match(r"^[a-zA-Z0-9.\-_]+$", version):
        raise HTTPException(400, "Invalid version format")
    if not file.filename or not file.filename.endswith(".bin"):
        raise HTTPException(400, "Only .bin files accepted")
    fname = f"firmware_v{version}.bin" if version else file.filename
    fname = os.path.basename(fname)
    if not re.match(r"^[a-zA-Z0-9_.-]+$", fname):
        raise HTTPException(400, "Invalid filename")
    fpath = os.path.join(FIRMWARE_DIR, fname)

    def write_sync_chunked(path, file_obj, max_size):
        """Stream `file_obj` to `path` in 64 KB chunks, aborting over max_size.

        Runs via asyncio.to_thread: UploadFile.read() blocks, and doing it
        on the event loop would stall every other WS session. Raises
        ValueError("Firmware file too large") after unlinking the partial
        file so no oversized image is ever served to a device.
        """
        size = 0
        with open(path, "wb") as f:
            while True:
                chunk = file_obj.read(65536)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_size:
                    break
                f.write(chunk)
        if size > max_size:
            os.remove(path)
            raise ValueError("Firmware file too large")

    try:
        await asyncio.to_thread(write_sync_chunked, fpath, file.file, MAX_FIRMWARE_SIZE)
    except ValueError as e:
        raise HTTPException(413, str(e))

    meta = save_firmware_meta(version, fname)
    return {"status": "ok", "version": meta["version"]}


@app.get("/api/firmware")
async def firmware_info(username: str = Depends(verify_auth)):
    meta = load_firmware_meta()
    return meta


@app.api_route("/ota", methods=["GET", "POST"])
async def ota_handler(req: Request):
    """Xiaozhi OTA handshake: advertise the WS endpoint + current firmware.

    Device-facing endpoint: the firmware cannot send HTTP Basic credentials,
    so it is deliberately NOT behind verify_auth (the WebSocket connection is
    still protected by DEVICE_TOKEN). GET (with mac in query/header) or POST
    (mac in JSON body); an unknown MAC is registered on the fly as not-yet-
    allowed. `has_update` is true whenever a versioned .bin is present —
    devices compare versions.
    """
    load_db()  # warm the cache; the handler itself only needs meta
    meta = load_firmware_meta()
    has_update = bool(meta.get("version"))
    url = (
        f"http://{req.url.hostname}:18792/firmware/{meta['filename']}"
        if has_update
        else ""
    )
    return {
        "server_time": {
            "timestamp": int(time.time() * 1000),
            "timeZone": "Europe/Moscow",
            "timezone_offset": 180,
        },
        "protocol": "websocket",
        "websocket": {
            "url": f"ws://{req.url.hostname}:18792/",
            # No device token here: this endpoint is unauthenticated, and the
            # satellites keep the secret in NVS/config (they worked while it
            # was Basic-auth protected, so they never read it from OTA).
        },
        "firmware": {
            "has_update": has_update,
            "version": meta.get("version", ""),
            "url": url,
        },
    }


# ==========================================
# DEVICE CONFIG CRUD (Web UI)
# ==========================================
from pydantic import BaseModel


class DeviceCreate(BaseModel):
    """POST /api/devices/config body. `mac` is the only required field;
    the rest default to permissive values so the UI can send partial forms.
    """
    mac: str
    friendly_name: str = ""
    ws_url: str = ""
    allowed: bool = True
    owner: str | None = None


class DeviceUpdate(BaseModel):
    """PUT /api/devices/config/{mac} body: every field optional, and only
    the non-None ones are applied (partial update semantics).
    """
    friendly_name: str | None = None
    ws_url: str | None = None
    allowed: bool | None = None
    owner: str | None = None


def normalize_mac(mac: str) -> str:
    """devices.json key form: trimmed, uppercased (lookup is case-insensitive)."""
    return mac.strip().upper()


def device_online_status(mac: str) -> str:
    """Live status for one MAC, or "offline" when no session carries it.

    Comparison is case-insensitive because devices.json stores normalised
    (upper) MACs while the WS `device-id` header may arrive in any case.
    """
    if not mac:
        return "offline"
    for st in session_states.values():
        if st.get("mac", "").lower() == mac.lower():
            return st["status"]
    return "offline"


def device_list_with_status() -> list[dict]:
    """Merge devices.json with live WS status for the dashboard.

    Joins config entries with session_states by lowercased MAC; sorting
    puts online devices first, then orders by MAC, so the UI list is
    stable and useful at a glance.
    """
    db = load_db()
    result = []
    mac_to_status = {}
    for st in session_states.values():
        if "mac" in st:
            mac_to_status[st["mac"].lower()] = st["status"]

    for mac, cfg in db.items():
        status = mac_to_status.get(mac.lower(), "offline")
        entry = {"mac": mac, **cfg, "status": status}
        result.append(entry)
    result.sort(key=lambda x: (x["status"] == "offline", x["mac"]))
    return result


@app.get("/api/devices/config")
async def api_get_device_config(username: str = Depends(verify_auth)):
    return device_list_with_status()


@app.post("/api/devices/config")
async def api_create_device(body: DeviceCreate, username: str = Depends(verify_auth)):
    """Create a device config (400 empty MAC, 409 duplicate). Reports offline."""
    mac = normalize_mac(body.mac)
    if not mac:
        raise HTTPException(400, "MAC address required")
    db = load_db()
    if mac in db:
        raise HTTPException(409, "Device already exists")
    db[mac] = {
        "friendly_name": body.friendly_name,
        "ws_url": body.ws_url,
        "allowed": body.allowed,
        "owner": body.owner,
    }
    await save_db(db)
    return {"mac": mac, **db[mac], "status": "offline"}


@app.put("/api/devices/config/{mac}")
async def api_update_device(
    mac: str, body: DeviceUpdate, username: str = Depends(verify_auth)
):
    """Partial-update one device config (404 unknown MAC).

    None means "leave unchanged", so the dashboard can PATCH a single
    field without resending the whole object.
    """
    normalized = normalize_mac(mac)
    db = load_db()
    if normalized not in db:
        raise HTTPException(404, "Device not found")
    entry = db[normalized]
    if body.friendly_name is not None:
        entry["friendly_name"] = body.friendly_name
    if body.ws_url is not None:
        entry["ws_url"] = body.ws_url
    if body.allowed is not None:
        entry["allowed"] = body.allowed
    if body.owner is not None:
        entry["owner"] = body.owner
    await save_db(db)
    return {"mac": normalized, **entry, "status": device_online_status(normalized)}


@app.delete("/api/devices/config/{mac}")
async def api_delete_device(mac: str, username: str = Depends(verify_auth)):
    """Remove a device config (404 unknown MAC). Live sessions are untouched."""
    normalized = normalize_mac(mac)
    db = load_db()
    if normalized not in db:
        raise HTTPException(404, "Device not found")
    del db[normalized]
    await save_db(db)
    return {"status": "deleted", "mac": normalized}


# ── Camera sessions (go2rtc WebRTC) ──────────────────────────────────────

_camera_sessions: list[CameraSession] = []



def _resolve_wakeword_model() -> str:
    """WAKE_WORD_MODEL as a path: a bare built-in name lives in the package."""
    # Wake-word switch: WAKE_WORD_MODEL points at any openWakeWord-format
    # head (built-in pretrained names like 'hey_jarvis' resolve inside the
    # package); WAKE_WORD is the spoken phrase used by the command stripper.
    wake_model_env = os.getenv(
        "WAKE_WORD_MODEL",
        # openwakeword.com library model, Creator #7074 (Classic V3):
        # recall 55.6%, measured on our audio — positives 0.64, clean
        # negatives 0.001-0.05 (old custom head: 0.6 vs 0.23 on TV noise).
        "config/computer_20260706_130638.onnx",
    )
    if os.path.sep not in wake_model_env:
        # Bare built-in name -> resolve inside the openwakeword package.
        # Paths containing a separator are filesystem paths used as-is;
        # joining them against the package dir produced nonsense like
        # <pkg>/models/config/computer.onnx (22:51 trace).
        import glob as _glob
        import openwakeword
        res_dir = os.path.join(
            os.path.dirname(openwakeword.__file__), "resources", "models"
        )
        base = wake_model_env if wake_model_env.endswith(".onnx") else wake_model_env + ".onnx"
        hits = sorted(_glob.glob(os.path.join(res_dir, base)))
        if hits:
            wake_model_env = hits[0]

    return wake_model_env


def _build_camera_config(name: str, http, voice=None) -> CameraConfig:
    """One room's CameraConfig: env is the base, an NVR entry overrides.

    voice=None is the old env-only path. Overrides are applied AFTER the env
    construction, in one place, so a field the NVR does not carry keeps
    exactly the value it had before this feature existed.

    The env layer is three patterns, factored out 13.12.2026 (wave 4.1)
    from ~40 hand-written copies — semantics preserved exactly, including
    the empty-string quirks the characterization tests pin:
      * room_or_global: or-chain, an EMPTY room value falls through;
      * room_or_global_bool: getenv-default, a PRESENT room value wins
        even when empty ('' reads as False);
      * room_or_global_num: numeric or-chain, 0 = unset downstream; a
        typo now falls back + logs instead of raising out of startup.
    """
    U = name.upper()

    def room_or_global(key: str, default: str = "") -> str:
        return os.getenv(f"{key}_{U}") or os.getenv(key, default)

    def room_or_global_bool(key: str, default: str) -> bool:
        return os.getenv(f"{key}_{U}", os.getenv(key, default)).lower() == "true"

    def room_or_global_num(key: str, cast, default=0):
        raw = os.getenv(f"{key}_{U}") or os.getenv(key)
        if raw is None or raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            logger.warning(
                f"env {key}_{U}={raw!r} is not a number; using {default}"
            )
            return default

    go2rtc_host = os.getenv("GO2RTC_HOST", "")
    go2rtc_port = env_int("GO2RTC_PORT", 1984)
    # RTSP and API ports are independent: all rooms now read audio from NVR's
    # go2rtc. The per-room overrides remain so a single room can be moved back
    # to another endpoint without touching the others; names use the same
    # uppercase scheme as every other camera override, including hyphens.
    go2rtc_rtsp_port = env_int("GO2RTC_RTSP_PORT", 8554)

    wake_model_env = _resolve_wakeword_model()
    room_host = os.getenv(f"GO2RTC_HOST_{U}") or go2rtc_host
    room_port = env_int(f"GO2RTC_PORT_{U}", go2rtc_port)
    room_rtsp_port = env_int(f"GO2RTC_RTSP_PORT_{U}", go2rtc_rtsp_port)
    # Per-room primary address. 26.11.2026 temporary A/B: the living
    # room can carry «домовой» as the primary while other rooms keep
    # the global «компьютер». Empty override => global, so nothing
    # changes for rooms that do not set it.
    wake_word_env = room_or_global("WAKE_WORD", "компьютер")
    # Per-room model: the kitchen mic clips hard at close range
    # (ADC rail 32767) and the library model scores clipped audio
    # 0.001 — only the custom head tolerates it (0.6-0.9 there).
    # Clean-mic rooms use the library model (noise <=0.054).
    per_stream_default = (
        "config/computer.onnx" if name == "kitchen" else wake_model_env
    )
    wm = os.getenv(f"WAKE_WORD_MODEL_{U}") or per_stream_default
    config = CameraConfig(
        stream_name=name,
        wakeword_model_path=wm,
        wake_keyword=wake_word_env,
        go2rtc_host=room_host,
        go2rtc_port=room_port,
        go2rtc_rtsp_port=room_rtsp_port,
        # Source RTSP URL used by the self-healer to re-register the
        # stream when go2rtc loses its audio track. Per-stream env wins:
        #   GO2RTC_SOURCE_URL_CORRIDOR=rtsp://user:pass@cam/stream=0#backchannel=1
        # fallback: GO2RTC_SOURCE_URL for all streams. Without either,
        # the healer tries to reuse whatever URL go2rtc still lists.
        go2rtc_source_url=room_or_global("GO2RTC_SOURCE_URL"),
        # Consecutive ffmpeg stalls (each ~20s read timeout) before the
        # healer re-registers the stream in go2rtc.
        heal_stalls=env_int("GO2RTC_HEAL_STALLS", 3),
        # Speaker output: OpenIPC /play_audio takes raw 48 kHz mono
        # s16le and is the ONLY path that plays at the right pitch on
        # this firmware — the go2rtc ONVIF backchannel is 6x too fast
        # (PCMU/8000 played at 48 kHz). Unset => go2rtc fallback.
        play_audio_url=room_or_global("CAMERA_PLAY_AUDIO_URL"),
        play_audio_user=os.getenv("CAMERA_PLAY_AUDIO_USER", ""),
        play_audio_password=os.getenv("CAMERA_PLAY_AUDIO_PASSWORD", ""),
        # The WebRTC session delivers nothing this gateway uses (the VAD
        # is fed by the RTSP loop, replies go out over /play_audio) but
        # every offer makes go2rtc rebuild the stream producer. An
        # abandoned one left a session nobody read, the camera's send
        # queue filled to 193 kB and majestic blocked — HTTP 14 s, no
        # RTSP, "the camera is dead". Measured 05.10.2026: a plain
        # gateway restart cleared it (14.3 s -> 0.02 s, audio 100 %).
        # Default true so a room relying on the backchannel as its
        # playback fallback is unchanged; turn it off for a room that
        # has /play_audio.
        webrtc=room_or_global_bool("CAMERA_WEBRTC", "true"),
        # Operating point for THIS room's head. A room-specific model
        # must not inherit the 0.30 default: its score distribution is
        # its own. Unset/invalid => the historical per-room default.
        wake_threshold=room_or_global_num("WAKE_WORD_THRESHOLD", float, 0.0),
        # Set to a vosk model directory to detect the wake word by
        # DECODING it instead of scoring it acoustically. Unset = the
        # openWakeWord path, which is what corridor/kitchen rely on.
        wake_vosk_model=room_or_global("WAKE_VOSK_MODEL"),
        # Second, opt-in address word in the SAME decoder. Tokens are
        # measured from a live recording; an empty list leaves the old
        # computer-only path unchanged. Only "dobbi" is a known mode.
        alt_wake_word=room_or_global("WAKE_ALT_WORD"),
        alt_wake_tokens=room_or_global("WAKE_ALT_TOKENS"),
        # High-pass applied ONLY to the audio handed to the wake DECODER,
        # per room: CAMERA_WAKE_HIGHPASS_<NAME>, 0 => off (the default
        # everywhere). Not for the other rooms — this exists for a room
        # whose noise is concentrated below 300 Hz and whose SNR there is
        # 15-20 dB worse than a healthy room's. See
        # CameraSession._init_wake_highpass for the measurement and for
        # why the peak gate deliberately stays on the raw signal.
        wake_highpass_hz=env_float(f"CAMERA_WAKE_HIGHPASS_{U}", 0.0),
        # Debug dump of the exact bytes fed to the wake decoder, per room:
        # CAMERA_VOSK_DUMP_<NAME>. Empty => off, the default everywhere.
        # Stands alone per room rather than global on purpose: the open
        # question is about ONE room, and a global switch would silently
        # write a file per room per minute for all of them.
        vosk_dump_dir=os.getenv(f"CAMERA_VOSK_DUMP_{U}", ""),
        # Level-based utterance endpointing for this room. OFF unless
        # asked for: it changes WHEN a command is dispatched in a live
        # audio path, so it is enabled per room only after its
        # "VAD UTTERANCE END ... via pause" lines have been read on real
        # audio from that room. In a room whose VAD never reports
        # silence (measured: the living room, 0 speech=False in 15 min)
        # every command otherwise waits out the full 7 s cap.
        pause_endpoint=room_or_global_bool("CAMERA_PAUSE_ENDPOINT", "false"),
        # Endpoint tuning, per room. 0 => the built-in default, so a
        # partially filled override can never zero a threshold. These
        # exist because tuning this on real room audio must not cost a
        # rebuild per iteration: read the logged rms/ref/floor, adjust
        # here, restart.
        pause_ratio=room_or_global_num("CAMERA_PAUSE_RATIO", float, 0.0),
        pause_run_frames=room_or_global_num("CAMERA_PAUSE_RUN_FRAMES", int, 0),
        pause_min_speech_frames=room_or_global_num(
            "CAMERA_PAUSE_MIN_SPEECH_FRAMES", int, 0
        ),
        # 0 => the trailing-window reference. >0 => test the pause
        # against the continuously tracked room noise floor times this.
        # The windowed reference cannot work in a room where the
        # attention pip is 60x the floor: measured 4 of 4 commands on the
        # 7 s cap against a ground truth of 1.3-1.4 s of speech. See
        # _NoiseFloor.
        pause_noise_mult=room_or_global_num("CAMERA_PAUSE_NOISE_MULT", float, 0.0),
        # Raw peak an utterance must reach inside a follow-up window (one
        # opened by our reply, no wake word) to count as the user. In a
        # room with a television this is the only thing that stops the
        # room answering itself: measured 05.10.2026, the user's commands
        # peaked at 32767 and six television utterances at 4130-16074.
        # 0 => the built-in 24000.
        followup_min_peak=room_or_global_num("CAMERA_FOLLOWUP_MIN_PEAK", int, 0),
        # Open a free-form listening window after our own reply, so a
        # follow-up needs no wake word. OFF by default: measured
        # 06.10.2026, the user's own voice peaks at 4725/9124 in the
        # living room while the television and appliances peak at
        # 13197-32522, so no level threshold separates them. 1 => on.
        followup_window=room_or_global("CAMERA_FOLLOWUP", "question"),
        # The attention beep on the wake word. Set false to remove it:
        # measured 05.10.2026, a leaked pip frame became the whole
        # utterance (Whisper read it as «пап») and the user's command was
        # not in the buffer at all.
        attention_pip=room_or_global_bool("CAMERA_ATTENTION_PIP", "true"),
        # Opt-in per room: the pilot swaps the beep for a spoken line
        # in the livingroom only. Empty/false everywhere else.
        wake_ack_enabled=room_or_global_bool("CAMERA_WAKE_ACK", "false"),
        # The beep's replacement: a short spoken acknowledgement after a
        # real pause. 0 => built-in default (2.0s / phrase below).
        wake_ack_delay=room_or_global_num("CAMERA_WAKE_ACK_DELAY", float, 0.0),
        wake_ack_phrase=room_or_global("CAMERA_WAKE_ACK_PHRASE"),
        wake_ack_phrases=room_or_global("CAMERA_WAKE_ACK_PHRASES"),
        # Emergency stop word «заткнись»: the offended confirmation line
        # after a stop (one room only). False = stop silently.
        stop_confirm=room_or_global_bool("CAMERA_STOP_CONFIRM", "true"),
        # Barge-in while TTS plays: feed the muted mic to the stop matcher.
        # Off until the offline spike on live dumps passes for the room.
        stop_barge=room_or_global_bool("CAMERA_STOP_BARGE", "false"),
        # SpeexDSP noise-suppression cutoff, per room. Was hardcoded
        # "800 if kitchen else 400" in the module, so no room could be
        # retuned without editing shared code. 0 => 400.
        ns_rms_gate=room_or_global_num("CAMERA_NS_RMS_GATE", int, 0),
        # A wake word decoded from a chunk quieter than this is refused.
        # A decoder on near-silence returns its most likely phrase, and
        # for this system that is «компьютер» — measured 06.10.2026 on the
        # kitchen, whose mic is dead: the room woke itself and then spoke
        # a command Whisper invented from the same silence. 0 => 3000.
        wake_min_peak=room_or_global_num("CAMERA_WAKE_MIN_PEAK", int, 0),
        # Per-room override of the loud-chunk bar. 0 => per-word
        # default; set 1 for a room on vosk-model-ru-0.42, whose early
        # «компьютер» partial has only 1-2 loud chunks of 12 (measured
        # 24.11.2026) and which never decodes clicks as a wake word.
        wake_loud_bar=room_or_global_num("CAMERA_WAKE_LOUD_BAR", int, 0),
        # How long a transcript may still be dismissed as our own voice
        # coming back. 0 => 45 s. The guard it bounds was written for a
        # 15-25 s speaker delay and had no timer, so it discarded real
        # commands 543 s and 923 s after the reply (measured
        # 14.10.2026 in the corridor and the living room).
        echo_repeat_horizon=room_or_global_num(
            "CAMERA_ECHO_REPEAT_HORIZON", float, 0.0
        ),
        # Host directory for a labelled dump of every utterance
        # (wav + manifest.jsonl carrying the verdict). "" => off.
        # Needed because the in-container /tmp is a tmpfs and is wiped by
        # every restart, which is why the STT level threshold had to be
        # withdrawn on 15.10.2026: the silence samples were gone before
        # they could be measured.
        utterance_dump=room_or_global("CAMERA_UTTERANCE_DUMP").rstrip("/"),
        # Peak the reply is normalised to before the camera plays it.
        # 0 => the built-in 20000 (61 % of full scale). Exists for an
        # unresolved field report of crackling playback (05.10.2026):
        # our PCM measured clean (peak 17091, 0 samples at the rail),
        # resampling and the declared rate both check out, and the
        # microphone is too saturated to measure the speaker — so the
        # camera's output stage is the remaining suspect and the level
        # has to be found by ear. An ENV makes that a restart per
        # attempt instead of a rebuild.
        tts_target_peak=room_or_global_num("CAMERA_TTS_TARGET_PEAK", int, 0),
        # Follow-up listening windows, so a camera behaves like the
        # satellites: STANDBY_TIMEOUT_QUESTION 30 s after a question,
        # STANDBY_TIMEOUT_STATEMENT 10 s after an answer. 0 => built-in
        # default. Before this the camera closed the mic the instant it
        # had answered, so every follow-up needed the wake word again.
        dialogue_question_s=room_or_global_num(
            "CAMERA_DIALOGUE_QUESTION_S", float, 0.0
        ),
        dialogue_statement_s=room_or_global_num(
            "CAMERA_DIALOGUE_STATEMENT_S", float, 0.0
        ),
        # Streaming STT (LocalAgreement-2). Off by default. '0' means
        # "unset" for the numeric knobs so a half-filled override
        # cannot accidentally make the window shorter than two steps.
        # The STT endpoint itself. It used to come from the dataclass default
        # (a hardcoded home address) and this fill was missing all along —
        # removing the default made every camera transcription hit an empty
        # URL (20.12.2026). A missing fill is invisible to any test of
        # CameraConfig alone, so this is pinned by
        # test_camera_config_carries_the_whisper_url.
        whisper_url=WHISPER_URL,
        # Second Whisper endpoint; empty = sole primary (old behaviour).
        whisper_fallback_url=os.getenv("WHISPER_FALLBACK_URL", ""),
        streaming_stt=(
            room_or_global("CAMERA_STREAMING_STT")
        ).lower() in ("1", "true", "yes"),
        streaming_window_s=room_or_global_num("CAMERA_STREAMING_WINDOW_S", float, 0.0),
        streaming_step_s=room_or_global_num("CAMERA_STREAMING_STEP_S", float, 0.0),
        streaming_stable_s=room_or_global_num("CAMERA_STREAMING_STABLE_S", float, 0.0),
        streaming_min_words=room_or_global_num("CAMERA_STREAMING_MIN_WORDS", int, 0),
        http_session=http,
        nanobot_url=NANOBOT_WS_URL,
        device_token=DEVICE_TOKEN,
        tts_url=TTS_URL,
        tts_api_key=TTS_API_KEY,
        # The voice name travels with the request. This line was missing
        # until 10.11.2026: every camera then sent the dataclass default
        # 'ru-RU-SvetlanaNeural' while TTS_VOICE='Zofija Kendrick' was
        # set — coqui has no such voice, fell back to its default (male)
        # speaker, and the rooms answered in a man's voice (measured in
        # the coqui log: WARNING Голос 'ru-RU-SvetlanaNeural' не найден).
        # The ESP32 path always read the env; only the camera path
        # silently reverted to the constant.
        tts_voice=TTS_VOICE,
        # «Добби» can have its own Silero speaker. Empty = no override.
        tts_voice_dobbi=os.getenv("TTS_VOICE_DOBBI", ""),
        honorific_map=HONORIFIC_MAP,
        tts_backend=TTS_BACKEND_ACTIVE,
        # Filled like tts_voice: a missing fill here silently reverts
        # the camera path to the dataclass default — the exact shape
        # that put a man's voice in every room on 10.11.2026.
        tts_stream_url=TTS_STREAM_URL,
        speaker_id_url=SPEAKER_ID_URL,
        vad=VadEngine(
            energy_fallback=True,
            energy_threshold=0.005,
            rms_noise_floor=0.005,
            rms_alpha=0.0,
            onnx_gain=8.0,
        ),
    )


    if voice is not None:
        settings = voice.settings or {}
        if voice.source_url:
            config.go2rtc_source_url = voice.source_url
        if voice.play_audio_url:
            config.play_audio_url = voice.play_audio_url
            # A room with a working speaker needs no WebRTC session (it only
            # recreates go2rtc's producer); an explicit setting wins.
            if "webrtc" not in settings:
                config.webrtc = False
        if voice.play_audio_user:
            config.play_audio_user = voice.play_audio_user
        if voice.play_audio_password:
            config.play_audio_password = voice.play_audio_password
        if "wake_word" in settings:
            config.wake_keyword = settings["wake_word"]
        if "wake_vosk_model" in settings:
            config.wake_vosk_model = settings["wake_vosk_model"]
        if "wake_threshold" in settings:
            config.wake_threshold = float(settings["wake_threshold"])
        if "wake_highpass_hz" in settings:
            config.wake_highpass_hz = float(settings["wake_highpass_hz"])
        if "pause_endpoint" in settings:
            config.pause_endpoint = bool(settings["pause_endpoint"])
        if "streaming_stt" in settings:
            config.streaming_stt = bool(settings["streaming_stt"])
        if "attention_pip" in settings:
            config.attention_pip = bool(settings["attention_pip"])
        if "followup" in settings:
            config.followup_window = settings["followup"]
        if "webrtc" in settings:
            config.webrtc = bool(settings["webrtc"])
    return config


# name -> fingerprint of the NVR-provided settings the running session was
# built from: a changed fingerprint restarts exactly that room.
_camera_configs: dict[str, str] = {}
# ONE aiohttp session for every camera config. The sync runs every 30 s and a
# per-call session would leak one each time (the old code made one per
# start_camera_sessions call, which used to happen once per boot).
_camera_http_session = None
# Serialises startup, the timer and any manual call: two interleaved syncs
# would both see the same "not running yet" room and start it twice.
_sync_lock = asyncio.Lock()
# The periodic pull; None when NVR_VOICE_URL is empty or the timer is off.
_voice_sync_task = None


def _voice_sync_interval() -> int:
    """Seconds between NVR pulls; 0 disables the timer."""
    return env_int("NVR_VOICE_SYNC_S", 30)


def _camera_http():
    global _camera_http_session
    if _camera_http_session is None:
        _camera_http_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30)
        )
    return _camera_http_session


def _voice_fingerprint(v) -> str:
    """Stable identity of what the NVR says about a room.

    Sorted JSON: a dict order change is not a settings change, and only a
    REAL change should restart a session (a restart costs the room seconds
    of hearing).
    """
    return json.dumps(
        {
            "camera_id": v.camera_id,
            "source_url": v.source_url,
            "play_audio_url": v.play_audio_url,
            "play_audio_user": v.play_audio_user,
            "play_audio_password": v.play_audio_password,
            "settings": v.settings,
        },
        sort_keys=True,
        default=str,
    )


def _desired_voice_env() -> dict:
    """The pre-NVR source: CAMERA_STREAMS names, no per-room payload."""
    raw = os.getenv("CAMERA_STREAMS", "")
    return {s.strip(): None for s in raw.split(",") if s.strip()}


async def _desired_voice():
    """name -> VoiceCamera (None for an env-only room), or None on outage."""
    url = (os.getenv("NVR_VOICE_URL") or "").strip()
    if not url:
        return _desired_voice_env()
    cameras = await nvr_voice_config.fetch_cameras(
        _camera_http(),
        url.rstrip("/") + "/api/v1/integration/voice/cameras",
        os.getenv("NVR_VOICE_TOKEN", ""),
    )
    if cameras is None:
        return None
    # An EMPTY list is authoritative: every room was switched off. It must
    # never fall back to env, or "untick everything" would restart them.
    return {c.name: c for c in cameras}


async def _stop_camera_session(s) -> None:
    try:
        await s.stop()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"📷 [{s.stream_name}] session stop failed: {e!r}")
    if s in _camera_sessions:
        _camera_sessions.remove(s)
    _camera_configs.pop(s.stream_name, None)


async def _start_camera_session(name, voice, fingerprint, dev_backend) -> None:
    session = None
    try:
        config = _build_camera_config(name, _camera_http(), voice)
        # The primary backend is the SAME object the rest of the gateway
        # rebinds (apply_tts_backend, the WebSocket dispatch). Rebuilding a
        # second one per camera gave each session its own ack timers and
        # state. The optional Dobbi brain is shared across sessions.
        session = CameraSession(
            config=config, backend=llm_backend, dev_backend=dev_backend
        )
        _camera_sessions.append(session)
        await session.start()
        _camera_configs[name] = fingerprint
        logger.info(f"📷 Camera session started: {name}")
    except Exception as e:  # noqa: BLE001
        # A half-started room must not stay in the list: the next cycle retries.
        if session is not None and session in _camera_sessions:
            _camera_sessions.remove(session)
        logger.error(f"📷 Camera session {name} failed: {e}")


def _go2rtc_configured() -> bool:
    """True when any go2rtc endpoint is configured.

    The global GO2RTC_HOST is the usual source, but every room may carry its
    own GO2RTC_HOST_<NAME> override (a one-room pilot), so a per-room-only
    deployment must not be disabled by the global check.
    """
    return bool(os.getenv("GO2RTC_HOST", "")) or any(
        key.startswith("GO2RTC_HOST_") for key in os.environ
    )


async def sync_camera_sessions() -> None:
    """Reconcile the live sessions with the NVR's camera list.

    The NVR is the source of truth: it owns which cameras are voice rooms.
    An unreachable NVR changes NOTHING while rooms run; at startup it falls
    back to CAMERA_STREAMS so a gateway boot does not depend on the NVR.

    The sessions list is MUTATED, never rebound: voice_mcp holds it by
    reference and a new list would leave the MCP server with dead rooms.
    """
    if os.getenv("DISABLE_CAMERAS", "").lower() in ("1", "true", "yes"):
        logger.info("📷 Cameras disabled via DISABLE_CAMERAS")
        return
    if not _go2rtc_configured():
        # No go2rtc endpoint (neither global nor per-room): camera rooms
        # cannot start. Log once instead of an endless reconnect to nowhere.
        logger.error("📷 GO2RTC_HOST is not set; camera sessions disabled")
        return
    async with _sync_lock:
        desired = await _desired_voice()
        if desired is None:
            if _camera_sessions:
                logger.warning("📷 voice sync: NVR unreachable, keeping the running rooms")
                return
            logger.warning("📷 voice sync: NVR unreachable, falling back to CAMERA_STREAMS")
            desired = _desired_voice_env()
        if not desired and not _camera_sessions:
            logger.info("📷 No CAMERA_STREAMS configured")
            return
        # A second brain only for turns woken by «добби», built once per sync.
        dev_backend = _build_llm_backend(LLM_BACKEND_DOBBI) if LLM_BACKEND_DOBBI else None
        changed = []
        for s in list(_camera_sessions):
            if s.stream_name not in desired:
                await _stop_camera_session(s)
                changed.append("-" + s.stream_name)
        for name, voice in desired.items():
            fingerprint = "env" if voice is None else _voice_fingerprint(voice)
            current = next(
                (s for s in _camera_sessions if s.stream_name == name), None
            )
            if current is not None and _camera_configs.get(name) == fingerprint:
                continue
            if current is not None:
                # Settings changed: stop BEFORE start, never two sessions
                # for one room (two decoders on one stream, two pips).
                await _stop_camera_session(current)
                changed.append("~" + name)
            else:
                changed.append("+" + name)
            await _start_camera_session(name, voice, fingerprint, dev_backend)
        nvr_events.set_camera_ids({
            v.name: v.camera_id
            for v in desired.values()
            if v is not None and v.camera_id
        })
        # The NATS address travels with the same config: one less hand-kept
        # variable. Empty keeps NVR_NATS_URL, so env-only rooms are unchanged.
        nvr_events.set_nats_url(next(
            (v.nats_url for v in desired.values() if v is not None and v.nats_url),
            "",
        ))
        if changed:
            logger.info("📷 voice sync: " + " ".join(changed))


async def _voice_sync_loop() -> None:
    """Pull the NVR config on a timer; one bad cycle never kills the loop."""
    while True:
        await asyncio.sleep(_voice_sync_interval())
        try:
            await sync_camera_sessions()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"📷 voice sync failed: {e!r}")


async def start_camera_sessions():
    """Bring up the initial camera sessions (kept for every caller).

    The reconciler is the real implementation; this name is the startup entry
    point used by on_startup and by the tests that predate the NVR pull.
    """
    await sync_camera_sessions()


@app.post("/api/camera/tts")
async def api_camera_tts(req: Request, username: str = Depends(verify_auth)):
    """Speak `text` on one camera (by `name`) or on all cameras (no name).

    Schedules _speak() as a fire-and-forget task per session so a slow TTS
    never blocks the HTTP response; failures are logged, not returned.
    """
    data = await req.json()
    text = data.get("text", "").strip()
    name = data.get("name", "")
    if not text:
        return {"error": "Missing text"}
    target = [s for s in _camera_sessions if not name or s.stream_name == name]
    if not target:
        return {"error": "Camera not found"}
    for s in target:
        logger.info(f"Dispatching TTS to {s.stream_name}: text={text!r}")
        try:
            t = asyncio.create_task(s._speak(text, text))
            t.add_done_callback(
                lambda fut: logger.info(f"TTS task done, exc={fut.exception()}")
            )
        except Exception as e:
            logger.error(f"TTS create_task failed: {e}", exc_info=True)
    return {"status": "sent", "cameras": [s.stream_name for s in target]}


_face_greeting_warm_task = None
_face_watcher = None     # face_events.FaceGreetingWatcher, started only when enabled


async def _warm_face_greetings() -> None:
    """Best-effort cache warm-up from the face API's own /health roster."""
    if not FACE_GREETING_TOKEN:
        return                      # source off (also keeps CI tests offline)
    url = os.getenv("FACE_API_URL", "").rstrip("/")
    try:
        ident = identity_client.IDENTITY
        if ident is not None:
            # The identity profile list is the roster; engine users without a
            # profile are deliberately not greeted. On failure say so and stop.
            try:
                names = sorted((await ident.profiles()).keys())
            except Exception as exc:
                logger.info(f"face greeting roster via identity failed: {exc!r}")
                return
        else:
            timeout = aiohttp.ClientTimeout(total=6)
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.get(f"{url}/health") as resp:
                    if resp.status != 200:
                        logger.info(f"face greeting warm-up: API HTTP {resp.status}")
                        return
                    data = await resp.json()
            names = data.get("known_faces") or []
        logger.info(f"face greeting warm-up: {names}")
        await face_greeting.warm(names)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.info(f"face greeting warm-up skipped: {exc!r}")


@app.post("/api/face/greeting")
async def api_face_greeting(req: Request):
    """Speak an LLM-written greeting to a person arriving at the front door.

    The face-captures handler owns recognition, voting, Telegram and
    enrollment; this endpoint owns the voice. One phrase is chosen INSTANTLY
    from the time-of-day cache (generation of future phrases runs in the
    background — a live Hermes call takes ~17 s, far too slow for a doorway).
    Playback is fire-and-forget like /api/camera/tts; the honest per-room
    outcome is logged. `bypass_quiet=True`: a person walking in at 03:00 is
    not proactive speech, but the 120 s room gap guard still applies.
    """
    if (not FACE_GREETING_TOKEN or
            req.headers.get("authorization") != f"Bearer {FACE_GREETING_TOKEN}"):
        raise HTTPException(status_code=401, detail="invalid face greeting token")
    try:
        data = await req.json()
    except Exception:
        data = {}
    names = data.get("names") or []
    if isinstance(names, str):
        names = [names]
    names = [str(n)[:64] for n in names if str(n).strip()][:4]
    text, source, bucket = face_greeting.prepare(names)

    async def _speak():
        try:
            result = await voice_mcp._speak_tool(
                text, FACE_GREETING_ROOM, bypass_quiet=True)
            logger.info(f"face greeting playback [{bucket}/{source}]: {result}")
        except Exception as exc:
            logger.error(f"face greeting playback failed: {exc!r}")

    task = asyncio.create_task(_speak())
    task.add_done_callback(
        lambda fut: logger.debug(f"face greeting task done: {fut.exception()!r}")
        if not fut.cancelled() and fut.exception() else None
    )
    return {"status": "sent", "text": text, "source": source,
            "bucket": bucket, "room": FACE_GREETING_ROOM}


@app.get("/api/tts/backends")
async def api_tts_backends_list(username: str = Depends(verify_auth)):
    """List the switchable TTS backends and which one is active."""
    return {
        "active": TTS_BACKEND_ACTIVE,
        "voice": TTS_VOICE,
        "url": TTS_URL,
        "stream_url": TTS_STREAM_URL,
        "backends": {
            n: {
                "url": p["url"],
                "stream_url": p["stream_url"],
                "voice": p["voice"],
                "model": p["model"],
            }
            for n, p in TTS_BACKENDS.items()
        },
    }


@app.post("/api/tts/backends/{name}")
async def api_tts_backends_select(
    name: str, req: Request, username: str = Depends(verify_auth)
):
    """Switch the TTS backend at runtime.

    Body is optional (a bare POST switches to the preset's own voice);
    `{"voice": "kseniya"}` overrides the preset's speaker (silero speakers:
    aidar/baya/kseniya/xenia/eugene). An unknown backend is a 404 that names
    the valid ones, and NOTHING is changed on that path.
    """
    voice = None
    raw = await req.body()
    if raw:
        # An empty body is a VALID request (bare POST); req.json() would
        # raise JSONDecodeError on it — found live 11.11.2026, the tests
        # passed because json={} still sends a body.
        try:
            body = json.loads(raw)
        except ValueError:
            raise HTTPException(status_code=400, detail="body must be JSON")
        if isinstance(body, dict):
            voice = body.get("voice") or None
    try:
        applied = apply_tts_backend(name, voice)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=(
                f"unknown TTS backend {name!r}; "
                f"available: {', '.join(sorted(TTS_BACKENDS))}"
            ),
        )
    return {
        "status": "ok",
        "active": applied,
        "voice": TTS_VOICE,
        "url": TTS_URL,
        "stream_url": TTS_STREAM_URL,
        "sessions_updated": len(globals().get("_camera_sessions", [])),
    }


@app.get("/api/cameras")
async def api_cameras(username: str = Depends(verify_auth)):
    """One row per live camera room, read-only: what each room is wired to.

    Read-only on purpose — camera settings are deployment env
    (CAMERA_* overrides), and a write API here would be a second, drifting
    configuration surface. The dashboard renders this as the Rooms tab.
    """
    rows = []
    # Snapshot: the NVR voice sync mutates this list while we iterate
    # (RuntimeError otherwise), and a session may be half-built.
    for s in list(_camera_sessions):
        c = getattr(s, "config", None)
        if c is None:
            continue
        rows.append({
            "room": getattr(s, "stream_name", "?"),
            "go2rtc": f"{getattr(c, 'go2rtc_host', '')}:{getattr(c, 'go2rtc_port', 0)}",
            "playback": bool(getattr(c, "play_audio_url", "")),
            "wake": "vosk" if getattr(c, "wake_vosk_model", "") else "openwakeword",
            # Live session value, not the startup config: the dashboard
            # toggle below changes it at runtime.
            "pause_endpoint": bool(
                getattr(s, "_pause_endpoint_on", getattr(c, "pause_endpoint", False))
            ),
            "webrtc": bool(getattr(c, "webrtc", False)),
            "stt": bool(getattr(c, "whisper_url", "")),
            "tts": bool(getattr(c, "tts_url", "")),
            "muted": bool(getattr(s, "manual_muted", False)),
        })
    return rows


def _camera_source(source: str):
    """Live session by stream name, or None. Snapshot iteration like above."""
    return next(
        (s for s in list(_camera_sessions) if getattr(s, "stream_name", "") == source),
        None,
    )


@app.post("/api/cameras/{source}/mute")
async def api_camera_mute(source: str, username: str = Depends(verify_auth)):
    """Stop this camera source from hearing anything until unmuted.

    Runtime-only (resets on restart) on purpose: a mute left behind in a
    file is the kind of silent state that makes a room look broken.
    """
    s = _camera_source(source)
    if s is None:
        raise HTTPException(404, f"no camera source: {source}")
    s.manual_muted = True
    logger.info(f"[{source}] muted from the dashboard")
    return {"source": source, "muted": True}


@app.post("/api/cameras/{source}/unmute")
async def api_camera_unmute(source: str, username: str = Depends(verify_auth)):
    s = _camera_source(source)
    if s is None:
        raise HTTPException(404, f"no camera source: {source}")
    s.manual_muted = False
    logger.info(f"[{source}] unmuted from the dashboard")
    return {"source": source, "muted": False}


@app.post("/api/cameras/{source}/pause")
async def api_camera_pause(
    source: str, req: Request, username: str = Depends(verify_auth)
):
    """Toggle the pause-endpoint detector for one source, live.

    Body {"enabled": bool}. The value is read per utterance
    (_pause_endpoint_on), so no restart is needed; it is runtime-only and
    the compose value wins again after a restart.
    """
    s = _camera_source(source)
    if s is None:
        raise HTTPException(404, f"no camera source: {source}")
    body = await req.json()
    enabled = bool(body.get("enabled"))
    s._pause_endpoint_on = enabled
    logger.info(f"[{source}] pause endpoint -> {enabled} from the dashboard")
    return {"source": source, "pause_endpoint": enabled}


@app.get("/api/people")
async def api_people(username: str = Depends(verify_auth)):
    """Known people: honorific + display name, plus identity profiles when
    the identity service is configured (it also owns face/voice enrollment).
    """
    # Faces: the face-captures gallery keeps one directory per known person
    # (capitalised), so its presence IS the enrollment in this house today.
    face_names: set[str] = set()
    try:
        pending_dir = os.getenv(
            "FACE_PENDING_DIR", "/mnt/media/docker-compose/face-captures/pending"
        )
        face_names = {
            entry.lower()
            for entry in os.listdir(pending_dir)
            if not entry.startswith("_")
        }
    except OSError:
        pass

    people: dict[str, dict] = {}
    for person, hon in HONORIFIC_MAP.items():
        people.setdefault(person, {})["honorific"] = hon
    for uid in VOICE_UIDS:
        # Only voices the engine knew at boot count as enrolled.
        people.setdefault(uid, {})["voice_enrolled"] = True
    for person, name in DISPLAY_NAME_MAP.items():
        people.setdefault(person, {})["display_name"] = name
    for uid, name in SPEAKER_NAME_MAP.items():
        people.setdefault(uid, {}).setdefault("display_name", name)
    for person in face_names:
        people.setdefault(person, {})["face_enrolled"] = True
    for chat, person in TG_PERSON.items():
        people.setdefault(person, {})["telegram_id"] = chat
    ident = identity_client.IDENTITY
    if ident is not None:
        try:
            profiles = await ident.profiles()
            for person, profile in (profiles or {}).items():
                entry = people.setdefault(person, {})
                entry["identity_profile"] = True
                profile = profile if isinstance(profile, dict) else {}
                # Identity owns the person fields: its values win over the
                # legacy local maps when both know the person.
                if "honorific" in profile:
                    entry["honorific"] = str(profile.get("honorific") or "")
                if profile.get("display_name"):
                    entry["display_name"] = str(profile["display_name"])
                chats = profile.get("telegram_chat_ids") or []
                if chats:
                    entry["telegram_id"] = str(chats[0])
                # The service only ADDS sources: a voice in the SpeakerID
                # map or a face directory stays enrolled even if the profile
                # does not repeat it.
                entry["voice_enrolled"] = entry.get("voice_enrolled", False) or bool(
                    profile.get("voice_enrolled")
                )
                entry["face_enrolled"] = entry.get("face_enrolled", False) or bool(
                    profile.get("face_enrolled")
                )
        except Exception as exc:
            logger.info(f"identity profiles unavailable: {exc!r}")
    return [
        {"person": p, "honorific": props.get("honorific", ""),
         "display_name": props.get("display_name", ""),
         "telegram_id": props.get("telegram_id", ""),
         "voice_enrolled": bool(props.get("voice_enrolled")),
         "face_enrolled": bool(props.get("face_enrolled")),
         "identity_profile": bool(props.get("identity_profile"))}
        for p, props in sorted(people.items())
    ]


@app.put("/api/people/{person}")
async def api_people_put(
    person: str, req: Request, username: str = Depends(verify_auth)
):
    """Create/update one person. Empty value removes that field.

    Applied live: honorific_for_person() reads HONORIFIC_MAP at call time,
    and persisted to config/*.json so a restart keeps it.
    """
    key = person.strip().lower()
    if not key:
        raise HTTPException(400, "empty person")
    body = await req.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "body must be a JSON object")
    identity = identity_client.IDENTITY
    if identity is not None:
        # Identity owns people when configured: write there only. A local
        # double-write would recreate the divergent sources this replaces.
        fields = {}
        if "honorific" in body:
            fields["honorific"] = str(body.get("honorific") or "").strip()
        if "display_name" in body:
            fields["display_name"] = str(body.get("display_name") or "").strip()
        if "telegram_id" in body:
            chat = str(body.get("telegram_id") or "").strip()
            fields["telegram_chat_ids"] = [chat] if chat else []
        try:
            profile = await identity.upsert(key, fields)
        except identity_client.IdentityError as exc:
            logger.warning(f"identity write failed for {key}: {exc}")
            raise HTTPException(502, f"identity write failed: {exc}")
        profile = profile if isinstance(profile, dict) else {}
        return {
            "person": key,
            "honorific": str(profile.get("honorific") or ""),
            "display_name": str(profile.get("display_name") or ""),
            "telegram_id": next(iter(profile.get("telegram_chat_ids") or []), ""),
        }
    if "honorific" in body:
        hon = str(body.get("honorific") or "").strip()
        if hon:
            HONORIFIC_MAP[key] = hon
        else:
            HONORIFIC_MAP.pop(key, None)
        _save_json(HONORIFIC_FILE, HONORIFIC_MAP)
    if "display_name" in body:
        name = str(body.get("display_name") or "").strip()
        if name:
            DISPLAY_NAME_MAP[key] = name
        else:
            DISPLAY_NAME_MAP.pop(key, None)
        _save_json(DISPLAY_NAME_FILE, DISPLAY_NAME_MAP)
    if "telegram_id" in body:
        chat = str(body.get("telegram_id") or "").strip()
        # One chat id per person from the dashboard: re-pointing replaces
        # the previous one (the bot's allowlist is separate).
        for old in [c for c, p in TG_PERSON.items() if p == key]:
            TG_PERSON.pop(old, None)
        if chat:
            TG_PERSON[chat] = key
        _save_json(TG_PERSON_FILE, TG_PERSON)
    return {
        "person": key,
        "honorific": HONORIFIC_MAP.get(key, ""),
        "display_name": DISPLAY_NAME_MAP.get(key) or SPEAKER_NAME_MAP.get(key, ""),
        "telegram_id": next((c for c, p in TG_PERSON.items() if p == key), ""),
    }


@app.delete("/api/people/{person}")
async def api_people_delete(person: str, username: str = Depends(verify_auth)):
    key = person.strip().lower()
    identity = identity_client.IDENTITY
    if identity is not None:
        # The profile record goes first: if identity is down, nothing is
        # deleted anywhere and the operator can retry.
        try:
            await identity.delete(key)
        except identity_client.IdentityError as exc:
            logger.warning(f"identity delete failed for {key}: {exc}")
            raise HTTPException(502, f"identity delete failed: {exc}")
    HONORIFIC_MAP.pop(key, None)
    SPEAKER_NAME_MAP.pop(key, None)
    DISPLAY_NAME_MAP.pop(key, None)
    for chat in [c for c, p in TG_PERSON.items() if p == key]:
        TG_PERSON.pop(chat, None)
    _save_json(HONORIFIC_FILE, HONORIFIC_MAP)
    _save_json(SPEAKER_NAME_FILE, SPEAKER_NAME_MAP)
    _save_json(DISPLAY_NAME_FILE, DISPLAY_NAME_MAP)
    _save_json(TG_PERSON_FILE, TG_PERSON)
    # The face gallery is a source too: leaving it behind made a deleted
    # person reappear on the next load (vladislava, 21.12.2026). Archived,
    # not destroyed, so a mistaken delete stays recoverable.
    archived = 0
    gallery = os.getenv(
        "FACE_PENDING_DIR", "/mnt/media/docker-compose/face-captures/pending"
    )
    try:
        entries = [
            e for e in os.listdir(gallery)
            if not e.startswith("_") and e.lower() == key
            and os.path.isdir(os.path.join(gallery, e))
        ]
    except OSError:
        entries = []
    if entries:
        archive_dir = os.path.join(gallery, "_archive")
        os.makedirs(archive_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for entry in entries:
            os.rename(
                os.path.join(gallery, entry),
                os.path.join(archive_dir, f"{entry}-{stamp}"),
            )
            archived += 1
    logger.info(f"👤 person deleted: {key} (gallery dirs archived: {archived})")
    return {"person": key, "removed": True, "removed_from_gallery": archived}


@app.get("/api/identity")
async def api_identity(username: str = Depends(verify_auth)):
    """Speaker-identification state: what is configured and who was last heard.

    Identification runs on every utterance and only reaches the logs;
    this makes it visible to the operator without tailing the log.
    """
    return {
        "identity_service": bool(os.getenv("IDENTITY_URL", "")),
        "speaker_id": bool(SPEAKER_ID_URL),
        "honorifics": HONORIFIC_MAP,
        "last_honorific": _last_honorific,
        "last_from_identity": _honorific_from_identity,
    }


async def stop_camera_sessions():
    """Gracefully stop every camera session and clear the registry.

    Called from the FastAPI shutdown hook so ffmpeg/RTSP sockets are
    closed before the process exits (avoids zombie ffmpeg on restart).
    """
    global _camera_sessions
    for s in _camera_sessions:
        await s.stop()
    _camera_sessions.clear()


# --- Event-loop stall monitor ------------------------------------------------
# Turn of 29.09.2026, 11:39:26–11:39:38: the L2 worker logged `done` at
# 28.148 but this process logged it at 38.126, while every hop measured
# <0.4 s in isolation right afterwards — i.e. ~10 s vanished somewhere this
# code cannot see from the outside (the log write itself is synchronous, so
# a blocked loop shows exactly this shape). The monitor is the only witness:
# it measures how late its own 1 s deadline was rescheduled.
_LOOP_STALL_THRESHOLD = 2.0


def _env_seconds(name: str, default: float) -> float:
    """Read a non-negative number of seconds from the environment."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


# A stall longer than this is fatal: the process exits with code 1 and Docker
# (RestartPolicy=unless-stopped) restarts the gateway instead of leaving it
# hung for hours. Measured 08.11.2026: the loop froze at ~10:24 and stayed
# frozen for ~3 hours while every room went silent. 60 s is long enough that
# a brief hitch (GC, a slow DNS, a momentary btrfs stall) does not kill us,
# and short enough that a real wedge costs at most a minute of silence.
# `0` disables it — dump-only mode, as everywhere else in this file.
_LOOP_STALL_FATAL_S = _env_seconds("LOOP_STALL_FATAL_S", 60.0)


# A stall longer than this dumps every thread's stack from faulthandler's own
# C thread, so it fires while the loop itself cannot. 20 s is the number the
# two unanswered stalls asked for: 124.3 s on 05.11.2026 and 44.9 s on
# 07.11.2026, both with nothing in the log saying WHAT blocked — the loop
# cannot report on itself, and the blocked call leaves no line at all.
# `0` disables it, which is what `0` means everywhere else in this file.
_LOOP_DUMP_AFTER_S = _env_seconds("LOOP_STALL_DUMP_S", 20.0)
_stall_dump_file = None
_LOOP_HEARTBEAT = time.monotonic()
_stall_watchdog_thread = None
_loop_monitor_task: asyncio.Task | None = None


def _open_stall_dump_file():
    """Where a stall dump goes: the durable log directory, else stderr.

    `faulthandler` writes to a FILE DESCRIPTOR, so a StringIO is useless and
    the handle has to stay open for the life of the process. The durable
    directory wins because the whole point is to read the dump AFTER a
    restart — `docker logs` is exactly what the 05.11 investigation lost.
    """
    log_dir = os.environ.get("GATEWAY_LOG_DIR", "").strip()
    if not log_dir:
        return sys.stderr
    try:
        os.makedirs(log_dir, exist_ok=True)
        return open(os.path.join(log_dir, "loop_stalls.log"), "a",
                    buffering=1, encoding="utf-8")
    except Exception as e:
        logger.warning(f"loop stall dump file unavailable ({e!r}) — using stderr")
        return sys.stderr


def _stall_watchdog_check_once() -> bool:
    """One watchdog pass: dump stacks iff the loop heartbeat is stale.

    Returns True when a dump was written. The heartbeat is updated by
    loop_stall_monitor every tick; the watchdog THREAD (not faulthandler\u0027s
    fuse) compares it against wall clock, so it fires while the loop itself
    cannot — and only on a GENUINELY stale heartbeat. The old fuse fired
    whenever the re-arm tick was merely delayed past half the fuse: 25 of
    the 57 dumps in logs/loop_stalls.log caught the monitor re-arming
    ITSELF, with no timestamps to correlate against the stall lines.
    Each dump is therefore headered with a UTC timestamp and followed by
    a second snapshot 2 s later, so "loop moved" vs "same stack" is
    visible at a glance."""
    if _LOOP_DUMP_AFTER_S <= 0:
        return False
    age = time.monotonic() - _LOOP_HEARTBEAT
    if age < _LOOP_DUMP_AFTER_S:
        return False
    fh = _stall_dump_file if _stall_dump_file is not None else sys.stderr
    try:
        fh.write(
            f"\n=== loop stall: heartbeat stale {age:.1f}s "
            f"(threshold {_LOOP_DUMP_AFTER_S:.0f}s) at "
            f"{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} ===\n"
        )
        fh.flush()
        faulthandler.dump_traceback(file=fh)
        time.sleep(2.0)
        fh.write("\n=== second snapshot (+2s) ===\n")
        fh.flush()
        faulthandler.dump_traceback(file=fh)
    except Exception as e:
        logger.warning(f"loop stall dump failed: {e!r}")
        return False
    return True


def _stall_watchdog_loop() -> None:
    """Watchdog thread: sleep 1 s, then check the heartbeat. After a dump,
    wait for the heartbeat to RECOVER before arming again — dumping every
    second through a long stall would bury the file in identical stacks."""
    while True:
        time.sleep(1.0)
        try:
            if _stall_watchdog_check_once():
                while (
                    _LOOP_DUMP_AFTER_S > 0
                    and time.monotonic() - _LOOP_HEARTBEAT >= _LOOP_DUMP_AFTER_S
                ):
                    time.sleep(1.0)
        except Exception:
            pass


def _start_stall_watchdog() -> None:
    """Start the watchdog thread once. A missing diagnostic must never take
    the gateway down, but it must not be silent either: an unstarted dump
    is indistinguishable from a stall that left no stack."""
    global _stall_watchdog_thread
    if _LOOP_DUMP_AFTER_S <= 0:
        return
    if _stall_watchdog_thread is not None and _stall_watchdog_thread.is_alive():
        return
    _stall_watchdog_thread = threading.Thread(
        target=_stall_watchdog_loop, name="stall-watchdog", daemon=True
    )
    _stall_watchdog_thread.start()
    logger.info(
        f"loop stall watchdog armed: dump if heartbeat stale "
        f">{_LOOP_DUMP_AFTER_S:.0f}s"
    )

# Telegram source (optional): the bot and its long-poll task, created in
# on_startup() only when TELEGRAM_BOT_TOKEN is set, cancelled there in
# on_shutdown() so no poll request or chat worker outlives the app.
_telegram_bot: "telegram_client.TelegramBot | None" = None
_telegram_task: asyncio.Task | None = None

# Hermes MCP server (proactive speech, voice_mcp.py): started in
# on_startup() after the camera sessions exist, cancelled in on_shutdown().
_mcp_task: asyncio.Task | None = None


async def loop_stall_monitor() -> None:
    """Log when the event loop stops scheduling tasks, and dump stacks on a long one.

    A stall freezes everything at once — SSE reads, queue puts, TTS
    synthesis, WS sends — which is what the 12 s of dead air in that turn
    looked like. One coroutine, one sleep per second: cheap enough to run
    permanently, and the blocked code can never log about itself.
    """
    global _LOOP_HEARTBEAT
    while True:
        t0 = time.monotonic()
        await asyncio.sleep(1.0)
        now = time.monotonic()
        lag = now - t0 - 1.0
        if lag >= _LOOP_STALL_THRESHOLD:
            logger.warning(f"🐌 [Loop] event loop stalled for {lag:.1f}s")
        # A stall longer than the fatal threshold cannot be logged out of — the
        # loop itself is frozen. The only sane recovery is to die and let
        # Docker's unless-stopped restart policy bring the gateway back.
        if _LOOP_STALL_FATAL_S > 0 and lag >= _LOOP_STALL_FATAL_S:
            logger.critical(
                f"💀 [Loop] event loop stalled for {lag:.1f}s >= "
                f"{_LOOP_STALL_FATAL_S:.0f}s fatal threshold — exiting so "
                f"Docker restarts the gateway"
            )
            os._exit(1)
        _LOOP_HEARTBEAT = now


async def _telegram_speak_on_camera(text: str, room: str) -> bool:
    """Speak a user-ordered phrase on one camera (Telegram «скажи в …»).

    No proactive guards: this is a direct order, not an announcement. The
    return must be the HONEST playback flag — `_speak()` returns is_question,
    a property of the text, which would report every non-question as a failure.
    """
    target = [s for s in _camera_sessions if s.stream_name == room]
    if not target:
        return False
    session = target[0]
    session._last_play_ok = False   # a failed TTS must not inherit last turn's True
    try:
        await session._speak(text, text)
        return bool(session._last_play_ok)
    except Exception as e:
        logger.warning(f"[Telegram] camera speak failed in {room}: {e!r}")
        return False


@app.on_event("startup")
async def on_startup():
    """Lifespan hook: bring up the go2rtc camera sessions with the app."""
    # Empty IDENTITY_URL leaves IDENTITY None and every call site on Phase A.
    identity_client.init_identity()
    if identity_client.IDENTITY is not None:
        logger.info(f"identity service enabled: {identity_client.IDENTITY.url}")
    await start_camera_sessions()
    # Hermes MCP: proactive speech on its own port. The session list is the
    # LIVE list object (voice_mcp holds it by reference), and the server
    # only exists when MCP_TOKEN is set — empty means fail-closed.
    voice_mcp.set_sessions(_camera_sessions)
    global _mcp_task, _face_greeting_warm_task, _face_watcher, _identity_refresh_task
    global _voice_sync_task
    # Pull the NVR's voice-room list on a timer: the NVR owns which cameras
    # are rooms, and a checkbox there must apply without a container recreate.
    if (os.getenv("NVR_VOICE_URL") or "").strip() and _voice_sync_interval() > 0:
        _voice_sync_task = asyncio.create_task(_voice_sync_loop(), name="voice-sync")
    if identity_client.IDENTITY is not None:
        _identity_refresh_task = asyncio.create_task(
            identity_refresh_loop(), name="identity-refresh")
    _mcp_task = asyncio.create_task(voice_mcp.run_mcp_server(), name="voice-mcp")
    # Pre-generate one LLM phrase per known person for the CURRENT part of the
    # day, in the BACKGROUND: a live Hermes call is ~17 s (measured), so the
    # port must open without waiting for it. The first arrival falls back to
    # the time-neutral phrase if the cache is not ready yet.
    _face_greeting_warm_task = asyncio.create_task(
        _warm_face_greetings(), name="face-greeting-warm")
    # Stage 2: the gateway itself watches the face-captures events. Disabled by
    # default (CI/local); FACE_GREETINGS_ENABLED=1 in production only, and the
    # old face-greeting-handler must be STOPPED before this is turned on or
    # both would send Telegram and speak at once.
    if os.getenv("FACE_GREETINGS_ENABLED", "") == "1":
        if not os.getenv("FACE_API_URL", ""):
            logger.error(
                "📷 face greetings enabled but FACE_API_URL is empty; watcher not started"
            )
        else:
            _face_watcher = face_events.FaceGreetingWatcher()
            _face_watcher.start()
    # Diagnostics stay on in every mode (prod, CI image, local): a stalled
    # loop is invisible to the code running inside it.
    global _loop_monitor_task, _stall_dump_file
    _stall_dump_file = _open_stall_dump_file()
    _start_stall_watchdog()
    if _LOOP_DUMP_AFTER_S > 0:
        where = getattr(_stall_dump_file, "name", "<stderr>")
        logger.info(f"loop stall dump -> {where} if the loop stops for "
                    f">{_LOOP_DUMP_AFTER_S:.0f}s")
    _loop_monitor_task = asyncio.create_task(loop_stall_monitor())
    # Telegram as a third source: one long-poll task in the SAME loop (no
    # webhook, no extra port). Disabled entirely without a token; the
    # helpers are injected here because telegram_client must not import
    # main (main imports it).
    global _telegram_bot, _telegram_task
    if TELEGRAM_BOT_TOKEN:
        raw_streams = os.getenv("CAMERA_STREAMS", "")
        camera_streams = tuple(s.strip() for s in raw_streams.split(",") if s.strip())
        _telegram_bot = telegram_client.build_telegram_bot(
            token=TELEGRAM_BOT_TOKEN,
            allowed_chat_ids=TELEGRAM_ALLOWED_CHAT_IDS,
            reply_voice=TELEGRAM_REPLY_VOICE,
            allow_groups=TELEGRAM_ALLOW_GROUPS,
            max_voice_s=TELEGRAM_MAX_VOICE_S,
            turn_timeout=TELEGRAM_TURN_TIMEOUT,
            cooldown=TELEGRAM_COOLDOWN_S,
            api_base=TELEGRAM_API_BASE,
            state_file=TELEGRAM_STATE_FILE,
            log_transcripts=LOG_TRANSCRIPTIONS,
            backend=llm_backend,
            transcribe=fetch_transcription,
            tts_mp3=_telegram_tts,
            make_session_id=lambda chat: make_chat_id(f"tg:{chat}"),
            honorific_for_chat=honorific_for_chat,
            go2rtc_host=os.getenv("GO2RTC_HOST", ""),
            go2rtc_port=env_int("GO2RTC_PORT", 1984),
            camera_streams=camera_streams,
            # Live list (13.12.2026 wave 1.6): NVR-synced rooms (pantry)
            # become sessions without a restart; the env tuple above is
            # only the pre-sync fallback.
            camera_streams_provider=lambda: tuple(
                s.stream_name for s in _camera_sessions
            ),
            speak_on_camera=_telegram_speak_on_camera,
        )
        _telegram_task = asyncio.create_task(
            _telegram_bot.run(), name="telegram-poll"
        )
        logger.info("✈️ Telegram source starting (long polling)")
    else:
        logger.info("✈️ Telegram source disabled (TELEGRAM_BOT_TOKEN is empty)")

    # SIP calls from cameras/intercoms reach the house through AMI.
    global _ami_task
    ami_secret = os.getenv("ASTERISK_AMI_SECRET", "")
    if ami_secret:
        listener = ami_events.AmiListener(
            os.getenv("ASTERISK_AMI_ADDR", "127.0.0.1:5038"),
            os.getenv("ASTERISK_AMI_USER", ""),
            ami_secret,
            on_ami_event,
        )
        _ami_task = asyncio.create_task(listener.run(), name="ami-listener")
        logger.info("☎️ AMI listener starting (SIP call announcements)")
    else:
        logger.info("☎️ AMI listener disabled (ASTERISK_AMI_SECRET is empty)")

    global _ari_task, _ari_client
    ari_secret = os.getenv("ASTERISK_ARI_SECRET", "")
    if ari_secret:
        ari = ari_client.AriClient(
            os.getenv("ASTERISK_ARI_URL", "http://127.0.0.1:8088"),
            os.getenv("ASTERISK_ARI_USER", "nvr"),
            ari_secret,
            _ARI_APP,
            on_ari_event,
        )
        _ari_client = ari
        _ari_task = asyncio.create_task(ari.run(), name="ari-events")
        logger.info(f"📞 ARI listener starting (app={_ARI_APP})")
    else:
        logger.info("📞 ARI listener disabled (ASTERISK_ARI_SECRET is empty)")


@app.on_event("shutdown")
async def on_shutdown():
    """Lifespan hook: tear the camera sessions down before exit."""
    if _ami_task is not None:
        _ami_task.cancel()
    if _ari_task is not None:
        _ari_task.cancel()
    if _loop_monitor_task is not None:
        _loop_monitor_task.cancel()
    # The timer must stop BEFORE the sessions it reconciles: a sync running
    # during teardown could start a room again after stop_camera_sessions().
    global _voice_sync_task, _camera_http_session
    if _voice_sync_task is not None:
        _voice_sync_task.cancel()
        try:
            await _voice_sync_task
        except asyncio.CancelledError:
            pass
        _voice_sync_task = None
    # Hermes MCP: cancel the server task and any proactive playback it left
    # outstanding — a phrase must not outlive the gateway stop.
    global _mcp_task, _face_greeting_warm_task, _face_watcher, _identity_refresh_task
    if _face_watcher is not None:
        await _face_watcher.stop()
        _face_watcher = None
    if _identity_refresh_task is not None:
        _identity_refresh_task.cancel()
        try:
            await _identity_refresh_task
        except asyncio.CancelledError:
            pass
        _identity_refresh_task = None
    if _face_greeting_warm_task is not None:
        _face_greeting_warm_task.cancel()
        _face_greeting_warm_task = None
    if _mcp_task is not None:
        _mcp_task.cancel()
        try:
            await _mcp_task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning(f"[MCP] task ended with: {e}")
        _mcp_task = None
    try:
        await voice_mcp.stop_speak_tasks()
    except Exception as e:
        logger.warning(f"[MCP] speak tasks stop failed: {e}")
    # Telegram: cancel the poll (its finally cancels every per-chat worker
    # and closes the aiohttp session) and wait for it, so shutdown never
    # leaves a stray getUpdates against a dead loop.
    global _telegram_bot, _telegram_task
    if _telegram_task is not None:
        _telegram_task.cancel()
        try:
            await _telegram_task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            # The task logs its own fatal errors (bad token); never let a
            # cleanup await fail the shutdown sequence.
            logger.warning(f"[Telegram] task ended with: {e}")
        _telegram_task = None
        _telegram_bot = None
    await stop_camera_sessions()
    if _camera_http_session is not None and not _camera_http_session.closed:
        await _camera_http_session.close()
        _camera_http_session = None


def _install_durable_log() -> None:
    """Write the log to a file the HOST keeps, not only to stderr.

    **Why this exists.** `docker compose up --build` recreates the container, and
    the container's json-file log dies with it. That is not a theoretical loss:
    on 10.10.2026 it destroyed the gateway log holding the 09:10 kitchen level
    window, which is why that investigation could not be closed — every
    instrument for it was gone. It has now happened twice, and the log is the
    only place several of the recorded diagnoses exist at all.

    So the file lives on a bind-mounted host directory (`GATEWAY_LOG_DIR`, wired
    in `docker-compose.yml`) and is written by loguru itself rather than by the
    Docker logging driver. Rotation is bounded so it cannot fill the disk:
    `GATEWAY_LOG_ROTATION` (default 50 MB) with `GATEWAY_LOG_RETENTION` (5).

    stderr is KEPT — `docker logs` remains the convenient instrument, and the
    watchdog already reads it. This adds a second, surviving copy; it does not
    move the first.
    """
    import os

    log_dir = os.environ.get("GATEWAY_LOG_DIR", "").strip()
    if not log_dir:
        return          # not configured: stderr only, as before
    try:
        os.makedirs(log_dir, exist_ok=True)
        rotation = os.environ.get("GATEWAY_LOG_ROTATION", "50 MB")
        retention = env_int("GATEWAY_LOG_RETENTION", 5)
        logger.add(
            os.path.join(log_dir, "gateway.log"),
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
            enqueue=True,
        )
        # loguru uses `{}` braces, NOT printf `%s`: the printf form reaches the
        # log verbatim, which is how a confirmation line can look like it proved
        # something while printing nothing that it asserts.
        logger.info(f"durable log -> {log_dir} (rotation={rotation}, retention={retention})")
    except Exception as e:
        # Never let logging setup take the process down: a full or read-only disk
        # must cost us the file, not the gateway.
        logger.warning(f"durable log unavailable ({e!r}); stderr only")


if __name__ == "__main__":
    import uvicorn

    _install_durable_log()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=18792,
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )
