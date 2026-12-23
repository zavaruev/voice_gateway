"""Central env configuration for smolagents-worker (cascade level 2).

PURPOSE
    One import-time configuration surface for this service: every URL,
    credential and timeout is read from the environment here, once, so
    app.py / tools.py / honesty.py just `import config` and no address or
    secret is ever written into the code (the repository is PUBLIC — env
    vars only, defaults below point at the home LAN and are overridden in
    docker-compose.yml `environment:`).

ROLE IN THE CASCADE
    ESP32 satellite -> main.py (FastAPI :6050, audio/VAD/STT/TTS)
    -> jev-router (L1, :8091) -> THIS SERVICE (L2, :8092, POST /invoke)
    -> Hermes (L3 expert) / Home Assistant (MCP+REST) / Qdrant / Ollama.
    Each URL constant below is exactly one hop of that chain.

ENV VARS (all optional; override before the process starts)
    OMNIROUTE_URL, OMNIROUTE_COMBO   primary FREE LLM, OpenAI-compatible /v1
    HERMES_URL, HERMES_API_KEY, HERMES_MODEL   L3 failover + hermes_expert
    HA_URL, HA_TOKEN                 Home Assistant REST + /api/mcp (Bearer)
    ROUTER_URL                       jev-router (/weather, SSE /route)
    QDRANT_URL, OLLAMA_URL, EMBED_MODEL   dialogue memory (embed + search)
    WORKER_TIMEOUT       hard cap per /invoke request, seconds
    MAX_STEPS            CodeAgent step ceiling — bounds a looping model
    HEARTBEAT_INTERVAL   SSE progress period, kept <= 20 s so the turn
                         watchdog upstream hears a live gateway instead of
                         silence (replaces the old 30 s watchdog)
    LLM_CALL_TIMEOUT     per-completion OpenAI timeout (plus 1 retry)
    TOOL_TIMEOUT         per-tool HTTP budget (ha_*)
    EXPERT_TIMEOUT       hermes_expert budget — L3 diagnostics are slow

CONTRACT / FAILURE MODES
    Plain module-level constants evaluated at import. `_f`/`_i` raise
    ValueError on a malformed numeric env value — deliberately fail fast at
    startup instead of misbehaving mid-conversation. Ports 8091/8092 carry
    no auth by deliberate decision (home LAN only): never expose them.
"""

import os


def _f(name: str, default: str) -> float:
    """Env var as float (falls back to `default` string). Raises ValueError
    at import time if the variable is set but not numeric."""
    return float(os.getenv(name, default))


def _i(name: str, default: str) -> int:
    """Env var as int. Goes through float first so values like "15.0"
    (a compose file may render numbers that way) still parse."""
    return int(float(os.getenv(name, default)))


# --- LLM for code generation (cloud OmniRoute combo, failover -> Hermes) ---
OMNIROUTE_URL = os.getenv("OMNIROUTE_URL", "http://192.168.22.101:20128").rstrip("/")
OMNIROUTE_COMBO = os.getenv("OMNIROUTE_COMBO", "auto/best-free")

HERMES_URL = os.getenv("HERMES_URL", "http://192.168.22.102:8642").rstrip("/")
HERMES_API_KEY = os.getenv("HERMES_API_KEY", "")
HERMES_MODEL = os.getenv("HERMES_MODEL", "hermes-agent")

# --- Tool backends ---
HA_URL = os.getenv("HA_URL", "http://192.168.22.111:8123").rstrip("/")
HA_TOKEN = os.getenv("HA_TOKEN", "")
ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8091").rstrip("/")

QDRANT_URL = os.getenv("QDRANT_URL", "http://192.168.22.102:6333").rstrip("/")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://192.168.22.102:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
# Embeddings server (OpenAI /v1/embeddings): dedicated llama-server
# container in the module compose; unset falls back to OLLAMA_URL.
EMBEDDINGS_URL = os.getenv("EMBEDDINGS_URL", "") or OLLAMA_URL

# --- Kodi boxes (media library search + play by title) ---
# SEED HOSTS ONLY: a box is matched to its HA entity by its own zeroconf name
# (System.FriendlyName -> "LE-zal" == friendly_name "LE-zal"), so this is not a
# room table — an IP change means editing one list, nothing else. Verified
# 03.10.2026: .105 = LE-zal (living room), .118 = LE-spalnya (bedroom),
# .245 = LE-Kitchen (кухня); the fourth box (LE-vlada) was OFFLINE and is not
# in this list, which is why it is reported as unreachable rather than
# silently absent.
# Each entry is `[user:pass@]host` — the credentials are PER BOX, because they
# are: LE-zal/.105, LE-spalnya/.118 and LE-Kitchen/.245 answer to kodi/2441,
# while LE-vlada/.176 (found 03.10.2026 by DNS `le-vlada.local`) answers to
# kodi/kodi. Without the inline form that box is probed with the wrong password
# and reports itself «не отвечает» — a wrong diagnosis, not a real outage.
# `[user:pass@]host` in KODI_HOSTS, global pair as the fallback.
KODI_USER = os.getenv("KODI_USER", "")
KODI_PASS = os.getenv("KODI_PASS", "")
KODI_HOSTS: list[str] = [h.strip() for h in os.getenv("KODI_HOSTS", "").split(",")
                         if h.strip()]
KODI_TIMEOUT = _f("KODI_TIMEOUT", "6")

# --- Runtime limits ---
WORKER_TIMEOUT = _f("WORKER_TIMEOUT", "120")     # hard cap per /invoke request
MAX_STEPS = _i("MAX_STEPS", "8")                 # CodeAgent steps ceiling
HEARTBEAT_INTERVAL = _f("HEARTBEAT_INTERVAL", "15")  # progress SSE, <=20 s
LLM_CALL_TIMEOUT = _f("LLM_CALL_TIMEOUT", "40")  # per-completion OpenAI timeout
# Three shorter shots at a flaky free pool beat one long one: a single slow
# provider can eat the whole 120 s worker budget on step 1 (23.12.2026).
LLM_MAX_RETRIES = _i("LLM_MAX_RETRIES", "2")
TOOL_TIMEOUT = _f("TOOL_TIMEOUT", "20")          # per-tool HTTP (ha_*)
# Must stay well below the gateway's WATCHDOG_TIMEOUT (90 s): a tool that
# blocks for longer than that guarantees the satellite has already spoken
# the "I'm stuck, please repeat" apology before the real answer exists.
# 2026-09-27: hermes_expert burned 92 s of a 90 s budget on a one-word
# utterance, pushing the whole turn to 104 s and turning a clarifying
# question into a dead turn. 25 s keeps the expert useful without letting
# it eat the turn.
EXPERT_TIMEOUT = _f("EXPERT_TIMEOUT", "25")      # hermes_expert tool
