"""Cached Valetudo segment ↔ room-name map for deterministic vacuum routing.

Loaded synchronously at import so the first voice command after a router boot
never waits on the robot's HTTP API. Refreshed in the background by `app`'s
lifespan; a failed refresh keeps the last good map. Source of truth for the
baked fallback is docs/REFERENCE.md (measured 01.10.2026, 6 segments).
"""

import asyncio
import json
import logging
import os
import tempfile
from datetime import datetime, timezone

import aiohttp

_log = logging.getLogger("vacuum_zones")

CACHE_PATH = os.getenv("VALETUDO_ZONES_CACHE", "/app/data/vacuum_zones.json")
VALETUDO_URL = os.getenv("VALETUDO_URL", "http://192.168.22.166")
CAPABILITY_PATH = "/api/v2/robot/capabilities/MapSegmentationCapability"
HTTP_TIMEOUT_S = 5.0
REFRESH_INTERVAL_S = 3600

BAKED_SEGMENTS = [
    {"id": "16", "name": "Living_room", "area": "Living Room"},
    {"id": "17", "name": "Kitchen", "area": "Kitchen"},
    {"id": "18", "name": "Bedroom_Vlada", "area": "Bedroom Vlada"},
    {"id": "19", "name": "Bedroom", "area": "Bedroom"},
    {"id": "20", "name": "Corridor", "area": "Corridor"},
    {"id": "21", "name": "Entrance", "area": "Entrance"},
]

# Valetudo names are underscores; HA areas are display names (resolver.ROOMS).
_NAME_TO_AREA = {
    "living room": "Living Room",
    "kitchen": "Kitchen",
    "bedroom vlada": "Bedroom Vlada",
    "bedroom": "Bedroom",
    "corridor": "Corridor",
    "entrance": "Entrance",
}
# RU stems the user actually speaks, mapped to the same canonical area names.
_AREA_STEMS = {
    "кухн": "Kitchen",
    "гостин": "Living Room",
    "зал": "Living Room",
    "спальн": "Bedroom",
    "владин": "Bedroom Vlada",
    "коридор": "Corridor",
    "прихож": "Entrance",
}
_VACUUM_WORDS = ("робот", "пылесос", "уберет", "убира", "убрат", "прибер")

_STATE: dict = {"updated_at": "", "source": "baked", "segments": []}


def _norm(s: str) -> str:
    return " ".join((s or "").lower().replace("_", " ").split())


def _area_for_name(name: str) -> str:
    norm = _norm(name)
    return _NAME_TO_AREA.get(norm, norm.title())


def _normalize(raw: list[dict]) -> list[dict]:
    out = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id", "")).strip()
        name = str(item.get("name", "")).strip()
        if not sid or not name:
            continue
        out.append({"id": sid, "name": name, "area": item.get("area") or _area_for_name(name)})
    return out


def _set_state(segments: list[dict], source: str) -> dict:
    global _STATE
    _STATE = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "segments": _normalize(segments),
    }
    return snapshot()


def snapshot() -> dict:
    """A copy, so a caller cannot mutate the process-wide map by accident."""
    return {
        "updated_at": _STATE["updated_at"],
        "source": _STATE["source"],
        "segments": [dict(s) for s in _STATE["segments"]],
    }


def _write(state: dict) -> None:
    parent = os.path.dirname(CACHE_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="vacuum_zones.", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, CACHE_PATH)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def apply(segments: list[dict], source: str) -> dict:
    """Replace the in-process map and persist it atomically."""
    state = _set_state(segments, source)
    _write(state)
    return state


def load() -> dict:
    """Read the on-host cache; fall back to the baked table on any problem."""
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            data = json.load(f)
        segments = data.get("segments")
        if not isinstance(segments, list) or not _normalize(segments):
            raise ValueError("no segments")
        return _set_state(segments, data.get("source") or "cache")
    except Exception as e:
        _log.warning("vacuum zone cache unavailable (%s); using baked map", e)
        return _set_state(BAKED_SEGMENTS, "baked")


def zone_for_area(area: str) -> dict | None:
    """Find the cached segment for an HA display area or a spoken RU room word."""
    norm = _norm(area)
    canonical = _NAME_TO_AREA.get(norm)
    if not canonical:
        for stem, value in _AREA_STEMS.items():
            if stem in norm:
                canonical = value
                break
    canonical = canonical or (area or "")
    for seg in _STATE["segments"]:
        if _norm(seg["area"]) == _norm(canonical):
            return dict(seg)
    return None


def has_zone(area: str) -> bool:
    return zone_for_area(area) is not None


def refusal_for(text: str, area: str) -> str | None:
    """Honest sentence when a vacuum request names a room with no segment."""
    t = (text or "").lower()
    if not any(w in t for w in _VACUUM_WORDS) or has_zone(area):
        return None
    return f"У пылесоса нет зоны «{area}»."


async def fetch_segments(url: str | None = None, timeout_s: float = HTTP_TIMEOUT_S) -> list[dict]:
    """Read the robot's live map. Raises on failure; the caller decides the fallback."""
    target = (url or VALETUDO_URL).rstrip("/") + CAPABILITY_PATH
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(target) as resp:
            resp.raise_for_status()
            data = await resp.json(content_type=None)
    if not isinstance(data, list):
        raise ValueError("unexpected capability payload")
    return data


async def refresh() -> dict:
    """Best-effort update; never raises and never blocks a voice turn."""
    try:
        segments = await fetch_segments()
        if not _normalize(segments):
            raise ValueError("empty segment list")
        state = apply(segments, "valetudo")
        _log.info("vacuum zones refreshed from Valetudo: %d segments", len(state["segments"]))
        return state
    except Exception as e:
        _log.warning("vacuum zone refresh failed (%s); keeping cached map", e)
        return snapshot()


async def start_refresh(interval_s: int = REFRESH_INTERVAL_S) -> None:
    """Lifespan task: refresh once at boot, then hourly."""
    while True:
        await refresh()
        await asyncio.sleep(interval_s)


load()
