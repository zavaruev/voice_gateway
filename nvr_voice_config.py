"""Pull the voice-room configuration from the NVR.

The NVR owns which cameras are voice rooms: its camera card stores a flag and
a JSONB of overrides, and it serves them over an integration-token endpoint
(`GET /api/v1/integration/voice/cameras`). This module is the one place that
turns that JSON into VoiceCamera objects for the gateway.

Two rules shape everything here:

* never raise into the caller. It runs beside the live audio path, and an NVR
  that is down must cost a log line, not the rooms that already work.
* "unreachable" is NOT "empty". None means the pull failed and the caller must
  keep what it has; [] means the NVR answered and no camera is enabled, which
  is authoritative and stops every room. Collapsing the two would make an
  outage indistinguishable from a deliberate "all off".
"""

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("nvr_voice_config")

# The room name flows into env-like gateway keys (upper case, hyphen
# preserved) and into the router's Area table, so the allowed set is narrow and explicit.
ROOM_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")

# Keys the gateway actually reads. Everything else is dropped with a
# warning: an unknown key would silently do nothing while looking configured.
_SETTING_KINDS = {
    "wake_word": "str",
    "wake_vosk_model": "str",
    "wake_threshold": "num01",
    "wake_highpass_hz": "num1000",
    "pause_endpoint": "bool",
    "streaming_stt": "bool",
    "webrtc": "bool",
    "attention_pip": "bool",
    "followup": "followup",
}
KNOWN_SETTINGS = tuple(_SETTING_KINDS)


@dataclass(frozen=True)
class VoiceCamera:
    """One enabled room, as the NVR describes it."""

    name: str
    camera_id: str
    source_url: str = ""
    play_audio_url: str = ""
    play_audio_user: str = ""
    play_audio_password: str = ""
    nats_url: str = ""
    settings: dict = field(default_factory=dict)


class ConfigError(ValueError):
    """The payload shape is unusable (not: one bad entry)."""


_URL_PREFIXES = ("rtsp://", "http://", "https://")


def _url(value) -> str | None:
    """Normalised URL: "" for absent, the value when the scheme is known,
    None when it is not (the caller then skips the entry)."""
    s = str(value or "").strip()
    if not s:
        return ""
    return s if s.startswith(_URL_PREFIXES) else None


def _setting_ok(key: str, value) -> bool:
    kind = _SETTING_KINDS[key]
    if kind == "bool":
        return isinstance(value, bool)
    # bool is a subclass of int: without this branch True would become a number and a 1.0 threshold.
    if isinstance(value, bool):
        return False
    if kind == "str":
        return isinstance(value, str) and bool(value.strip())
    if kind == "followup":
        return value in ("none", "question", "all")
    if not isinstance(value, (int, float)):
        return False
    if kind == "num01":
        return 0 <= value <= 1
    if kind == "num1000":
        return 0 <= value <= 1000
    return True


def _settings(room: str, raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in raw.items():
        if key not in _SETTING_KINDS:
            logger.warning(f"voice config: [{room}] unknown setting {key!r}, dropped")
            continue
        if not _setting_ok(key, value):
            logger.warning(f"voice config: [{room}] setting {key}={value!r} is invalid, dropped")
            continue
        out[key] = value
    return out


def parse_cameras(payload: dict) -> list:
    """Turn the NVR JSON into rooms.

    ConfigError only when the payload SHAPE is unusable; one broken entry is
    skipped with a warning so the other rooms still sync (a single bad room
    must not mute the house).
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("cameras"), list):
        raise ConfigError("payload has no cameras list")
    out, seen = [], set()
    for raw in payload["cameras"]:
        if not isinstance(raw, dict):
            logger.warning("voice config: entry is not an object, skipped")
            continue
        name = str(raw.get("name") or "").strip()
        if not ROOM_RE.match(name):
            logger.warning(f"voice config: bad room name {name!r}, skipped")
            continue
        if name in seen:
            logger.warning(f"voice config: duplicate room {name!r}, skipped")
            continue
        camera_id = str(raw.get("camera_id") or "").strip()
        if not camera_id:
            logger.warning(f"voice config: [{name}] no camera_id, skipped")
            continue
        source = _url(raw.get("source_url"))
        play = _url(raw.get("play_audio_url"))
        if source is None or play is None:
            logger.warning(f"voice config: [{name}] bad url, skipped")
            continue
        seen.add(name)
        out.append(VoiceCamera(
            name=name,
            camera_id=camera_id,
            source_url=source,
            play_audio_url=play,
            play_audio_user=str(raw.get("play_audio_user") or ""),
            play_audio_password=str(raw.get("play_audio_password") or ""),
            nats_url=str(raw.get("nats_url") or ""),
            settings=_settings(name, raw.get("settings")),
        ))
    # A non-empty array where NOT ONE entry survived is indistinguishable
    # from "all rooms unticked" for the caller — and a contract drift
    # (renamed field, tightened name rule) must not take the whole house
    # down. Only a genuinely empty array is authoritative.
    if payload["cameras"] and not out:
        raise ConfigError("none of the camera entries are usable")
    return out


async def fetch_cameras(session, url: str, token: str, timeout: float = 10.0) -> list | None:
    """GET the NVR's voice camera list: [] on an empty answer, None on failure."""
    import aiohttp

    try:
        async with session.get(
            url,
            headers={"X-Integration-Token": token},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status != 200:
                logger.warning(f"voice config: NVR answered HTTP {resp.status}")
                return None
            data = await resp.json()
    except Exception as e:  # never into the caller
        logger.warning(f"voice config: NVR request failed: {e!r}")
        return None
    try:
        return parse_cameras(data)
    except ConfigError as e:
        logger.warning(f"voice config: {e}")
        return None
