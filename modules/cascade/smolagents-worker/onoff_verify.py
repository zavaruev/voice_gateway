"""ONE on/off verification rule, used by both L1 (jev-router) and L2.

The two services are separate images, so this file is deliberately identical in
both service directories; tests/test_hint_sync.py is what keeps them one rule.
Field case 27.11.2026 16:09 MSK: L2 called a working coffee maker a failure
because it read a cached state snapshot and never consulted the power sensor.
Do not add service-specific behaviour here.
"""

import re as _re

POWER_SENSOR_SUFFIX = "_power"
# Measured: 1074 W running vs 0 W stopped; the midpoint is not a judgement call.
POWER_ON_W = 5.0

# ONE read-back schedule for both services (unified 13.12.2026). The first
# read waits 0.8 s because HA writes state optimistically on turn_on/off and
# serves that write until the next poll — a sub-second read is our own
# request echoed back. The 3.5 s read exists because the measured coffee
# maker's power sensor moved at +2.93 s, after the 2.5 s read (27.11.2026):
# without it a working appliance is reported unproven. Callers break early
# once every entity is proved, so the last read costs nothing on the happy
# path.
ONOFF_READ_DELAYS = (0.8, 1.5, 2.5, 3.5)


def power_sensor_for(entity_id: str, states: list[dict]) -> str | None:
    """The power sensor paired with this switch, or None.

    HA's /api/states rows carry no device_id, so name pairing is the only
    instrument available. Deliberately conservative: a wrong pairing would mean
    believing a number about the wrong appliance.
    """
    if not entity_id.startswith("switch."):
        return None
    base = entity_id.split(".", 1)[1]
    want = "sensor." + base + POWER_SENSOR_SUFFIX
    for ent in states or []:
        if ent.get("entity_id") != want:
            continue
        attrs = ent.get("attributes") or {}
        if attrs.get("device_class") != "power":
            return None
        return want
    return None


def physics_agrees(ent: dict | None, target: str) -> bool | None:
    """Does the power sensor support `target`? None = no opinion (unproven)."""
    if not ent:
        return None
    raw = str(ent.get("state", "")).strip().lower()
    if raw in ("unknown", "unavailable", "none", ""):
        return None
    try:
        watts = float(raw)
    except ValueError:
        return None
    return watts >= POWER_ON_W if target == "on" else watts < POWER_ON_W


def judge_onoff_entity(entity_id: str, target: str, states: list[dict]) -> str:
    """One entity, one read: "reached" | "unproven" | "absent".

    The single verdict rule for both services (unified 13.12.2026; the
    router's measured semantics win). Only a power sensor can prove
    movement: it reports what the appliance draws, not what was asked.
    A sensorless entity is UNPROVEN whether its state shows the target
    (that may be HA's optimistic write echoed) or not (for these relays
    state is truthful but up to ~3 min late — measured 11.10.2026, the
    relay acted at +2:55/+2:56). "absent" means neither the entity nor
    its sensor is in this snapshot; callers decide what absence means
    (the router skips it, the worker's empty-read sweep calls it
    unproven).
    """
    rows = states or []
    sensor_id = power_sensor_for(entity_id, rows)
    if sensor_id:
        ent = next((s for s in rows if s.get("entity_id") == sensor_id), None)
        return "reached" if physics_agrees(ent, target) is True else "unproven"
    if any(s.get("entity_id") == entity_id for s in rows):
        return "unproven"
    return "absent"


_FACET_TOKENS = frozenset({
    "led", "indicator", "status", "network", "config", "child", "index",
    "reset",
})


def is_device_facet(entity_id: str, name: str = "") -> bool:
    """True for a device's auxiliary entity, False for the device itself.

    One facet rule for both services (13.12.2026 wave 4.4): previously the
    router used prefix + network_led/status_led substrings while the
    worker used a token set, so the same entity could be a facet for L1
    and a device for L2. Word-TOKEN match, not substring: the household
    lamp is «WLED» and a substring test would demote it for holding «led»
    inside its name. The network_led/status_led substrings stay because
    those compound names are facets by construction (the LED switch is
    not a prefix of the relay it belongs to).
    """
    text = f"{entity_id or ''} {name or ''}".lower()
    if "network_led" in text or "status_led" in text:
        return True
    toks = _re.split(r"[^a-z0-9]+", text)
    return any(t in _FACET_TOKENS for t in toks)


def ack_for_onoff(target: str) -> str:
    """The short confirmation L2 speaks only after a verified action."""
    return "Включаю." if target == "on" else "Выключаю."


# Deliberately NOT starting with any of ha_match.ERROR_PREFIXES: an unproven
# read is not a failed tool call, and the honesty veto must not turn it into a
# refusal of whatever the model says next.
UNPROVEN_ONOFF_TEXT = (
    "Подтверждение пока не пришло. Не называй устройство неисправным: "
    "скажи, что состояние ещё не подтвердилось."
)
