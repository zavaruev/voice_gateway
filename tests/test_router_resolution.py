"""jev-router unit tests: slot resolver + classifier regex fast-paths.

Runs offline on host python: only pure functions are exercised (no FastAPI,
no Ollama/Qdrant/HA network calls). modules/cascade/jev-router is put on sys.path
because the host has no fastapi — app.py is never imported here.
"""

import contextlib
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone

import pytest

_ROUTER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "jev-router")
)
sys.path.insert(0, _ROUTER)

import classifier as clf  # noqa: E402
from resolver import (  # noqa: E402
    device_hint_from,
    area_of,
    resolve_action,
    resolve_query,
    unresolved_hint,
    normalize_stt_verbs,
    strip_wake_words,
    knowledge_question,
    _datetime_phrase,
)
from ha_client import (  # noqa: E402
    MEDIA_PREFER,
    MEDIA_STATE_ANSWER,
    _area_phrase,
    confirm_delays,
    describe_entity,
    find_entity,
    find_media_targets,
    media_fingerprint,
    media_no_movement_answer,
    volume_unverifiable,
)


# --- find_entity: bilingual (RU stem -> latin entity registry) --------------

_STATES = [
    {"entity_id": "sensor.bedroom_thermometer_temperature", "state": "22.94",
     "attributes": {"friendly_name": "bedroom_thermometer Temperature",
                    "unit_of_measurement": "°C"}},
    {"entity_id": "number.bedroom_thermometer_temperature_calibration", "state": "0",
     "attributes": {"friendly_name": "bedroom_thermometer Temperature calibration"}},
    {"entity_id": "switch.kitchen_coffee_machine", "state": "on",
     "attributes": {"friendly_name": "kitchen coffee machine"}},
]


def test_find_entity_bilingual_hint_and_area():
    """RU 'температур'+'спальня' must find latin bedroom_thermometer sensor."""
    e = find_entity(_STATES, "температур", "спальня")
    assert e is not None
    assert e["entity_id"] == "sensor.bedroom_thermometer_temperature"


def test_find_entity_prefers_numeric_sensor_over_helpers():
    e = find_entity(_STATES, "температур", "спальня")
    assert e["entity_id"].startswith("sensor.")
    assert "calibration" not in e["entity_id"]


def test_find_entity_missing_device_is_none_not_area_fallback():
    """'чайник' doesn't exist: None (escalate) — never answer with the
    kitchen coffee machine just because the area matched."""
    assert find_entity(_STATES, "чайник", "кухня") is None


def test_describe_entity_ru():
    s = describe_entity(_STATES[0], "спальня")
    # latin friendly_name + known area -> «В спальне: 22,9 градусов»
    assert "В спальне" in s and "22,9" in s and "градусов" in s


def test_area_phrase_prepositions():
    from ha_client import _area_phrase

    assert _area_phrase("кухня") == "На кухне"
    assert _area_phrase("спальня") == "В спальне"
    assert _area_phrase("гостиная") == "В гостиной"
    assert _area_phrase("коридор") == "На коридоре"
    assert _area_phrase("ванная") == "В ванной"
    assert _area_phrase("прихожая") == "В прихожей"  # ж+я -> ей, не «ой»


def test_area_phrase_en_display_names():
    """The resolver now sends registry display names («Living Room»)."""
    from ha_client import _area_phrase

    assert _area_phrase("Living Room") == "В гостиной"
    assert _area_phrase("Kitchen") == "На кухне"
    assert _area_phrase("Corridor") == "На коридоре"


# --- find_action_targets: on/off entity resolution (field E2E: living room) --

_ACTION_STATES = [
    {"entity_id": "switch.living_room_light_swith_relay", "state": "on",
     "attributes": {"friendly_name": "living_room_light_swith Relay"}},
    {"entity_id": "switch.living_room_light_swith_network_led_switch",
     "state": "off",
     "attributes": {"friendly_name": "living_room_light_swith Network led switch"}},
    {"entity_id": "light.wled_living_room", "state": "unavailable",
     "attributes": {"friendly_name": "WLED_living_room"}},
    {"entity_id": "switch.livingroom_camera_recordings", "state": "on",
     "attributes": {"friendly_name": "Livingroom camera Recordings"}},
]
_ACTION_AREA_MAP = {e["entity_id"]: "Living Room" for e in _ACTION_STATES}


def test_action_targets_ru_hint_latin_registry():
    """«свет» must reach the switch relay, skip unavailable lights and the
    camera switches (they live in the same area)."""
    from ha_client import find_action_targets

    got = find_action_targets(_ACTION_STATES, _ACTION_AREA_MAP, "свет", "Living Room")
    ids = {e["entity_id"] for e in got}
    assert "switch.living_room_light_swith_relay" in ids
    assert "switch.living_room_light_swith_network_led_switch" in ids
    assert "light.wled_living_room" not in ids          # unavailable
    assert "switch.livingroom_camera_recordings" not in ids  # not a light


def test_action_targets_area_binding_and_fallback():
    from ha_client import find_action_targets

    # Area is binding: same hint, other room -> nothing.
    assert find_action_targets(
        _ACTION_STATES, _ACTION_AREA_MAP, "свет", "Kitchen"
    ) == []
    # Empty registry map -> latin name-substring fallback still works.
    got = find_action_targets(_ACTION_STATES, {}, "свет", "living room")
    assert any(e["entity_id"].endswith("_relay") for e in got)


# --- resolve_action: happy paths -------------------------------------------


def test_turn_on_light_with_explicit_area():
    r = resolve_action("включи свет на кухне", "device")
    assert r is not None
    assert r.tool == "intent__HassTurnOn"
    assert r.args == {"domain": ["light"], "area": "Kitchen"}


def test_turn_off_uses_stream_default_area():
    r = resolve_action("выключи свет", "corridor")
    assert r is not None
    assert r.tool == "intent__HassTurnOff"
    assert r.args["area"] == "Corridor"


def test_turn_off_carries_spoken_hint_and_registry_area():
    """E2E regression: «гостиная» -> INVALID_AREA. The resolver must send the
    registry display name and keep the spoken word for entity lookup."""
    r = resolve_action("выключи свет в гостиной", "device")
    assert r is not None
    assert r.args["area"] == "Living Room"
    assert r.hint == "свет"


def test_stt_typo_coffemaker_resolves():
    """E2E regression: STT heard «кафеварку» (dropped «о») and the command
    fell through to L2, where the model invented a success."""
    r = resolve_action("Включи кафеварку.", "device")
    assert r is not None
    assert r.tool == "intent__HassTurnOn"
    assert r.args == {"domain": ["switch"], "name": "кофеварка"}
    assert r.hint == "кофеварка"


def test_dedupe_device_facets():
    """switch.coffemaker_child_lock must not ride along with the device root."""
    from ha_client import dedupe_device_facets

    ts = [
        {"entity_id": "switch.coffemaker_child_lock"},
        {"entity_id": "switch.coffemaker"},
        {"entity_id": "switch.living_room_light_swith_relay"},
        {"entity_id": "switch.living_room_light_swith_network_led_switch"},
    ]
    ids = {t["entity_id"] for t in dedupe_device_facets(ts)}
    assert ids == {
        "switch.coffemaker",
        "switch.living_room_light_swith_relay",
    }, (
        "the status LED is the device's own indicator and not the lamp the user "
        "asked for — it is a switch, so it passed every on/off filter and was "
        "called as if it were the light"
    )


def test_brightness_with_percent():
    r = resolve_action("сделай свет ярче на 50%", "device")
    assert r is not None
    assert r.tool == "light__HassLightSet"
    assert r.args["brightness"] == 50


class _LightSetHA:
    """HA stub for the blind light-set path: call_tool claims the WLED strip,
    get_states serves whatever brightness the test sets."""

    def __init__(self, brightness, state="on"):
        self.brightness = brightness
        self.state = state
        self.calls = []

    async def get_states(self, force=False):
        attrs = {"friendly_name": "wled"}
        if self.brightness is not None:
            attrs["brightness"] = self.brightness
        return [
            {"entity_id": "light.wled_living_room", "state": self.state,
             "attributes": attrs},
        ]

    async def get_entity_areas(self):
        return {"light.wled_living_room": "Living Room"}

    async def call_tool(self, name, args, rpc_id=1):
        self.calls.append((name, args))
        return {
            "ok": True,
            "result": {"response_type": "action_done"},
            "claimed": [{"type": "entity", "id": "light.wled_living_room"}],
        }


@pytest.mark.asyncio
async def test_light_set_brightness_mismatch_is_not_spoken_as_done(monkeypatch):
    """W1.7 (13.12.2026): the blind path spoke «Яркость 80 процентов» on
    HA's claim alone. The strip stayed at 50% — read-back must refuse."""
    mod = _router_app()
    ha = _LightSetHA(brightness=128)  # 50%, whatever was asked
    mod.ha = ha
    monkeypatch.setattr(mod.asyncio, "sleep", _no_sleep)
    call = resolve_action("сделай свет ярче на 80%", "livingroom")
    assert call is not None and call.args.get("brightness") == 80
    sentence, err = await mod._execute_action(call, "сделай свет ярче на 80%", "livingroom")
    assert sentence is None, f"mismatch was spoken as success: {sentence!r}"
    assert err is not None and "unverified_side_effect" in err.get("error", "")


@pytest.mark.asyncio
async def test_light_set_brightness_match_is_spoken(monkeypatch):
    mod = _router_app()
    ha = _LightSetHA(brightness=204)  # 80% of 255
    mod.ha = ha
    monkeypatch.setattr(mod.asyncio, "sleep", _no_sleep)
    call = resolve_action("сделай свет ярче на 80%", "livingroom")
    sentence, err = await mod._execute_action(call, "сделай свет ярче на 80%", "livingroom")
    assert err is None, f"verified light-set refused: {err!r}"
    assert sentence == "Яркость 80 процентов"


def test_color_set():
    r = resolve_action("покрась свет в красный", "device")
    assert r is not None
    assert r.args["color"] == "red"


def test_vacuum_start_and_dock():
    r1 = resolve_action("запусти пылесос", "device")
    r2 = resolve_action("верни пылесос на зарядку", "device")
    assert r1 is not None and r1.tool == "vacuum__HassVacuumStart"
    assert r2 is not None and r2.tool == "vacuum__HassVacuumReturnToBase"


def test_vacuum_clean_with_named_room_uses_clean_area():
    """Field regression 25.09.2026: «уберется на кухне» went to HassVacuumStart
    whose area slot filters by the vacuum's LOCATION (robot unassigned in HA ->
    MatchFailedReason.AREA, robot never started). A room named in the utterance
    is the cleaning target -> HassVacuumCleanArea."""
    r = resolve_action("запусти пылесос на кухне", "device")
    assert r is not None
    assert r.tool == "vacuum__HassVacuumCleanArea"
    assert r.args == {"area": "Kitchen"}


def test_vacuum_clean_stream_default_area_keeps_start():
    """The stream's default area is a speaker-location hint, not a cleaning
    target — it must not silently switch a plain Start into CleanArea."""
    r = resolve_action("запусти пылесос", "kitchen")
    assert r is not None
    assert r.tool == "vacuum__HassVacuumStart"
    assert r.args == {"domain": ["vacuum"], "area": "Kitchen"}


def test_cancel_timers():
    r = resolve_action("выключи таймеры", "device")
    assert r is not None
    assert r.tool == "intent__HassCancelAllTimers"


def test_broadcast_extracts_message():
    r = resolve_action("скажи всем обед готов", "device")
    assert r is not None
    assert r.tool == "assist_satellite__HassBroadcast"
    assert r.args["message"] == "обед готов"


# --- resolve_action: escalation cases (None = escalate to L2) ---------------


def test_negated_command_escalates():
    """'не включи свет' must never map to HassTurnOn (wrong side-effect)."""
    assert resolve_action("не включи свет", "device") is None
    assert resolve_action("только не выключи таймеры", "device") is None


def test_ambiguous_bare_verb_escalates():
    assert resolve_action("включи", "device") is None


def test_direction_without_value_escalates():
    # 'сделай ярче' has no % — current brightness unknown offline.
    assert resolve_action("сделай свет ярче", "device") is None


def test_query_text_is_not_an_action():
    assert resolve_action("который час", "device") is None


# --- resolve_query ----------------------------------------------------------


def test_time_query():
    q = resolve_query("который час", "device")
    assert q is not None and q.kind == "datetime"


# --- _datetime_phrase: every numeral agrees with its noun --------------------
# Measured 13.11.2026 on the kitchen turn of 07:30 UTC (silero log): the
# phrase used to travel as DIGITS and num2ru read every one cardinally with
# NO noun — «Сейчас 10:30.» became «Сейчас десять тридцать», «13 ноября
# 2026» became «тринадцать… две тысячи двадцать шесть». The user asked for
# all numerals in the time answer to agree with their nouns, so the words
# are built in resolver and these tests pin the agreement.


def _dt_payload(day, month, year, h, m, weekday="Friday"):
    return {
        "date": f"{year:04d}-{month:02d}-{day:02d}",
        "time": f"{h:02d}:{m:02d}:46",
        "timezone": "MSK",
        "weekday": weekday,
    }


def test_datetime_phrase_spelled_in_words():
    # The exact live payload of the 07:30 kitchen turn (silero num2ru lines
    # measured against it): the phrase must contain no digit at all.
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 10, 30))
    assert s == (
        "Сегодня пятница, тринадцатое ноября две тысячи двадцать шестого "
        "года. Сейчас десять часов тридцать минут."
    )
    assert not any(ch.isdigit() for ch in s)


def test_datetime_phrase_day_ordinals():
    # The day is read as a neuter ordinal agreeing with the implied «число».
    assert "первое ноября" in _datetime_phrase(_dt_payload(1, 11, 2026, 10, 0))
    assert "второе ноября" in _datetime_phrase(_dt_payload(2, 11, 2026, 10, 0))
    assert "третье ноября" in _datetime_phrase(_dt_payload(3, 11, 2026, 10, 0))
    assert "тринадцатое ноября" in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 0))
    assert "двадцатое ноября" in _datetime_phrase(_dt_payload(20, 11, 2026, 10, 0))
    assert "двадцать первое ноября" in _datetime_phrase(_dt_payload(21, 11, 2026, 10, 0))
    assert "тридцать первое декабря" in _datetime_phrase(_dt_payload(31, 12, 2026, 10, 0))


def test_datetime_phrase_years():
    # A year is an ordinal with «года»: genitive masculine.
    assert "две тысячи двадцать шестого года" in _datetime_phrase(
        _dt_payload(13, 11, 2026, 10, 0)
    )
    assert "две тысячи двадцатого года" in _datetime_phrase(
        _dt_payload(13, 11, 2020, 10, 0)
    )
    assert "две тысячи первого года" in _datetime_phrase(
        _dt_payload(13, 11, 2001, 10, 0)
    )
    # 2000 has no remainder — its own compound word, not «двухтысячного…»
    assert "двухтысячного года" in _datetime_phrase(_dt_payload(13, 11, 2000, 10, 0))


def test_datetime_phrase_hour_noun_agreement():
    # one hour / two-four hours / five..twenty hours, with the 11-14
    # exception («одиннадцать часов», not «часа»).
    assert "Сейчас один час." in _datetime_phrase(_dt_payload(13, 11, 2026, 1, 0))
    assert "Сейчас два часа." in _datetime_phrase(_dt_payload(13, 11, 2026, 2, 0))
    assert "Сейчас четыре часа." in _datetime_phrase(_dt_payload(13, 11, 2026, 4, 0))
    assert "Сейчас пять часов." in _datetime_phrase(_dt_payload(13, 11, 2026, 5, 0))
    assert "Сейчас двенадцать часов." in _datetime_phrase(_dt_payload(13, 11, 2026, 12, 0))
    assert "Сейчас одиннадцать часов." in _datetime_phrase(_dt_payload(13, 11, 2026, 11, 0))
    assert "Сейчас двадцать один час." in _datetime_phrase(_dt_payload(13, 11, 2026, 21, 0))
    assert "Сейчас двадцать два часа." in _datetime_phrase(_dt_payload(13, 11, 2026, 22, 0))
    # h=0 keeps the 24h reading — every numeral still has its noun.
    assert "Сейчас ноль часов." in _datetime_phrase(_dt_payload(13, 11, 2026, 0, 0))


def test_datetime_phrase_minute_noun_agreement():
    # «минута»/«минуты»/«минут» with the feminine cardinals «одна»/«две» and the
    # 11-14 exception («двенадцать минут»).
    assert "десять часов одна минута." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 1))
    assert "десять часов две минуты." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 2))
    assert "десять часов четыре минуты." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 4))
    assert "десять часов двенадцать минут." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 12))
    assert "десять часов одиннадцать минут." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 11))
    assert "десять часов двадцать одна минута." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 21))
    assert "десять часов двадцать две минуты." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 22))
    assert "десять часов тридцать минут." in _datetime_phrase(_dt_payload(13, 11, 2026, 10, 30))
    # m=0 is dropped, not spoken as «ноль минут».
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 10, 0))
    assert s.endswith("Сейчас десять часов.") and "минут" not in s


def test_datetime_phrase_without_weekday():
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 10, 0, weekday=""))
    assert s.startswith("Сегодня тринадцатое ноября")
    assert "," not in s.split(".")[0]  # no dangling comma before the date


def test_datetime_phrase_plain_string_passthrough():
    assert _datetime_phrase("все хорошо") == "все хорошо"
    assert _datetime_phrase("   ") is None


def test_datetime_phrase_malformed_payloads():
    assert _datetime_phrase(None) is None
    assert _datetime_phrase(42) is None
    assert _datetime_phrase({}) is None
    # A bad date alone still leaves the time.
    s = _datetime_phrase({"date": "not-a-date", "time": "10:30:00"})
    assert s == "Сейчас десять часов тридцать минут."


def test_datetime_phrase_malformed_time_keeps_digit_form():
    # A working clock must still answer — the malformed branch falls back to
    # the digit form rather than escalating a working turn. (An out-of-range
    # but numeric time still parses and is spoken in words; HA's own clock
    # never produces either, so no range guard is added.)
    s2 = _datetime_phrase({"date": "2026-11-13", "time": "ab:cd", "weekday": "Friday"})
    assert s2 == (
        "Сегодня пятница, тринадцатое ноября две тысячи двадцать шестого "
        "года. Сейчас ab:cd."
    )
    # and the empty-time case stays silent about the clock entirely
    s3 = _datetime_phrase({"date": "2026-11-13", "weekday": "Friday"})
    assert s3 == "Сегодня пятница, тринадцатое ноября две тысячи двадцать шестого года."


def test_temperature_query_carries_area_and_hint():
    q = resolve_query("сколько градусов в спальне", "device")
    assert q is not None and q.kind == "state"
    assert q.args["area"] == "Bedroom"
    assert "температур" in q.entity_hint


def test_state_query_onoff_with_stream_default():
    q = resolve_query("включён ли чайник", "kitchen")
    assert q is not None and q.kind == "state"
    assert q.args["name"] == "чайник"
    assert q.args["area"] == "Kitchen"


def test_media_state_query_defaults_to_domain():
    q = resolve_query("что сейчас играет", "device")
    assert q is not None and q.kind == "state"
    assert q.args == {"domain": ["media_player"]}


def test_unrecognized_query_escalates():
    assert resolve_query("привет", "device") is None


# --- classifier regex fast-paths (offline, no embeddings) -------------------


def test_action_fast_path_regexes():
    assert clf.RE_ACTION.match("включи свет на кухне")
    assert clf.RE_ACTION.match("пожалуйста, выключи свет")
    assert clf.RE_ACTION_MID.search("а ну выключи свет")
    # Negation is not an action start — resolver guard is the second line:
    assert not clf.RE_ACTION.match("не включи свет")


def test_query_fast_path_regexes():
    assert clf.RE_QUERY.match("сколько градусов в спальне")
    assert clf.RE_QUERY.match("какая температура на кухне")
    assert clf.RE_QUERY.match("горит ли свет на кухне")
    assert not clf.RE_QUERY.match("расскажи анекдот")


def test_no_tool_regex():
    assert clf.RE_NO_TOOL.search("убавь громкость")
    assert clf.RE_NO_TOOL.search("напомни через 5 минут")
    assert not clf.RE_NO_TOOL.search("выключи свет")


def test_confidence_calibration():
    import pytest

    assert clf.confidence_from_score(0.50) == 0.0
    assert clf.confidence_from_score(0.84) == pytest.approx(0.85)
    assert clf.confidence_from_score(0.90) >= 1.0
    assert clf.confidence_from_score(0.30) == 0.0  # clipped


def test_routes_cover_manifest_five():
    assert set(clf.ROUTES) == {
        "easy_action", "easy_query", "complex_logic", "expert", "general_qa"
    }


# --- warm-up: the 22 s charged to the first command (05.10.2026) --------------
#
# Ollama and Qdrant are containers on the same host, started in PARALLEL with
# this router, so at boot they are normally not listening yet. Both restarts on
# 05.10.2026 logged `Cannot connect to host 192.168.22.102:11434`, the warm-up
# gave up, and the first voice command then took 22.35 s — from 14:52:57.7 to
# 14:53:20.8, with `classifier warmed` logged from inside that request. Two
# separate faults, both pinned here: give up too early, and let a user request
# pay for the retry.


class _FlakyEmbedder:
    """Fails the first `fail_times` calls, then embeds trivially."""

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("Cannot connect to host 192.168.22.102:11434")
        import numpy as np

        return np.ones((len(texts), 4), dtype=np.float32) / 2.0

    async def close(self):
        return None


@contextlib.contextmanager
def _fast_schedule():
    """Shrink the retry schedule so the tests do not sleep for minutes.

    The real schedule is asserted separately — this only makes the failure paths
    runnable.
    """
    old = (clf._WARMUP_ATTEMPTS, clf._WARMUP_BACKOFF_S, clf._WARMUP_MAX_S)
    clf._WARMUP_ATTEMPTS, clf._WARMUP_BACKOFF_S, clf._WARMUP_MAX_S = 6, 0.0, 0.0
    try:
        yield
    finally:
        (clf._WARMUP_ATTEMPTS,
         clf._WARMUP_BACKOFF_S,
         clf._WARMUP_MAX_S) = old


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_the_warmup_schedule_outlasts_a_container_boot():
    """The whole point of the retry schedule, asserted without running it.

    Before the fix there were two attempts with no delay between them, so both
    hit a socket that had not opened yet. Anything that cannot wait out a
    parallel container start will bring the 22 s first-command cost back.
    """
    total = 0.0
    for attempt in range(1, clf._WARMUP_ATTEMPTS):
        total += min(clf._WARMUP_BACKOFF_S * attempt, clf._WARMUP_MAX_S)
    assert clf._WARMUP_ATTEMPTS >= 5, "too few attempts to survive a slow boot"
    assert total >= 60.0, (
        f"warm-up only waits {total:.0f}s in total — Ollama needs longer"
    )


def test_warmup_retries_a_dependency_that_is_not_up_yet():
    """Two microsecond-apart attempts both hit a socket that had not opened.
    The schedule must outlast a container boot, not just a blip."""
    with _fast_schedule():
        c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=3))
        assert _run(c.warmup()) is True, "gave up while Ollama was still starting"
    assert c.warmed is True


def _warm_classifier_top(route):
    """A warmed classifier whose cosine always picks `route`."""
    import numpy as np

    c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=0))
    c.warmed = True
    c._route_of_row = list(clf.ROUTES)
    matrix = np.zeros((len(c._route_of_row), 4), dtype=np.float32)
    matrix[c._route_of_row.index(route)] = [10.0, 10.0, 10.0, 10.0]
    c._matrix = matrix
    return c


@pytest.mark.asyncio
async def test_a_reminder_request_is_never_an_easy_action():
    """W1.5 (13.12.2026): «напомни выключить свет через 5 минут» scored
    easy_action by cosine while RE_NO_TOOL matched — the classifier returned
    the easy route WITH an escalation reason, and app._handle executes
    easy_action without checking the reason, so the light went off NOW."""
    c = _warm_classifier_top("easy_action")
    decision = await c.classify("напомни выключить свет через 5 минут")
    assert decision.route == "complex_logic", (
        f"a reminder request was routed {decision.route} "
        f"(reason={decision.reason!r}) — that is an immediate execution"
    )
    assert decision.reason == "no_mcp_tool_for_request"

    control = await c.classify("включи свет")
    assert control.route == "easy_action", (
        f"an ordinary command stopped being easy_action: {control}"
    )


def test_warmup_gives_up_eventually_and_stays_cold():
    with _fast_schedule():
        c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=99))
        assert _run(c.warmup()) is False
    assert c.warmed is False


def test_a_cold_classify_answers_at_once_and_warms_in_the_background():
    """The regression that cost 22 s: `classify()` used to `await self.warmup()`.

    Nothing in the answer needs the matrix — `_regex_action` is the deterministic
    path — so classify must return an easy_action decision immediately and leave
    the warm-up running behind it.
    """
    import asyncio
    import time

    async def scenario():
        c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=1))
        c._matrix = None  # force the cold branch
        started = time.monotonic()
        decision = await c.classify("включи свет")
        elapsed = time.monotonic() - started
        # The warm-up must be in flight, not awaited to completion.
        await asyncio.sleep(0)
        warming = c._warming or c._warming_task is not None
        c._warming_task.cancel()
        return decision, elapsed, warming

    with _fast_schedule():
        decision, elapsed, warming = _run(scenario())

    assert decision.route == "easy_action", (
        "a cold classifier must still answer a plain action"
    )
    assert decision.reason == "", "cold-but-served must not look like a failure"
    assert elapsed < 1.0, f"classify() waited {elapsed:.2f}s on the warm-up"
    assert warming, "warm-up was not left running in the background"


def test_embed_failure_serves_a_time_question_without_l2():
    """22.11.2026 17:23 and 17:37, livingroom: a broken embedder routed
    «А сколько сейчас времени?» / «Сколько времени?» to complex_logic, so
    the gateway spoke «Секунду, занимаюсь…» and L2 took ~10 s. The resolver
    answers both instantly; the embedder must not get a veto over that.
    """
    import numpy as np

    c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=1))
    c.warmed = True
    c._matrix = np.zeros((1, 4), dtype=np.float32)  # embed() fails before it is read
    for text in ("Сколько времени?", "А сколько сейчас времени?"):
        d = _run(c.classify(text))
        assert d.route == "easy_query", (text, d.route, d.reason)
        assert d.reason == "", (text, d.reason)


def test_cold_classifier_serves_a_time_question():
    """Same guarantee on the cold branch: a time question still gets an
    immediate deterministic answer while the warm-up runs behind it."""
    import asyncio

    async def scenario():
        c = clf.Classifier(embedder=_FlakyEmbedder(fail_times=1))
        c._matrix = None
        d = await c.classify("Сколько времени?")
        if c._warming_task:
            c._warming_task.cancel()
        return d

    with _fast_schedule():
        d = _run(scenario())
    assert d.route == "easy_query" and d.reason == ""


def test_only_one_warmup_runs_at_a_time():
    """Startup and a cold first request must not embed the same 60 utterances
    concurrently against one Ollama."""

    import asyncio

    class _Slow:
        def __init__(self):
            self.max_concurrent = 0
            self.in_flight = 0

        async def embed(self, texts):
            self.in_flight += 1
            self.max_concurrent = max(self.max_concurrent, self.in_flight)
            await asyncio.sleep(0.05)
            self.in_flight -= 1
            raise RuntimeError("nope")

        async def close(self):
            return None

    async def scenario():
        emb = _Slow()
        c = clf.Classifier(embedder=emb)
        await asyncio.gather(c.warmup(), c.warmup(), c.warmup())
        return emb

    with _fast_schedule():
        emb = _run(scenario())
    assert emb.max_concurrent == 1, (
        f"{emb.max_concurrent} concurrent embed batches against one Ollama"
    )


# --- chat sanitizer: markdown must never reach TTS (E2E-verified leaks) -----


def test_speakable_strips_markdown_and_list_markers():
    import chat_proxy

    s = chat_proxy._speakable("### 1. * **Кабель провайдера:** Проверь плотность.")
    assert "#" not in s and "*" not in s
    assert s.startswith("1. Кабель") or s.startswith("Кабель")


def test_speakable_strips_latex_arrows():
    import chat_proxy

    s = chat_proxy._speakable("Красный $\\rightarrow$ нет сигнала от провайдера.")
    assert "$" not in s and "\\rightarrow" not in s
    assert "нет сигнала" in s


def test_fragment_without_letters_is_dropped():
    import chat_proxy

    assert not chat_proxy._has_letters("168.")
    assert not chat_proxy._has_letters("### 2.")
    assert chat_proxy._has_letters("192.168.0.1 или веб-интерфейс")


# --- escalation hint: a corrupted device word becomes a suggestion for L2 ---
# Field case 28.09.2026: «Выключи кашеварку» escalated with NO context, L2
# guessed a name, HA answered MatchFailedError and the turn was lost. The
# hint is a suggestion only — resolve_action must stay conservative.


def test_hint_names_the_stt_corrupted_device():
    hint = unresolved_hint("Выключи кашеварку.")
    assert "кашеварку" in hint and "кофеварка" in hint
    # Conditional wording: a wrong guess must cost one wasted L2 call, not a
    # wrong side effect.
    assert "Если это оно" in hint


def test_hint_silent_for_pronoun():
    """«её» has no device to guess — the dialogue history resolves it."""
    assert unresolved_hint("Выключи её.") == ""


def test_hint_silent_for_known_device():
    """The dictionary knows the word: the fast path failed elsewhere."""
    assert unresolved_hint("Выключи кофеварку.") == ""
    assert unresolved_hint("Выключи чайник.") == ""


def test_hint_silent_for_negation():
    """«не выключи …» must never be nudged toward the refused action."""
    assert unresolved_hint("Не выключи кашеварку.") == ""


def test_hint_silent_without_command_verb():
    """A state or question gets no push to act («кашеварка горит»)."""
    assert unresolved_hint("кашеварка горит") == ""


def test_hint_silent_below_threshold():
    """An unknown device with no near match -> no suggestion at all: a wrong
    name ("посудомойку" ~ "подсветка" = 0.44) is worse than none."""
    assert unresolved_hint("Выключи посудомойку.") == ""


def test_hint_never_makes_the_resolver_act():
    """The hint rides along with the escalation, it does not resolve."""
    assert resolve_action("Выключи кашеварку.", "kitchen") is None


# --- status question about a NAMED device (field case 29.09.2026) -----------
# «Что там с нашим пылесосом?» resolved to None, escalated to L2 and the free
# model dictated «сейчас работает, заряда 45 %» while HA reports `docked`.
# The THING dictionary already knows the noun — the answer is one state read.


def test_device_status_query_resolves_to_state():
    q = resolve_query("Что там с нашим пылесосом?", "device")
    assert q is not None and q.kind == "state"
    assert q.args["domain"] == ["vacuum"]
    # RU stem, not the domain: _HINT_LAT expands it to vacuum/roborock/robot
    # and describe_entity() speaks it instead of «Roborock Robot».
    assert q.entity_hint == "пылесос"
    assert q.args["label"] == "пылесос"


def test_device_status_query_short_forms():
    for text in ("что с чайником", "чего с роботом?", "а как пылесос?"):
        q = resolve_query(text, "device")
        assert q is not None and q.kind == "state", text


def test_device_status_query_tolerates_fillers():
    """«Что у нас с роботом?» (29.09.2026, 14:17) — the filler «у нас» was
    not part of the phrasing, resolve_query returned None and the turn went
    to L2, where the free model invented both the state («убирает в
    гостиной») and the battery («шестьдесят пять процентов»). The branch
    only opens on a THING match, so fillers cost nothing elsewhere."""
    for text in ("что у нас с роботом?", "что у нас с пылесосом?",
                 "что вообще с чайником?", "что у нас с роботом на кухне?"):
        q = resolve_query(text, "device")
        assert q is not None and q.kind == "state", text
    q = resolve_query("что у нас с роботом?", "device")
    assert q.args["domain"] == ["vacuum"]
    assert q.args["label"] == "робот"
    assert q.entity_hint == "робот"


def test_device_status_query_keeps_a_named_room():
    q = resolve_query("что там с пылесосом на кухне", "device")
    assert q is not None and q.args["area"] == "Kitchen"


def test_status_question_without_a_device_still_escalates():
    """No THING match -> nothing to read: «как дела?» must not become a
    state query, and the bare greeting stays an escalation."""
    assert resolve_query("привет", "device") is None
    assert resolve_query("как дела?", "device") is None
    assert resolve_query("что нового в мире?", "device") is None


def test_status_question_does_not_shadow_the_earlier_families():
    """Temperature/humidity/battery are decided BEFORE the status rung —
    «что там с температурой?» is a sensor read with a sensor hint."""
    q = resolve_query("что там с температурой в спальне", "device")
    assert q is not None and q.kind == "state"
    assert "температур" in q.entity_hint
    assert q.args.get("label") is None  # sensor stems are never spoken labels


def test_classifier_routes_the_field_phrase_as_easy_query():
    """L1 must even see the question: route=easy_query conf=0.90 was logged
    for exactly this text on 29.09.2026 — and for the 14:17 one too, where
    the resolver (not the classifier) was the part that gave up."""
    assert clf.RE_QUERY.match("что там с нашим пылесосом?")
    assert clf.RE_QUERY.match("что у нас с роботом?")


# --- find_entity domain preference / describe_entity vacuum wording ----------


_VAC_STATES = [
    {"entity_id": "update.vacuum_card_update", "state": "off",
     "attributes": {"friendly_name": "Vacuum Card Update"}},
    {"entity_id": "vacuum.valetudo_zealouseverlastinggaur", "state": "docked",
     "attributes": {"friendly_name": "Roborock Robot"}},
]


def test_find_entity_prefers_the_real_domain():
    """`update.vacuum_card_update` sorts before `vacuum.…` and matches the
    same hint — without a preference the model would read the card helper."""
    e = find_entity(_VAC_STATES, "пылесос", None, domain=["vacuum"])
    assert e is not None and e["entity_id"].startswith("vacuum.")


def test_domain_preference_is_a_preference_not_a_filter():
    """The household lamp is a `switch.*` while the resolver asks for
    domain ['light'] — a filter would answer "device not found"."""
    e = find_entity(_STATES, "кофемашин", None, domain=["light"])
    assert e is not None and e["entity_id"] == "switch.kitchen_coffee_machine"


def test_domain_beats_a_numeric_sensor_with_the_same_hint():
    """Live check 29.09.2026: the router answered «Пылесос: 8» —
    sensor.…_map_segments contains "valetudo" (hint match) AND is a numeric
    sensor, so it outranked the vacuum itself."""
    states = _VAC_STATES + [
        {"entity_id": "sensor.valetudo_zealouseverlastinggaur_map_segments",
         "state": "8",
         "attributes": {"friendly_name": "Roborock Map segments"}},
    ]
    e = find_entity(states, "пылесос", None, domain=["vacuum"])
    assert e is not None and e["entity_id"].startswith("vacuum.")
    assert describe_entity(e, None, label="пылесос") == "Пылесос: на базе"
    # Without a domain the numeric-sensor rule is unchanged — that is exactly
    # what the domain argument is for.
    assert find_entity(states, "пылесос", None)["entity_id"].startswith("sensor.")


def test_describe_vacuum_status_is_spoken_russian():
    vac = _VAC_STATES[1]
    # Without a label the latin friendly name is read out as-is...
    assert describe_entity(vac, None) == "Roborock Robot: на базе"
    # ...with the resolver's RU device word it says what the user asked about.
    assert describe_entity(vac, None, label="пылесос") == "Пылесос: на базе"


def test_describe_label_never_beats_a_russian_name():
    e = {"entity_id": "switch.kettle", "state": "on",
         "attributes": {"friendly_name": "Чайник кухня"}}
    assert describe_entity(e, None, label="чайник").startswith("Чайник кухня")


# --- The battery metric keeps the DEVICE it belongs to -----------------------
# Field case 29.09.2026 (two episodes): the RE_BATT branch dropped the device
# word entirely, so «Сколько заряда у робота?» searched the registry for
# «заряд» globally and answered with the FIRST battery in it — the phone
# («SM-A546E Battery level: 33 процентов») for a question about the robot.

_BAT_STATES = [
    {"entity_id": "sensor.sm_a546e_battery_level", "state": "33",
     "attributes": {"friendly_name": "SM-A546E Battery level",
                    "unit_of_measurement": "%"}},
    {"entity_id": "sensor.valetudo_x_battery_level", "state": "97",
     "attributes": {"friendly_name": "Roborock Battery level",
                    "unit_of_measurement": "%"}},
    {"entity_id": "vacuum.valetudo_x", "state": "docked",
     "attributes": {"friendly_name": "Roborock Robot"}},
]


def test_battery_query_carries_device_label_and_missing_sentence():
    q = resolve_query("Сколько заряда у робота?", "device")
    assert q is not None and q.kind == "state"
    assert q.entity_hint == "заряд"
    assert q.args["device"] == "робот"
    assert q.args["label"] == "робот"
    # Spoken when the named device has no such reading at all («заряд
    # чайника») — the generic «не нашла такого устройства» would deny a
    # device that sits right there in the registry.
    assert "заряде" in q.args["missing"]


@pytest.mark.asyncio
async def test_a_verbless_command_gets_a_short_clarification_not_l2(monkeypatch):
    """12:17 MSK: Whisper turned «включи свет» into «и свет». The resolver had
    no verb, so the turn went to L2 for 20-120 s and never acted. Ask for the
    missing word immediately instead; never guess the direction.
    """
    mod = _router_app()

    async def _classify(*a, **k):
        return type("D", (), {"route": "complex_logic", "confidence": 0.9,
                              "reason": "low_confidence"})()

    async def _must_not_run(*a, **k):
        raise AssertionError("L2 must not be called when the verb is missing")
        yield  # make it an async generator, like the real _run_worker

    monkeypatch.setattr(mod.classifier, "classify", _classify)
    monkeypatch.setattr(mod, "_run_worker", _must_not_run)

    async def _drive():
        return [
            json.loads(c.removeprefix("data: "))
            async for c in mod._handle(mod.RouteRequest(
                text="и свет", session_id="probe", stream_name="livingroom"
            ))
        ]

    events = await _drive()
    sentences = [e["text"] for e in events if e.get("type") == "sentence"]
    assert sentences == ["Не расслышала действие. Повторите команду, пожалуйста."]
    assert any(e.get("route") == "complex_logic" for e in events)


@pytest.mark.asyncio
async def test_the_dobbi_persona_answers_a_missing_verb_in_the_masculine(monkeypatch):
    """25.11.2026 10:39: the male-voiced Добби said «Не расслышала действие».
    The clarification is gateway-written, so the persona is the only place that
    can make the grammar agree with the voice. The normal assistant keeps its
    feminine wording; only the second address changes."""
    mod = _router_app()

    async def _classify(*a, **k):
        return type("D", (), {"route": "complex_logic", "confidence": 0.9,
                              "reason": "low_confidence"})()

    async def _must_not_run(*a, **k):
        raise AssertionError("L2 must not be called when the verb is missing")
        yield

    monkeypatch.setattr(mod.classifier, "classify", _classify)
    monkeypatch.setattr(mod, "_run_worker", _must_not_run)

    events = [
        json.loads(c.removeprefix("data: "))
        async for c in mod._handle(mod.RouteRequest(
            text="и свет", session_id="probe", stream_name="livingroom",
            persona="dobbi",
        ))
    ]
    sentences = [e["text"] for e in events if e.get("type") == "sentence"]
    # _handle stays neutral; dobbi_style is applied once at route_ep so there
    # is a single copy of the character rules for every source (camera + TG).
    assert sentences == ["Не расслышала действие. Повторите команду, пожалуйста."]
    assert mod.dobbi_style(sentences[0], "сэр") == (
        "Домовой не расслышал действие, сэр. Повторите, пожалуйста."
    )
    assert mod.dobbi_style(sentences[0], "") == (
        "Домовой не расслышал действие. Повторите, пожалуйста."
    )


@pytest.mark.asyncio
async def test_a_verbless_phrase_classified_as_easy_action_still_gets_the_clarification(
    monkeypatch,
):
    """12:32:32 MSK: «И свет» was classified easy_action conf 0.93 (not
    complex_logic), so the clarification guard missed it and the turn reached
    a relay. The guard must follow the TEXT, not the classifier's confidence.
    """
    mod = _router_app()

    async def _classify(*a, **k):
        return type("D", (), {"route": "easy_action", "confidence": 0.93,
                              "reason": "-"})()

    monkeypatch.setattr(mod.classifier, "classify", _classify)

    async def _must_not_act(*a, **k):
        raise AssertionError("a verbless phrase reached an action call")
        yield

    monkeypatch.setattr(mod, "_execute_action", _must_not_act)

    async def _drive():
        return [
            json.loads(c.removeprefix("data: "))
            async for c in mod._handle(mod.RouteRequest(
                text="И свет", session_id="probe", stream_name="livingroom"
            ))
        ]

    events = await _drive()
    sentences = [e["text"] for e in events if e.get("type") == "sentence"]
    assert sentences == ["Не расслышала действие. Повторите команду, пожалуйста."]


@pytest.mark.asyncio
async def test_battery_question_from_the_kitchen_never_reports_a_temperature():
    """23.11.2026 19:xx: «сколько процентов заряда пылесоса» spoken in the
    kitchen answered «Пылесос: 24,1 градусов». The satellite's default area
    (Kitchen) bounded the lookup; find_entity found nothing, and the
    domain+area fallback then took the FIRST kitchen sensor — the thermometer.
    A named device is not located in the room the speaker stands in.
    """
    mod = _router_app()

    states = list(_BAT_STATES) + [
        {"entity_id": "sensor.kitchen_thermometer_temperature", "state": "24.14",
         "attributes": {"friendly_name": "Кухня Термометр",
                        "unit_of_measurement": "°C", "device_class": "temperature"}},
    ]

    class _HA(_DeadHA):
        async def get_entity_areas(self):
            return {"sensor.kitchen_thermometer_temperature": "Kitchen"}

        async def get_states_by_domain(self):
            return {"sensor": [e for e in states if e["entity_id"].startswith("sensor.")]}

    mod.ha = _HA(states, {"ok": True})

    async def _drive():
        gen = mod._handle(mod.RouteRequest(
            text="сколько процентов заряда пылесоса",
            session_id="probe", stream_name="kitchen",
        ))
        out = []
        async for chunk in gen:
            out.append(json.loads(chunk.removeprefix("data: ")))
        return out

    chunks = await _drive()
    sentences = [c["text"] for c in chunks if c["type"] == "sentence"]
    assert sentences, chunks
    assert "градусов" not in sentences[0], sentences
    assert "97" in sentences[0], sentences


@pytest.mark.asyncio
async def test_a_generic_light_word_never_grabs_a_garland_in_another_room():
    """23.11.2026 19:47, living room: «Включи свет» called light.wled
    (a festoon garland in another room) and left the lamp untouched. The relay
    was unavailable, so the target finder returned exactly one available
    «свет» entity elsewhere, and the 'uniquely named device' rule treated the
    generic word 'light' as if it were a proper device name like 'coffee maker'.
    """
    mod = _router_app()
    states = [
        {"entity_id": "switch.living_room_light_swith_relay", "state": "unavailable",
         "attributes": {"friendly_name": "living_room_light_swith Relay"}},
        {"entity_id": "light.wled", "state": "off",
         "attributes": {"friendly_name": "festoon2"}},
    ]
    areas = {"light.wled": "Bedroom"}
    ha = _HAWithAreas(states, areas, {"ok": True})
    mod.ha = ha

    call = resolve_action("Включи свет", "livingroom")
    result = await mod._execute_action(call, "Включи свет", "livingroom")
    err = result[1]
    assert not ha.calls, ha.calls
    assert err is not None


def test_a_split_coffee_maker_noun_is_repaired_before_routing():
    """21:35, kitchen: Whisper wrote «Выключи кофе варку.» from the real audio.
    The split noun resolves to None, so the command never reached HA. Repair it
    inside normalize_stt_verbs, which runs before the classifier."""
    fixed = normalize_stt_verbs("выключи кофе варку")
    assert fixed == "выключи кофеварку"
    call = resolve_action(fixed, "kitchen")
    assert call is not None and call.tool == "intent__HassTurnOff"
    assert "кофеварка" in str(call.args)


def test_battery_query_finds_the_devices_own_sensor():
    q = resolve_query("Сколько заряда у робота?", "device")
    e = find_entity(_BAT_STATES, q.entity_hint, None,
                    domain=q.args.get("domain"), device=q.args.get("device"))
    assert e is not None and e["entity_id"] == "sensor.valetudo_x_battery_level"
    assert describe_entity(e, None, label=q.args["label"]) == "Робот: 97 процентов"
    # The metric arrives through the whole family of spellings the STT
    # produces — «пылесос» stems are the ones the user actually says.
    q2 = resolve_query("Заряд батареи пылесоса", "device")
    e2 = find_entity(_BAT_STATES, q2.entity_hint, None,
                     domain=q2.args.get("domain"), device=q2.args.get("device"))
    assert e2 is not None and e2["entity_id"] == "sensor.valetudo_x_battery_level"
    assert describe_entity(e2, None, label=q2.args["label"]) == "Пылесос: 97 процентов"


def test_battery_query_without_a_device_reads_the_metric_pool():
    """«Сколько заряда в доме?» names no device: unchanged global metric
    lookup (registry order), and the latin name gets a speakable label."""
    q = resolve_query("Сколько заряда в доме?", "device")
    assert q is not None and "device" not in q.args
    e = find_entity(_BAT_STATES, "заряд", None, domain=["sensor"])
    assert e is not None and e["entity_id"] == "sensor.sm_a546e_battery_level"
    assert describe_entity(e, None, label=q.args["label"]) == "Заряд: 33 процентов"


def test_battery_query_never_borrows_another_devices_reading():
    """«Заряд чайника»: the kettle has no battery sensor. Handing over the
    phone's number under the label «Чайник» would be exactly the confident
    fabrication this project keeps fixing — the lookup refuses instead."""
    q = resolve_query("Заряд чайника", "device")
    assert q is not None and q.args.get("device") == "чайник"
    assert find_entity(_BAT_STATES, q.entity_hint, None,
                       domain=q.args.get("domain"),
                       device=q.args.get("device")) is None


# --- Media transport (field case 03.10.2026, «поставь его на паузу») --------
# HA's MCP server exposes ten tools and none of them is a media intent
# (read from tools/list), so before this the turn cost a 7 s L2 round trip and
# still answered «не удалось»: the model had to invent intent__HassMediaPause.
# The services exist, so the fast path now emits a REST call instead.


def test_media_pause_resolves_with_room_and_device_hint():
    call = resolve_action("пауза коди во владиной комнате", "")
    assert call is not None
    assert call.tool == "media__media_pause"
    # The room registry name, NOT the RU word: the REST service filters on
    # entity_id, but the sentence must still be speakable.
    assert call.args["area"] == "Bedroom Vlada"
    assert call.hint == "коди"
    assert call.speak_ok == "Поставила на паузу"


def test_media_pronoun_resolves_without_a_device_word():
    """«Поставь ЕГО на паузу» names its target by a pronoun; the registry
    (which box is playing/paused) decides, so the fast path must NOT bail out
    the way it does for an unknown device word."""
    call = resolve_action("поставь его на паузу", "")
    assert call is not None and call.tool == "media__media_pause"
    assert call.hint == ""
    assert call.args.get("service_data") == {}


def test_media_default_area_of_a_satellite_is_dropped():
    """«Сделай громче» said in the kitchen satellite: the stream's default area
    is a speaker LOCATION, not a claim about which player the user means —
    forwarding it would silence the kitchen box on every «громче»."""
    call = resolve_action("сделай громче", "kitchen")
    assert call is not None and call.tool == "media__volume_up"
    assert "area" not in call.args and call.area_source == "none"
    # …but an explicitly named room is kept.
    named = resolve_action("сделай тише в спальне", "kitchen")
    assert named is not None and named.args["area"] == "Bedroom"


def test_media_volume_set_needs_a_number_it_understands():
    """«Громкость 40» carries no unit at all (the light branch's RE_PCT only
    knows «%»), and this model spells «40 процентов» — both must reach
    volume_set instead of escalating."""
    a = resolve_action("поставь громкость 40", "")
    assert a is not None and a.tool == "media__volume_set"
    assert a.args["service_data"] == {"volume_level": 0.4}
    assert a.speak_ok == "Громкость 40 процентов"
    b = resolve_action("громкость 30 процентов в гостиной", "")
    assert b is not None and b.args["service_data"] == {"volume_level": 0.3}
    assert b.args["area"] == "Living Room"
    # No number at all: a level-less volume_set is a no-op, so escalate.
    assert resolve_action("поставь громкость", "") is None
    # …while «громче» is a step, not a level, and does not need one.
    assert resolve_action("сделай громче погромче", "").tool == "media__volume_up"


def test_media_mute_carries_the_flag_not_just_the_verb():
    """Both directions map to volume_mute; only the flag separates them, and
    «выключи звук» must never unmute the box."""
    off = resolve_action("выключи звук", "")
    assert off is not None and off.tool == "media__volume_mute"
    assert off.args["service_data"] == {"is_volume_muted": True}
    on = resolve_action("включи звук", "")
    assert on is not None and on.args["service_data"] == {"is_volume_muted": False}


def test_media_branch_does_not_steal_the_other_families():
    """The neighbours that MUST keep their proven path: the light dimmer
    («приглуши» means dim in this house), the on/off intents for light/switch
    and a device from another domain entirely («поставь чайник на паузу» is
    not a media command). «Включи телевизор» used to sit here too and moved
    out on 03.10.2026 — see test_media_on_off_is_a_transport_call_not_a_dead_intent."""
    assert resolve_action("приглуши свет", "") is None      # needs a level
    assert resolve_action("приглуши", "") is None          # no object
    light = resolve_action("включи свет", "")
    assert light is not None and light.tool == "intent__HassTurnOn"
    assert resolve_action("выключи свет в спальне", "").tool == "intent__HassTurnOff"
    assert resolve_action("включи чайник", "").tool == "intent__HassTurnOn"
    assert resolve_action("поставь чайник на паузу", "") is None


def test_media_verbs_share_the_classifier_fast_path():
    """«Громкость»/«звук» used to be RE_NO_TOOL («no MCP tool exists») and
    every such turn was escalated; the reminder words must still escalate."""
    assert clf.RE_MEDIA_ACTION.search("поставь его на паузу")
    assert clf.RE_MEDIA_ACTION.search("сделай громче")
    assert clf.RE_MEDIA_ACTION.search("убавь громкость")
    # A reminder is still not a device action, whatever else is in the phrase.
    assert clf.RE_NO_REMINDER.search("напомни отключить звук")
    assert clf.RE_NO_TOOL.search("напомни выключить таймеры на кухне")


_MEDIA_STATES = [
    {"entity_id": "media_player.le_vlada", "state": "paused",
     "attributes": {"friendly_name": "LE-vlada"}},
    {"entity_id": "media_player.le_zal_2", "state": "idle",
     "attributes": {"friendly_name": "LE-zal"}},
    {"entity_id": "media_player.le_spalnya", "state": "idle",
     "attributes": {"friendly_name": "LE-spalnya"}},
    {"entity_id": "media_player.le_kitchen", "state": "idle",
     "attributes": {"friendly_name": "LE-Kitchen"}},
    {"entity_id": "media_player.x96q_pro1_157_dlna", "state": "unavailable",
     "attributes": {"friendly_name": "X96Q X96Q_PRO1-157[DLNA]"}},
    {"entity_id": "media_player.x96q_pro1_157_airplay", "state": "off",
     "attributes": {"friendly_name": "X96Q_PRO1-157[AirPlay]"}},
]
_MEDIA_AREAS = {
    "media_player.le_vlada": "Bedroom Vlada",
    "media_player.le_zal_2": "Living Room",
    "media_player.le_spalnya": "Bedroom",
    "media_player.le_kitchen": "Kitchen",
    "media_player.x96q_pro1_157_dlna": "Living Room",
    "media_player.x96q_pro1_157_airplay": "Living Room",
}


def _media_call(text, stream=""):
    call = resolve_action(text, stream)
    if call is None:
        return None
    return find_media_targets(_MEDIA_STATES, _MEDIA_AREAS, call.hint,
                              call.args.get("area"),
                              MEDIA_PREFER.get(call.tool.split("__", 1)[1],
                                              ("playing", "buffering")))


def test_find_media_targets_answers_the_field_case_on_the_live_registry():
    """The exact turn from the field log: «пауза коди во владиной комнате»
    must reach media_player.le_vlada and nothing else."""
    got = _media_call("пауза коди во владиной комнате")
    assert [e["entity_id"] for e in got] == ["media_player.le_vlada"]


def test_find_media_targets_pronoun_picks_the_one_in_the_requested_state():
    """No device word, no room: the state the request is ABOUT decides. le_vlada
    is the only box that is paused, so «поставь его на паузу» is unambiguous —
    even though nothing is playing."""
    got = _media_call("поставь его на паузу")
    assert [e["entity_id"] for e in got] == ["media_player.le_vlada"]


def test_find_media_targets_intersects_the_device_word_with_the_room():
    """«коди» expands to «le», which every box carries: on its own the name
    would answer for le_vlada in «коди в гостиной». Name AND room are both
    constraints, and an exact room beats a room merely CONTAINED in another."""
    got = _media_call("поставь коди на паузу в гостиной")
    assert [e["entity_id"] for e in got] == ["media_player.le_zal_2"]
    assert [e["entity_id"] for e in
            _media_call("сделай тише в спальне")] == ["media_player.le_spalnya"]


def test_find_media_targets_refuses_instead_of_guessing():
    """Honest refusals: a room that holds no player, and several players with
    nothing to tell them apart."""
    # The corridor holds no player — answering for a box in another room is
    # the wrong-device side effect this project keeps refusing to make.
    assert _media_call("пауза телевизора в коридоре") == []
    # Four idle boxes, no room and no device word: nothing to narrow by.
    assert find_media_targets(_MEDIA_STATES, _MEDIA_AREAS, "", None) == []


def test_find_media_targets_ignores_dead_and_protocol_entities():
    """`unavailable` (the DLNA endpoint) is dropped, and the AirPlay receiver
    is not counted as a second box in the living room — that pair made
    «громкость в гостиной» ambiguous."""
    got = _media_call("громкость 30 процентов в гостиной")
    assert [e["entity_id"] for e in got] == ["media_player.le_zal_2"]
    dead = [e for e in _MEDIA_STATES if e["state"] == "unavailable"]
    assert find_media_targets(dead, _MEDIA_AREAS, "коди", None) == []


def test_media_idle_answers_are_spoken_not_escalated():
    """All four Kodi boxes sit in `idle` most of the day, so «пауза коди на
    кухне» is a very common request whose honest answer is «ничего не
    играет». Escalating it cost 3-6 s of L2 before the same words came back —
    the state table answers it in _execute_media instead."""
    assert MEDIA_STATE_ANSWER["media_pause"]["idle"] == "ничего не играет"
    assert MEDIA_STATE_ANSWER["media_pause"]["off"] == "ничего не играет"
    assert MEDIA_STATE_ANSWER["media_pause"]["paused"] == "Уже на паузе."
    assert MEDIA_STATE_ANSWER["media_play"]["playing"] == "Уже играет."
    # A track switch in a stopped box is about nothing, not a failed command.
    for svc in ("media_next_track", "media_previous_track"):
        assert MEDIA_STATE_ANSWER[svc]["idle"] == "ничего не играет"
    # Volume has no such row on purpose: a muted idle box is still a box whose
    # loudness the user is asking about.
    assert "idle" not in MEDIA_STATE_ANSWER.get("volume_up", {})


def test_area_phrase_speaks_the_kodis_own_room():
    """«В bedroom vlada» at the user is the generic latin fallback; the area
    registry name has a phrase of its own."""
    assert _area_phrase("Bedroom Vlada") == "Во владиной комнате"
    assert _area_phrase("Kitchen") == "На кухне"


def test_media_fingerprint_sees_an_attribute_only_change():
    """HA's service reply said `changed: []` for a volume_up that really did
    turn the box up (0.7 -> 0.8), so the fast path verifies by reading the
    player back. A fingerprint of `state` alone would call that a failure."""
    before = {"entity_id": "media_player.a", "state": "idle",
              "attributes": {"volume_level": 0.7, "is_volume_muted": False}}
    after = {"entity_id": "media_player.a", "state": "idle",
             "attributes": {"volume_level": 0.8, "is_volume_muted": False}}
    ticking = {"entity_id": "media_player.a", "state": "idle",
               "attributes": {"volume_level": 0.7, "is_volume_muted": False,
                              "media_position": 412}}
    assert media_fingerprint(before) != media_fingerprint(after)
    assert media_fingerprint(before) == media_fingerprint(ticking)


def test_media_on_off_is_a_transport_call_not_a_dead_intent():
    """Field case 03.10.2026 18:21: «Ну так найди её и включи» ended in
    intent__HassTurnOn answering MatchFailedReason.INVALID_AREA for the RU room
    and then MatchFailedReason.ASSISTANT for `name='LE-zal'` — HA's MCP server
    has no media intent and the Kodis are not exposed to Assist, so the on/off
    intent can NEVER reach them. Transport services do not care about Assist
    exposure, so «включи коди» is media_play now."""
    on = resolve_action("включи коди в гостиной", "")
    assert on is not None and on.tool == "media__media_play"
    assert on.args["area"] == "Living Room"
    off = resolve_action("выключи коди", "")
    assert off is not None and off.tool == "media__media_stop"
    for text in ("включи телевизор", "включи музыку", "включи колонку на кухне"):
        c = resolve_action(text, "")
        assert c is not None and c.tool == "media__media_play", text
    # …and the OTHER families keep their proven intents.
    for text, tool in (("включи свет в гостиной", "intent__HassTurnOn"),
                       ("выключи свет", "intent__HassTurnOff"),
                       ("включи чайник", "intent__HassTurnOn"),
                       ("включи пылесос", "vacuum__HassVacuumStart")):
        c = resolve_action(text, "")
        assert c is not None and c.tool == tool, text


def test_a_named_episode_is_a_library_request_not_a_track_skip():
    """A named episode — «включай следующую серию "Темного зеркала" в гостиной» —
    is a LIBRARY item, not «the next track»: routed to media_next_track it switched a track
    on whatever box answered (field check 03.10.2026 19:32 — it reached the
    bedroom). It must escalate to L2, which owns media_search + media_play and
    the room from the escalation context. «Следующий ТРЕК» stays a transport
    command."""
    assert resolve_action("включай следующую серию темного зеркала в гостиной",
                          "") is None
    assert resolve_action("следующая серия чёрного зеркала", "") is None
    track = resolve_action("следующий трек в гостиной", "")
    assert track is not None and track.tool == "media__media_next_track"
    assert track.args["area"] == "Living Room"
    # A pronoun with no device word stays an escalation: L2 owns the history.
    assert resolve_action("ну так найди её и включи", "") is None


def test_area_of_gives_l2_the_canonical_room_name():
    """«гостиная» is not an HA area. Every escalation now carries the display
    name, because an intent fed the RU word answers INVALID_AREA."""
    assert area_of("включи коди в гостиной", "") == ("Living Room", "explicit")
    assert area_of("включи коди во владиной комнате", "") == (
        "Bedroom Vlada", "explicit")
    assert area_of("включи коди", "") == (None, "none")
    # A satellite's default room is NOT «explicit» — only a spoken one is.
    assert area_of("включи коди", "kitchen") == ("Kitchen", "default")


def test_the_regex_action_path_is_the_one_definition():
    """The cosine path and the cold-embedder fallbacks share one test, so a
    cold Ollama can never disagree with a warm one about what an action is."""
    c = clf.Classifier.__new__(clf.Classifier)  # no embedder needed
    for text in ("включи свет", "выключи свет в спальне", "поставь на паузу",
                 "сделай громче", "включай следующую серию в гостиной"):
        assert c._regex_action(text) is True, text
    for text in ("напомни выключить таймеры на кухне", "какая сейчас погода",
                 "привет как дела", "расскажи анекдот"):
        assert c._regex_action(text) is False, text


def test_cold_classifier_still_routes_a_command_it_can_resolve():
    """One cold Ollama used to escalate EVERY voice command (18:38 warmup
    timeout). The media/on-off fast path is pure regex, so it must survive."""
    import asyncio

    class DeadEmbedder:
        async def embed(self, texts):
            raise RuntimeError("ollama down")

    c = clf.Classifier(embedder=DeadEmbedder())
    d = asyncio.run(c.classify("поставь коди на паузу в гостиной"))
    assert d.route == "easy_action" and d.reason == ""
    # Deterministic questions need no embeddings either. Before 22.11.2026
    # this asserted complex_logic, which is exactly why «Сколько времени?»
    # got «Секунду, занимаюсь» + 10 s of L2 while Ollama was down.
    q = asyncio.run(c.classify("какая сейчас погода"))
    assert q.route == "easy_query" and q.reason == ""


def test_the_embed_batch_is_chunked_to_fit_the_timeout():
    """Measured 03.10.2026 on this host: 1 utterance ~1.7 s, the whole
    60-utterance warm-up ~102 s against a 30 s client timeout — so the warm-up
    failed on EVERY start and the classifier ran cold. A chunk must stay well
    inside the timeout, and the rows must come back in order."""
    parts = clf.chunked(list(range(60)))
    assert [len(p) for p in parts] == [8] * 7 + [4]
    assert [x for p in parts for x in p] == list(range(60))  # order kept
    assert clf.chunked([]) == []
    # A chunk must not be able to grow past the timeout budget: at the measured
    # per-utteration cost, 8 is ~14 s of a 30 s window.
    assert clf.EMBED_CHUNK * 1.7 < 30


def test_a_playback_question_with_a_room_keeps_the_media_domain():
    """«Что сейчас играет в гостиной» used to carry the area ALONE: the media
    default sat behind `if not args`, so the lookup had no domain, no entity id
    carries «Living Room», and the answer was «Не нашла такого устройства»
    about a TV that was playing (field check 03.10.2026)."""
    q = resolve_query("что сейчас играет в гостиной", "")
    assert q is not None and q.kind == "state"
    assert q.args["domain"] == ["media_player"]
    assert q.args["area"] == "Living Room"
    assert q.entity_hint == "media_player"
    # No room -> the global media pool, unchanged.
    g = resolve_query("что сейчас играет", "")
    assert g is not None and g.args["domain"] == ["media_player"]
    assert "area" not in g.args
    # Another device keeps its own domain.
    v = resolve_query("что там с пылесосом", "")
    assert v is not None and v.args["domain"] == ["vacuum"]


# --- a media call HA accepted that moved nothing -----------------------------
# Field check 04.10.2026 21:08: «сделай громче в спальне» on the idle bedroom
# box. volume_up is no transport service, so the «nothing was playing» branch
# skipped it, the fingerprint had not moved yet inside the 2.1 s window, and the
# call escalated — 29.7 s of LLM plus an httpx retry, >60 s for the turn, for a
# command HA had already accepted. The box went 0.80 -> 0.85 a moment later.


_IDLE_BOX = {"entity_id": "media_player.le_spalnya", "state": "idle",
             "attributes": {"volume_level": 0.85, "friendly_name": "LE-spalnya"}}
_PLAYING_BOX = {"entity_id": "media_player.le_spalnya", "state": "playing",
                 "attributes": {"volume_level": 0.85, "media_title": "Black Mirror"}}


def test_a_volume_call_on_an_idle_box_is_answered_not_escalated():
    """Nothing moved, but the box had nothing to play — that is the answer, and
    it costs 0.2 s instead of an L2 round trip."""
    assert media_no_movement_answer("volume_up", _IDLE_BOX, "спальне") == \
        "В спальне ничего не играет."
    assert media_no_movement_answer("volume_set", _IDLE_BOX, "") == \
        "Ничего не играет."
    assert media_no_movement_answer("media_pause", _IDLE_BOX, "кухне") == \
        "На кухне ничего не играет."


def test_a_playing_box_that_stayed_playing_still_escalates():
    """The rule is about a box that was ALREADY idle. A pause that left a
    playing box playing is a real failure and belongs to L2."""
    assert media_no_movement_answer("media_pause", _PLAYING_BOX, "спальне") is None
    assert media_no_movement_answer("volume_up", _PLAYING_BOX, "спальне") is None


def test_a_service_without_a_play_answer_still_escalates():
    """Only the services that can be «about nothing» get the sentence; anything
    else keeps its old behaviour."""
    for service in ("turn_on", "switch_off", "ha_action", "brightness_set"):
        assert media_no_movement_answer(service, _IDLE_BOX, "спальне") is None


def test_a_room_word_is_declined_however_it_arrives():
    """The resolver hands over the canonical HA name («Bedroom»), so «В
    спальнее» never reached the user — but `_area_phrase` also takes a Russian
    display name or whatever the caller carries, and its generic rule turned
    «спальне» into «В спальнее» in silence."""
    assert _area_phrase("спальня") == "В спальне" == _area_phrase("спальне")
    assert _area_phrase("гостиная") == "В гостиной" == _area_phrase("гостиной")
    assert _area_phrase("прихожая") == "В прихожей" == _area_phrase("прихожей")
    assert _area_phrase("кухня") == "На кухне" == _area_phrase("кухне")
    assert _area_phrase("коридор") == "На коридоре" == _area_phrase("коридоре")
    assert _area_phrase("улица") == "На улице" == _area_phrase("улице")
    assert _area_phrase("детская") == "В детской" == _area_phrase("детской")
    assert _area_phrase("Bedroom Vlada") == "Во владиной комнате"
    assert _area_phrase("") == ""


def test_a_box_without_a_volume_level_is_not_polled_at_all():
    """No level to move means no poll can ever confirm anything — waiting would
    only spend the whole ~6.8 s window to reach the same answer."""
    assert volume_unverifiable({"attributes": {"volume_level": None}})
    assert volume_unverifiable({})
    assert not volume_unverifiable({"attributes": {"volume_level": 0.0}})
    # ...while a box that DOES report a level gets the longer volume window,
    # because that is where the change lands late.
    assert sum(confirm_delays("volume_up")) > sum(confirm_delays("media_pause"))
    assert sum(confirm_delays("volume_set")) == sum(confirm_delays("volume_mute"))


# --- honesty: `ok` is not "the device moved" ---------------------------
# Field case 04.10.2026, living room: «выключи свет» -> the gateway said
# «Выключила» and the lamp stayed on. Three separate holes let that through,
# all reachable from one ordinary utterance, and NONE of them was covered —
# nothing in the suite imported this module.


def _router_app():
    """Load jev-router/app.py under a private name.

    It cannot be imported as `app` (that name belongs to the FastAPI app in
    test_main.py) and it was never imported at all before this, which is why a
    false «Выключила» shipped with a clean log.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "jev_router_app", os.path.join(_ROUTER, "app.py")
    )
    mod = importlib.util.module_from_spec(spec)
    # `config` exists in both services; a worker module imported earlier in
    # this process would otherwise be bound by the router's own imports
    # (see test_honesty._router, 13.12.2026). chat_proxy reads config at
    # import time, so a cached copy bound to the wrong config must go too.
    saved_config = sys.modules.pop("config", None)
    sys.modules.pop("chat_proxy", None)
    # ...and the router dir must win sys.path too: a worker test module
    # collected earlier inserted its own dir first, so a bare `import
    # config` after the pop would re-find the WORKER's config.py.
    if _ROUTER in sys.path:
        sys.path.remove(_ROUTER)
    sys.path.insert(0, _ROUTER)
    try:
        spec.loader.exec_module(mod)
    finally:
        if saved_config is not None:
            sys.modules["config"] = saved_config
    return mod


class _DeadHA:
    """HA that answers, but has no state to reason about."""

    def __init__(self, states=None, result=None):
        self._states = states if states is not None else []
        self._result = result or {"ok": True, "result": {}}
        self.calls = []

    async def get_states(self, force=False):
        return self._states

    async def get_entity_areas(self):
        return {}

    async def call_tool(self, name, args, rpc_id=1):
        self.calls.append((name, args))
        return self._result


def _off_call():
    return resolve_action("выключи свет", "livingroom")


def test_unavailable_registry_refuses_instead_of_acting_blind():
    """An empty state list means "HA did not answer", not "no such device".

    `get_states` returns its previous snapshot on failure and that snapshot is
    `[]` on a cold cache. The old code fell straight through to the blind
    intent, which cannot match a `switch.*_relay` with `domain: ["light"]` and
    so reported success for the AREA alone.
    """
    import asyncio

    mod = _router_app()
    ha = _DeadHA()
    mod.ha = ha
    sentence, err = asyncio.run(mod._execute_action(_off_call()))
    assert sentence is None, "claiming success on an unreadable registry is a lie"
    assert err and "registry_unavailable" in str(err.get("error"))
    assert ha.calls == [], "HA must not be called at all in this state"


def test_blind_success_naming_only_an_area_is_refused():
    """The exact 04.10.2026 answer: success for the ROOM, nothing switched."""
    import asyncio

    mod = _router_app()
    # A NON-on/off intent, which is what the blind path is for now: on/off
    # refuses earlier (unreadable registry / empty target set).
    from resolver import ResolvedCall

    call = ResolvedCall(
        tool="intent__HassBroadcast",
        hint="свет",
        args={"domain": ["light"], "area": "Living Room"},
        speak_ok="Включила",
    )
    ha = _DeadHA(
        states=[{"entity_id": "switch.living_room_light_swith_relay", "state": "off"}],
        result={
            "ok": True,
            "result": {"speech": {}, "response_type": "action_done"},
            "claimed": [
                {"name": "Living Room", "type": "area", "id": "living_room"},
                {"name": "WLED_living_room", "type": "entity",
                 "id": "light.wled_living_room"},
            ],
        },
    )
    mod.ha = ha
    sentence, err = asyncio.run(mod._execute_action(call))
    assert sentence is None, "an area is not a device — this is the false «Выключила»"
    assert err and "unverified_side_effect" in str(err.get("error"))


def test_a_real_available_entity_is_a_side_effect():
    mod = _router_app()
    res = {"ok": True, "claimed": [{"name": "living_room_light_swith Relay",
                                    "type": "entity",
                                    "id": "switch.living_room_light_swith_relay"}]}
    states = [{"entity_id": "switch.living_room_light_swith_relay", "state": "off"}]
    assert mod._touched_a_usable_entity(res, states) is True


def test_naming_nothing_is_not_a_side_effect():
    mod = _router_app()
    live = [{"entity_id": "x", "state": "on"}]
    assert mod._touched_a_usable_entity({"ok": True, "claimed": []}, live) is False
    # HA's other payload shape carries a bare bool and names nothing
    assert mod._touched_a_usable_entity({"ok": True}, live) is False


def test_unavailable_entity_is_not_a_side_effect():
    mod = _router_app()
    res = {"ok": True, "claimed": [{"name": "WLED", "type": "entity",
                                    "id": "light.wled_living_room"}]}
    states = [{"entity_id": "light.wled_living_room", "state": "unavailable"}]
    assert mod._touched_a_usable_entity(res, states) is False


def test_claimed_is_parsed_out_of_the_intent_envelope():
    """`call_tool` must surface HA's own account of what it touched."""
    from ha_client import _claimed

    assert _claimed({"data": {"success": [{"id": "a", "type": "entity"}],
                             "failed": [{"id": "b", "type": "entity"}]}}) == {
        "claimed": [{"id": "a", "type": "entity"}],
        "claimed_failed": [{"id": "b", "type": "entity"}],
    }
    assert _claimed({"success": True}) == {"claimed": [], "claimed_failed": []}


def test_a_media_title_is_not_a_missing_device():
    """«включи следующую серию черного зеркала» is not a request for a device.

    Field case 04.10.2026 19:22: `RE_MEDIA_NOUN` matches «серию», but
    `resolve_action` only takes the media branch when the thing resolves to a
    `media_player` — which a title never does — so it fell through to
    `HassTurnOn` with hint «серию», the deterministic refusal fired, and the
    user was told «Не нашла такого устройства» about a request that L2's
    `media_search`/`media_play` exist to serve. Refusing also BLOCKS escalation,
    so the fix is to fail in a way that lets L2 answer.
    """
    import asyncio

    mod = _router_app()
    from resolver import resolve_action

    call = resolve_action("включи следующую серию черного зеркала", "livingroom")
    assert call.hint == "серию", "the noun is carried as a device hint"

    class HA:
        async def get_states(self, force=False):
            return [{"entity_id": "switch.living_room_light_swith_relay",
                     "state": "off", "attributes": {"friendly_name": "Relay"}}]

        async def get_entity_areas(self):
            # The target finder — and so the area map — runs BEFORE the
            # existence gate now, because the gate may no longer veto what the
            # finder found. Same reason as the sibling test below.
            return {"switch.living_room_light_swith_relay": "Living Room"}

        async def call_tool(self, *a, **k):
            raise AssertionError("a media title must not reach the intent")

    mod.ha = HA()
    sentence, err = asyncio.run(
        mod._execute_action(call, "включи следующую серию черного зеркала")
    )
    assert sentence is None, "must not answer about devices"
    assert err and "media_content_word" in str(err.get("error")), (
        "the refusal has to name the real reason, or L2 is told nothing useful"
    )


def test_a_genuinely_absent_device_still_refuses_without_escalating():
    """The device case must keep its deterministic, spoken refusal."""
    import asyncio

    mod = _router_app()
    from resolver import resolve_action

    call = resolve_action("включи кафеварку", "livingroom")

    class HA:
        async def get_states(self, force=False):
            return [{"entity_id": "switch.living_room_light_swith_relay",
                     "state": "off", "attributes": {"friendly_name": "Relay"}}]

        # Present because the target finder (and therefore the area map) now runs
        # BEFORE the existence gate — the gate can no longer veto what the finder
        # found, so it has to be consulted first. A stub without this method
        # fails on a missing attribute rather than on the behaviour under test,
        # which is the least useful way for a test to fail.
        async def get_entity_areas(self):
            return {"switch.living_room_light_swith_relay": "Living Room"}

        async def call_tool(self, *a, **k):
            raise AssertionError("an absent device must not reach the intent")

    mod.ha = HA()
    sentence, err = asyncio.run(
        mod._execute_action(call, "включи кафеварку")
    )
    assert sentence == "Не нашла такого устройства. Может, уточните название?"
    assert err is None


# --- the same request from two rooms (20.10.2026 09:20) ----------------------
#
#     09:20:51  stream=entrance1  'Выключи кофеварку.'
#               -> «no_target:кофеварка: в реестре HA нет такого устройства»
#     09:21:19  stream=kitchen     'выключи кофеварку'
#               -> on/off HassTurnOff кофеварка: 1 target(s) switch.coffemaker=on
#
# The ONLY difference was the room the satellite stands in. The coffee maker is
# the only one in the house and it lives in the kitchen, so the area filter
# (Entrance) hid it — and the refusal was a FALSE statement: the device is in
# the registry, in another room.
#
# The rule that fixes it: a device named UNIQUELY is not bound to the room the
# user happens to be standing in. The room may narrow an AMBIGUOUS name, and
# only when it came from the satellite's default room — a room the user SPOKE
# is a hard constraint.

_COFFEE_STATES = [
    {"entity_id": "switch.coffemaker", "state": "on",
     "attributes": {"friendly_name": "coffeemaker"}},
    {"entity_id": "switch.coffemaker_child_lock", "state": "off",
     "attributes": {"friendly_name": "coffemaker Child lock"}},
    {"entity_id": "switch.entrance_light_switch_relay", "state": "off",
     "attributes": {"friendly_name": "entrance_light_switch Relay"}},
]

_COFFEE_AREAS = {
    "switch.coffemaker": "Kitchen",
    "switch.coffemaker_child_lock": "Kitchen",
    "switch.entrance_light_switch_relay": "Entrance",
}


class _HAWithAreas(_DeadHA):
    """`_DeadHA` with a real area map, so the room filter has something to say."""

    def __init__(self, states, areas, result=None):
        super().__init__(states=states, result=result)
        self._areas = areas

    async def get_entity_areas(self):
        return self._areas


@pytest.mark.asyncio
async def test_a_uniquely_named_device_is_found_from_another_room():
    """The field case: the same request, two cameras, two answers."""
    mod = _router_app()
    mod.ha = _HAWithAreas(_COFFEE_STATES, _COFFEE_AREAS, {"ok": True})
    mod.confirm_on_off_one_read = _all_reached_ids
    call = resolve_action("выключи кофеварку", "entrance1")
    assert call.area_source == "default", (
        "the room came from the satellite, not from the user — that is what makes "
        "the difference between a constraint and a hint"
    )
    sentence, err = await mod._execute_action(call, "выключи кофеварку")
    assert err is None, f"unexpected error: {err!r}"
    assert sentence != "Не нашла такого устройства. Может, уточните название?", (
        "the coffee maker is the only one in the house and it is IN the registry"
    )
    called = [args.get("name") for _, args in mod.ha.calls]
    assert "switch.coffemaker" in called, (
        f"the only coffee maker in the house must be reached from any room: {mod.ha.calls}"
    )
    assert "switch.coffemaker_child_lock" not in called, (
        "the child lock is a facet of the device, not a second target"
    )
    # The satellite's room must NOT be handed to HA's matcher. Measured
    # 20.10.2026 12:26: with `area: "Entrance"` the matcher answered «No
    # entities were in the area (given name 'switch.coffemaker', area
    # 'Entrance', domains switch)» — and the SERVICE was still called, so the
    # coffee maker turned on +3 min 25 s later while the room was told it had
    # failed. An entity id does not need a room to be matched.
    for _, args in mod.ha.calls:
        assert "area" not in args, (
            f"the room of the satellite is a hint, not a constraint: {args}"
        )


@pytest.mark.asyncio
async def test_the_answer_names_the_room_of_the_device_not_the_room_of_the_camera():
    """«В прихожей уже выключено» about a coffee maker in the kitchen is a lie.

    The satellite's room is where the user is standing; the room in the answer
    is where the device is. The user can see the device and cannot see the
    satellite's room, so the wrong one is exactly the wrong one to say.
    """
    mod = _router_app()
    states = [dict(s, state="off") for s in _COFFEE_STATES]
    mod.ha = _HAWithAreas(states, _COFFEE_AREAS, {"ok": True})
    call = resolve_action("выключи кофеварку", "entrance1")
    sentence, err = await mod._execute_action(call, "выключи кофеварку")
    assert err is None, f"unexpected error: {err!r}"
    assert sentence == "На кухне уже выключено.", (
        f"the answer must name the room of the device: {sentence!r}"
    )


@pytest.mark.asyncio
async def test_a_room_the_user_spoke_is_still_a_hard_constraint():
    """«включи кофеварку в прихожей» must NOT reach the kitchen's coffee maker.

    The room that narrows an ambiguous name is the one the USER said. The
    satellite's default room is a hint about where they are standing, not a
    statement about what they meant.
    """
    mod = _router_app()
    mod.ha = _HAWithAreas(_COFFEE_STATES, _COFFEE_AREAS, {"ok": True})
    call = resolve_action("выключи кофеварку в прихожей", "kitchen")
    assert call.area_source == "explicit"
    sentence, err = await mod._execute_action(call, "выключи кофеварку в прихожей")
    assert not mod.ha.calls, (
        f"a room the user named is a constraint: {mod.ha.calls}"
    )
    assert err is not None and "device_elsewhere" in str(err.get("error")), (
        f"the refusal must name the real reason: {err!r}"
    )
    assert "kitchen" in str(err.get("error")), (
        "naming the room the device is in is what actually helps the reader"
    )


@pytest.mark.asyncio
async def test_an_ambiguous_device_in_another_room_refuses_with_the_real_reason():
    """Two kettles, one in the kitchen and one in the bedroom, asked from the
    entrance: the room cannot decide, and the refusal must not claim that no
    such device exists."""
    states = [
        {"entity_id": "switch.kettle", "state": "on",
         "attributes": {"friendly_name": "kettle"}},
        {"entity_id": "switch.bedroom_kettle", "state": "on",
         "attributes": {"friendly_name": "bedroom kettle"}},
    ]
    areas = {"switch.kettle": "Kitchen", "switch.bedroom_kettle": "Bedroom"}
    mod = _router_app()
    mod.ha = _HAWithAreas(states, areas, {"ok": True})
    call = resolve_action("выключи чайник", "entrance1")
    sentence, err = await mod._execute_action(call, "выключи чайник")
    assert not mod.ha.calls, f"an ambiguous target must not be guessed: {mod.ha.calls}"
    assert err is not None and "device_elsewhere" in str(err.get("error")), (
        f"the refusal must name the real reason: {err!r}"
    )
    assert sentence is None or "устройства" not in str(sentence), (
        "the device exists — saying otherwise is a false statement"
    )


@pytest.mark.asyncio
async def test_the_typo_now_reaches_the_real_coffee_maker():
    """«Включи кафеварку» — the STT typo of 04.10.2026.

    It used to be refused, and the refusal was defended as "the ghost-device
    protection". But the protection is about a device ABSENT from the registry
    (a free model would then invent one), and the coffee maker is not absent:
    the alias table has carried «кафевар» -> «coffee» since 29.09.2026, and the
    worker's copy of the table matches it too — so the L2 path has always read
    the typo as the coffee maker while L1 refused it. The two paths now agree.

    The gate that matters is untouched: a word that matches NOTHING in the
    registry is still refused deterministically (the test above).
    """
    mod = _router_app()
    states = [dict(s, state="off") for s in _COFFEE_STATES]
    mod.ha = _HAWithAreas(states, _COFFEE_AREAS, {"ok": True})
    mod.confirm_on_off_one_read = _all_reached_ids
    call = resolve_action("включи кафеварку", "livingroom")
    sentence, err = await mod._execute_action(call, "включи кафеварку")
    assert err is None, f"unexpected error: {err!r}"
    called = [args.get("name") for _, args in mod.ha.calls]
    assert "switch.coffemaker" in called, (
        f"the typo names a real device and must reach it: {mod.ha.calls}"
    )


# --- a follow-up carries the action but not the target (05.10.2026) ----------
#
# After «включи свет», «а теперь выключи» is a verb with nothing to apply it to.
# `resolve_action` returns None, the room escalates to L2, and the dialogue looks
# broken because the room does not remember what it was just talking about.


def test_a_followup_borrows_the_device_from_the_previous_turn():
    prev = "включи свет"
    follow = "а теперь выключи"
    hint = device_hint_from(prev)
    assert hint == "свет", hint

    assert resolve_action(follow, "livingroom") is None, (
        "the bare follow-up must NOT resolve on its own — that is the whole gap"
    )
    call = resolve_action(f"{follow} {hint}", "livingroom")
    assert call is not None, "the follow-up did not resolve with the device"
    assert call.tool == "intent__HassTurnOff", call.tool


def test_borrowing_the_device_never_borrows_the_verb():
    """Appending the previous text whole inverts the command.

    Measured: `resolve_action("а теперь выключи включи свет")` returns
    HassTurn**On**, because the resolver scans for any verb and finds «включи» in
    the borrowed words. So the helper must strip the verb, not just trim words.
    """
    assert resolve_action("а теперь выключи включи свет", "livingroom").tool == (
        "intent__HassTurnOn"
    ), "if this ever becomes TurnOff the borrowing needs re-checking, not copying"

    assert device_hint_from("включи свет") == "свет"
    assert device_hint_from("выключи свет в гостиной") == "свет гостиной"
    assert device_hint_from("ну выключи свет") == "свет"


def test_stacked_fillers_are_all_stripped():
    """«а теперь выключи» has two fillers and one pass stripped only «а», leaving
    «теперь» as the device."""
    assert device_hint_from("а теперь выключи") == ""
    assert device_hint_from("а теперь включи") == ""
    assert device_hint_from("включи") == "", "no device named, nothing to borrow"


def test_the_room_is_kept_when_it_was_named():
    """The referent is the device AND its room: «включи свет на кухне» then
    «а теперь выключи» must act on the kitchen, not the satellite's own room."""
    hint = device_hint_from("включи свет на кухне")
    assert "кухн" in hint, hint
    call = resolve_action(f"а теперь выключи {hint}", "kitchen")
    assert call is not None and call.args.get("area"), call


def test_history_exposes_the_users_words_not_the_rooms_reply():
    """The block is prose for the LLM and contains our own REPLY too; feeding
    that to a deterministic resolver would act on what the room said."""
    import history

    history.reset()
    history.push("s", "включи свет", "Включила")
    assert history.last_text("s") == "включи свет"
    assert "Включила" not in history.last_text("s")
    assert history.last_text("missing") == ""


def test_the_time_question_is_phrased_the_way_people_ask_it():
    """Measured 05.10.2026 22:14: «Сколько времени?» took 4.2 s through L2 while
    «который час» took 0.26 s. The second phrasing was in the list and the first,
    which is the more common one, was not."""
    from resolver import RE_TIME_Q

    for phrase in (
        "сколько времени",
        "Сколько сейчас времени",
        "времени сколько",
        "который час",
        "какое сейчас время",
        "какое сегодня число",
        "какая дата",
    ):
        assert RE_TIME_Q.search(phrase), f"{phrase!r} is not a time question"

    for phrase in ("какая температура в гостиной", "что сейчас играет", "кто это"):
        assert not RE_TIME_Q.search(phrase), f"{phrase!r} is not a time question"


# --- Whisper mangles the OFF verb and L2 reverses the action (06.10.2026) ------
#
# Measured end to end, `stream=livingroom`, against the live router:
#
#     'куча свет'             -> L2 conf 0.75 -> «Включила свет»
#     'куча свет в гостиной'  -> L2 conf 0.72 -> «Включила свет в гостиной»
#     'кучи свет'             -> L2 conf 0.74
#     'выкл юч свет'          -> L2 conf 0.86 resolver_ambiguous
#
# Asked to turn the light OFF, the room turned it ON. Whisper writes «выключи» as
# «куча», «ключи» or «выкл юч»; `RE_OFF` matches none of those, the deterministic
# path is skipped, confidence falls under 0.85 and an LLM is handed the garbled text
# with nothing said about the verb — so it picks a direction, and picks it backwards.

def test_the_measured_stt_spellings_of_the_off_verb_resolve():
    """Only the spellings that were actually observed go in. Nothing here is a
    general fuzzy matcher: an unmeasured guess about what Whisper 'might' produce
    is exactly how a wrong action reaches a lamp."""
    from resolver import resolve_action, normalize_stt_verbs

    assert normalize_stt_verbs("куча свет") == "выключи свет"
    assert normalize_stt_verbs("КУЧА свет в гостиной") == "выключи свет в гостиной"
    assert normalize_stt_verbs("кучи свет") == "выключи свет"
    assert normalize_stt_verbs("выкл юч свет") == "выключи свет"

    for text in ("куча свет", "куча свет в гостиной", "кучи свет",
                 "выкл юч свет"):
        call = resolve_action(text, "livingroom")
        assert call is not None, f"{text!r} still escalates"
        assert "TurnOff" in call.tool, f"{text!r} -> {call.tool}, expected TurnOff"
        assert call.args.get("area") == "Living Room", (
            f"{text!r} lost the room: {call.args}"
        )


def test_the_shared_tail_ключи_is_never_mapped_to_a_direction():
    """24.11.2026 12:32 MSK: «компьютер, включи свет» reached the router as
    «ключи свет» and was normalised to «выключи свет» — a REVERSED ACTION on a
    real relay («уже выключено» three times in a row).

    «ключи» is the tail of BOTH «включи» and «выключи»: 06.10.2026 observed it
    from an OFF order, but the same spelling now arrives from an ON order. No
    text rule can separate the two, so it must never resolve to a direction —
    it stays verbless and gets the short clarification instead.
    """
    from resolver import normalize_stt_verbs, resolve_action, action_verb_missing

    for text in ("ключи свет", "Ключи свет", "ключи свет в гостиной"):
        assert normalize_stt_verbs(text) == text, f"{text!r} was given a direction"
        assert action_verb_missing(text) is True, f"{text!r} must look verbless"
        assert resolve_action(text, "livingroom") is None, f"{text!r} reached a relay"

    # The unambiguous fragments still resolve — the fix is not a blanket refusal.
    assert "TurnOff" in resolve_action("куча свет", "livingroom").tool
    assert "TurnOn" in resolve_action("включи свет", "livingroom").tool


def test_ordinary_words_that_merely_look_like_the_misheard_verb_are_left_alone():
    """«куча» and «ключи» are ordinary Russian words, which is why the mapping is
    gated on a device noun. Without the gate «куча чая» would switch a lamp off."""
    from resolver import normalize_stt_verbs, resolve_action

    for text in ("куча чая", "ключи от машины", "куча всего"):
        assert normalize_stt_verbs(text) == text, f"{text!r} was rewritten"
    assert resolve_action("куча чая", "livingroom") is None


def test_the_on_verb_is_left_exactly_as_it_is():
    """No ON entry exists because nothing has been observed mangling it — the log
    holds 'включи', 'Включи', 'включи свет'. Adding one would be inventing a rule
    from no measurement, and a wrong ON entry flips a real lamp."""
    from resolver import normalize_stt_verbs

    for text in ("включи свет", "Включи свет в гостиной", "включи свет"):
        assert normalize_stt_verbs(text) == text


def test_a_device_command_with_no_verb_is_flagged_for_the_escalation():
    """`resolve_action` returning None is not protection enough: today's case went
    out through the classifier's `low_confidence`, which never calls the resolver.
    The note has to be attachable for that path too."""
    from resolver import action_verb_missing

    # A MEASURED mangle returns False: normalisation already restored the verb, so
    # the turn does not escalate and there is nothing to warn about. The net is for
    # the mangles nobody has observed yet.
    assert action_verb_missing("куча свет") is False
    assert action_verb_missing("выключи свет") is False
    assert action_verb_missing("что с светом") is True, (
        "a device noun with no verb at all is exactly what must reach L2 as a question"
    )
    assert action_verb_missing("включи свет в гостиной") is False
    assert action_verb_missing("сколько сейчас времени") is False, (
        "no device noun, nothing to be uncertain about"
    )


def test_a_first_person_future_off_verb_is_repaired():
    """Measured 16.11.2026 05:36:50 UTC, living room. The user said «выключи
    свет» and Whisper wrote the 1st-person future: 'Выключу свет в гостиной.'
    RE_ON/RE_OFF match neither spelling, the route escalated (`verb_missing`),
    L2 burned its whole 120 s budget on two steps of a slow model and the turn
    ended in an apology with the lamp untouched. A future verb is this house's
    phrasing for the same order, so it is repaired where the transcript enters.
    """
    from resolver import normalize_stt_verbs, resolve_action

    measured = "Выключу свет в гостиной."
    assert normalize_stt_verbs(measured) == "выключи свет в гостиной."

    call = resolve_action(measured, "livingroom")
    assert call is not None, "the measured turn-1 transcript still escalates"
    assert "TurnOff" in call.tool, f"{measured!r} -> {call.tool}"
    assert call.args.get("area") == "Living Room", call.args


def test_a_third_person_future_off_verb_is_repaired():
    """24.11.2026 12:52 MSK: the capture fix made Whisper hear the whole phrase,
    but it wrote «Компьютер выключит свет.» — a 3rd-person future, one letter
    from the 1st-person form measured 16.11. It fell through to the deterministic
    clarification, so the lamp stayed off. Same mechanism, same repair.
    """
    from resolver import normalize_stt_verbs, resolve_action

    measured = "Компьютер выключит свет."
    assert normalize_stt_verbs(measured) == "Компьютер выключи свет."
    call = resolve_action(measured, "livingroom")
    assert call is not None, "the measured turn still escalates"
    assert "TurnOff" in call.tool, f"{measured!r} -> {call.tool}"
    assert call.args.get("area") == "Living Room", call.args

    # A statement about a THIRD person with no device still must not act.
    assert normalize_stt_verbs("он выключит") == "он выключит"


def test_a_past_tense_on_verb_is_repaired():
    """25.11.2026 10:39 UTC, living room. «Добби, включи свет» reached Whisper
    as 'Добби включил свет' — a past-tense verb, which RE_ON does not match.
    The router logged `complex_logic conf=0.84 verb_missing` and said
    «Не расслышала действие», leaving the lamp off. The OFF mirror
    «выключил» was not observed but is the same grammar slip one verb over.
    A question keeps its verb, as with the participle table."""
    from resolver import normalize_stt_verbs, resolve_action

    measured = "Добби включил свет"
    assert normalize_stt_verbs(measured) == "Добби включи свет"
    call = resolve_action(measured, "livingroom")
    assert call is not None, "the measured past-tense turn still escalates"
    assert "TurnOn" in call.tool, f"{measured!r} -> {call.tool}"
    assert call.args.get("area") == "Living Room", call.args

    assert normalize_stt_verbs("выключил свет") == "выключи свет"
    # A statement is still a statement when the user asks about it.
    assert normalize_stt_verbs("кто включил свет?") == "кто включил свет?"
    assert normalize_stt_verbs("он включил") == "он включил"


def test_dobbi_style_uses_the_speakers_honorific_and_leaves_llm_text_alone():
    """25.11.2026: «сэр» only for Alexander, «мэм» for Marina/Vlada, no address
    when the speaker is unknown. «Домовой» (not the name) keeps the third
    person without making the wake decoder hear its own address in every
    short reply. Arbitrary LLM sentences must pass through byte-for-byte."""
    from app import dobbi_style

    cases = {
        "Включаю.": "Домовой включил{h}!",
        "Выключаю.": "Домовой выключил{h}.",
        "Включила.": "Готово{h}. Домовой справился.",
        "Уже включено.": "Уже горит{h}. Домовой не трогал.",
        "В гостиной уже выключено.": "В гостиной уже погашено{h}. Домовой не трогал.",
        "Не получилось: устройство не переключилось.":
            "Домовой оплошал{h}. Устройство не переключилось.",
        "Простите, что-то пошло не так.":
            "Домовой расстроился{h}. Повторите, пожалуйста.",
        "Пытаюсь скачать.": "Домовой пытается скачать{h}.",
    }
    for src, expected in cases.items():
        assert dobbi_style(src, "сэр") == expected.format(h=", сэр"), src
        assert dobbi_style(src, "мэм") == expected.format(h=", мэм"), src
        assert dobbi_style(src, "") == expected.format(h=""), src

    long_llm = "Домовой посчитал, что в гостиной сейчас двадцать три градуса."
    assert dobbi_style(long_llm, "сэр") == long_llm


@pytest.mark.asyncio
async def test_dobbi_persona_selects_the_character_system_prompt(monkeypatch):
    """The second address gets its own chat persona without touching the
    deterministic action path (which never reads `persona`)."""
    import chat_proxy

    seen = {}

    async def _fake_stream(url, model, messages, api_key="", **kwargs):
        seen["messages"] = messages
        yield "Добби слушает! Всё сделаю, хозяин.", "neutral"

    monkeypatch.setattr(chat_proxy, "stream_sentences", _fake_stream)
    out = [s async for s, _ in chat_proxy.stream_chat(
        "что такое корень", persona="dobbi"
    )]
    assert out and seen["messages"][0]["content"] == chat_proxy.DOBBI_SYSTEM

    # Default stays the old assistant persona.
    [s async for s, _ in chat_proxy.stream_chat("что такое корень")]
    assert seen["messages"][0]["content"] == chat_proxy.CHAT_SYSTEM


def test_route_request_accepts_the_persona_field():
    import app as router_app
    req = router_app.RouteRequest(text="включи свет", persona="dobbi")
    assert req.persona == "dobbi"


def test_a_polite_imperative_off_verb_is_repaired():
    """24.11.2026 14:57 UTC living room: «выключи свет» was heard as
    «Тоби выключите свет.» — RE_OFF's word-boundary match misses the polite
    ending, the turn went to `verb_missing` and the lamp was not switched.
    """
    from resolver import normalize_stt_verbs, resolve_action

    measured = "Тоби выключите свет."
    assert normalize_stt_verbs(measured) == "Тоби выключи свет."
    call = resolve_action(measured, "livingroom")
    assert call is not None and "TurnOff" in call.tool, call and call.tool
    assert normalize_stt_verbs("выключите") == "выключите", "no device noun"


def test_the_parallel_future_on_verb_is_repaired_too():
    """The ON future was NOT observed (like the ON participle above) and is here
    because a one-sided repair looks finished and is not: «включу свет» would
    fail for exactly the same reason. Unmeasured, and labelled as such."""
    from resolver import normalize_stt_verbs, resolve_action

    assert normalize_stt_verbs("включу свет") == "включи свет"
    call = resolve_action("включу свет в гостиной", "livingroom")
    assert call is not None and "TurnOn" in call.tool, call and call.tool


def test_a_future_verb_without_a_device_noun_is_left_alone():
    """Same gate as every STT variant table: «выключу» is an ordinary Russian
    word about the speaker, and only a device sentence may be rewritten."""
    from resolver import normalize_stt_verbs

    for text in ("я выключу", "я включу завтра", "выключу когда вернусь"):
        assert normalize_stt_verbs(text) == text, f"{text!r} was rewritten"


def test_the_wake_tail_turn_2_transcript_resolves_to_the_last_verb():
    """Measured 16.11.2026 05:41:38 UTC, living room. The utterance buffer
    carries the wake word's tail in the pre-roll (vosk decodes that dump as
    'свет | выключи свет' — ONE spoken phrase «компьютер, выключи свет»), and
    Whisper rendered the tail as an extra «включи свет» ahead of the command.
    The old tie-break (`bool(RE_ON.search(t))`, "when both families appear, ON
    wins") read the FIRST verb and answered «В гостиной уже включено.» to an
    OFF command; the light went out 24 s later, by other hands."""
    from resolver import resolve_action

    measured = "включи свет выключи свет"
    call = resolve_action(measured, "livingroom")
    assert call is not None, f"{measured!r} escalates"
    assert "TurnOff" in call.tool, f"{measured!r} -> {call.tool}"
    assert call.args.get("area") == "Living Room", call.args


def test_the_reverse_order_resolves_to_the_last_verb_on():
    """Mirror guard: with the tail flipped the other way the command wins the
    same way. On the pre-fix tree this passed by accident (ON-wins happened to
    agree); it is here so no future tie-break can invert the rule."""
    from resolver import resolve_action

    call = resolve_action("выключи свет включи свет", "livingroom")
    assert call is not None and "TurnOn" in call.tool, call and call.tool


def test_a_single_verb_sentence_is_unaffected_by_the_last_verb_rule():
    from resolver import resolve_action

    for text, family in (("включи свет", "TurnOn"), ("выключи свет", "TurnOff")):
        call = resolve_action(text, "livingroom")
        assert call is not None and family in call.tool, (
            f"{text!r} -> {call and call.tool}"
        )


def test_the_media_power_direction_also_follows_the_last_verb():
    """Same tie-break at the media-power branch: the wake tail can manufacture
    the ON verb inside «включи коди выключи коди», and the command part is the
    OFF one. The old `RE_ON.search` read the first verb and would START
    playback on a stop command."""
    from resolver import MEDIA_POWER_OFF, MEDIA_POWER_ON, resolve_action

    call = resolve_action("включи коди выключи коди", "livingroom")
    assert call is not None, "the both-verb media phrase escalates"
    assert call.tool == f"media__{MEDIA_POWER_OFF}", call.tool

    mirror = resolve_action("выключи коди включи коди", "livingroom")
    assert mirror is not None and mirror.tool == f"media__{MEDIA_POWER_ON}", (
        mirror and mirror.tool
    )


@pytest.mark.asyncio
async def test_the_stt_repair_happens_before_the_classifier_decides(monkeypatch):
    """Normalising inside the resolver was not enough, and the failure is
    instructive: «куча свет» scored 0.75 (below the 0.85 gate, straight to L2, the
    resolver never consulted) while «выкл юч свет» scored 0.86 and took the
    deterministic path. The same defect, opposite outcome, decided by how close to
    the threshold the embedding happened to land. So the repair has to sit where
    the transcript enters, ahead of the classifier.

    Behavioural since wave 4.2 moved this into _classify_turn: the fake
    classifier must RECEIVE the repaired text, not the mangled one."""
    from types import SimpleNamespace

    import app as jev_router_app

    seen = {}

    async def _fake_classify(t):
        seen["text"] = t
        return SimpleNamespace(route="easy_action", confidence=0.9, reason="")

    monkeypatch.setattr(jev_router_app.classifier, "classify", _fake_classify)
    req = SimpleNamespace(room="", stream_name="livingroom", persona="")
    await jev_router_app._classify_turn(req, "куча свет")
    assert seen["text"] == "выключи свет", seen


def test_the_verbless_guard_is_wired_and_never_guesses():
    """24.11.2026: a device noun with no verb used to reach L2 with a note
    forbidding it to guess the direction. The note was prompt text and the
    model ignored it; the turn now stops at a deterministic clarification.

    Behavioural since wave 4.2: drive _preflight_turn directly — a verbless
    device phrase on complex_logic must set clarify_verb; a resolved
    easy_action route must not. (The clarification sentence itself is
    covered end-to-end by test_a_verbless_command_gets_a_short_clarification.)
    """
    from types import SimpleNamespace

    import app as jev_router_app

    req = SimpleNamespace(room="", stream_name="livingroom", session_id="p")
    out = jev_router_app._preflight_turn(
        req, "свет", "complex_logic", "low_confidence(0.75<0.85)", False
    )
    # Return order: ..., direct_download, clarify_verb, stt_suspect.
    assert out[-2] is True, "verbless device phrase did not set clarify_verb"

    out2 = jev_router_app._preflight_turn(
        req, "выключи свет", "easy_action", "", False
    )
    assert out2[-2] is False, "clarify_verb fired on a resolved action"


async def _drive_router(app, text, stream="livingroom"):
    return [
        json.loads(c.removeprefix("data: "))
        async for c in app._handle(app.RouteRequest(
            text=text, session_id="probe", stream_name=stream
        ))
    ]


@pytest.mark.asyncio
async def test_a_question_with_a_device_noun_reaches_hermes_not_the_verb_note(monkeypatch):
    """`_DEVICE_NOUN` contains «фильм» and «кофеварк», so these questions also
    look "verbless". They must NOT get «Не расслышала действие»; since 26.11
    an unresolved question goes UP to Hermes before the tool agent.
    """
    import app as jev_router_app

    reached = []

    async def _classify(*a, **k):
        return type("D", (), {"route": "complex_logic", "confidence": 0.5,
                              "reason": "probe"})()

    async def _worker(*a, **k):
        reached.append(True)
        yield {"type": "sentence", "text": "Ответ верхнего уровня."}

    async def _chat(*a, **k):
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    for text in ("какой фильм мы смотрели?", "как работает кофеварка?"):
        reached.clear()
        events = await _drive_router(jev_router_app, text)
        assert not reached, f"{text!r} was handed to L2"
        sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
        assert sentences == ["Ответ Гермеса."], (text, sentences)


@pytest.mark.asyncio
async def test_a_query_route_question_without_a_question_mark_goes_up(monkeypatch):
    """STT does not always keep the trailing «?». A leading question word is
    enough: the unresolved question goes to Hermes, not the verb clarification.
    """
    import app as jev_router_app

    reached = []

    async def _classify(*a, **k):
        return type("D", (), {"route": "complex_logic", "confidence": 0.5,
                              "reason": "query_resolver_ambiguous"})()

    async def _worker(*a, **k):
        reached.append(True)
        yield {"type": "sentence", "text": "Ответ верхнего уровня."}

    async def _chat(*a, **k):
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "какой фильм мы смотрели")
    assert not reached, "the query route was handed to L2"
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == ["Ответ Гермеса."], sentences


@pytest.mark.asyncio
async def test_a_verbless_command_still_short_circuits(monkeypatch):
    """Guard on the measured case: «компьютер, включи свет» arrived as «и свет».
    It has a device and no verb, no question shape — it must still get the one
    short clarification instead of burning L2 seconds and guessing a direction.
    """
    import app as jev_router_app

    reached = []

    async def _classify(*a, **k):
        return type("D", (), {"route": "complex_logic", "confidence": 0.5,
                              "reason": "probe"})()

    async def _worker(*a, **k):
        reached.append(True)
        yield {"type": "sentence", "text": "L2 должен был быть пропущен"}

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)

    events = await _drive_router(jev_router_app, "и свет")
    assert not reached, "a verbless command reached L2"
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == [jev_router_app._VERB_CLARIFY], sentences


# --- «ok» is not a device that moved, on the FAST path either (06.10.2026) ----
#
# Measured 06.10.2026 18:21 UTC on the kitchen:
#
#     router route=easy_action conf=0.92 text='включи кофеварку'
#     router speaking: 'Включила'
#     switch.coffemaker  off  last_changed=2026-10-06T13:14:53Z   <- hours old
#
# `switch.coffemaker` was `off`, the resolver produced it as the single target,
# HA accepted the call, and the room spoke a success. The verification
# `_touched_a_usable_entity()` existed — and existed precisely because of the
# measured lie of 04.10.2026 — but it was only wired into the BLIND path. The
# per-entity on/off fast path returned `call.speak_ok` on `ok and not fatal`
# without ever re-reading a state.


def test_the_onoff_fast_path_verifies_before_claiming_success():
    """The hole was one missing call, not a missing idea: the same rule already
    guarded the other path."""
    import app as jev_router_app
    import inspect

    src = inspect.getsource(jev_router_app._execute_action)
    # The fast path no longer calls `_confirm_on_off_moved`: it reads ONCE through
    # `confirm_on_off_one_read` and hands a `_PendingVerify` to the caller, which
    # is what makes the two-part answer possible. A grep for the old wrapper would
    # have gone on passing while the path it guarded had moved.
    assert "confirm_on_off_one_read" in src, (
        "the on/off fast path no longer reads the state back at all"
    )
    # The success return must be behind the verification, not adjacent to it.
    idx_call = src.index("confirm_on_off_one_read")
    idx_return = src.index("return call.speak_ok, None", idx_call)
    assert idx_return > idx_call, "speak_ok is returned before the verification"
    # And there must be an unverified branch, so a still-false claim escalates
    # with the real blocker instead of speaking it.
    assert "unverified_side_effect" in src


async def _moved_via_primitives(app, ids, want_on):
    """The deleted _confirm_on_off_moved wrapper's contract, via the settle
    primitives the fast path actually uses (wave 4.5): first read, then the
    shared-schedule settle; unmoved = everything not proved."""
    target = "on" if want_on else "off"
    moved, _unproven = await app.confirm_on_off_one_read(ids, target, delay=0)
    moved, _unproven = await app._settle_on_off(
        ids, target, moved, app.ONOFF_READ_DELAYS[1:]
    )
    return moved, [e for e in ids if e not in moved]


@pytest.mark.asyncio
async def test_a_device_that_did_not_move_is_reported_as_moved(monkeypatch):
    """The verification itself, against the measured failure: HA accepts, the
    relay stays exactly as it was."""
    import app as jev_router_app

    class _HA:
        def __init__(self, seq):
            self.seq = list(seq)
            self.calls = 0

        async def get_states(self, force=False):
            self.calls += 1
            return self.seq[min(self.calls - 1, len(self.seq) - 1)]

    still_off = [{"entity_id": "switch.coffemaker", "state": "off"}]
    monkeypatch.setattr(jev_router_app, "ha", _HA([still_off, still_off, still_off]))

    moved, unmoved = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], True)
    assert moved == [], "a relay that stayed off was reported as moved"
    assert unmoved == ["switch.coffemaker"]


@pytest.mark.asyncio
async def test_a_relay_that_answers_on_the_second_read_counts(monkeypatch):
    """A relay is not instantaneous, which is the whole reason for the retry —
    and a single instant read-back would have produced a false refusal.

    **Now measured by PHYSICS rather than by `state`**, because the state read is
    the echo (16.10.2026): the switch says `on` the moment HA accepts the call,
    while the appliance takes minutes. Here the switch says `on` immediately and
    the appliance only draws current on the second read — so a check that read
    the switch would have reported success on read #1, and a check that reads
    the wrong instrument reports it on read #2. Both must agree on the answer,
    and only the second is honest about WHY.
    """
    import app as jev_router_app

    class _HA:
        def __init__(self, seq):
            self.seq = list(seq)
            self.calls = 0

        async def get_states(self, force=False):
            self.calls += 1
            return self.seq[min(self.calls - 1, len(self.seq) - 1)]

    monkeypatch.setattr(
        jev_router_app, "ha",
        # The switch flips at once; the current arrives one read later.
        _HA([_switch_with_power("on", 0),
             _switch_with_power("on", 1074)]),
    )
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    moved, unmoved = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], True)
    assert moved == ["switch.coffemaker"], (
        "a relay that settled on the second read was refused"
    )
    assert unmoved == []


@pytest.mark.asyncio
async def test_a_device_that_went_the_OTHER_way_is_not_moved(monkeypatch):
    """The hole in the first version of the check, found by probing the LIVE
    router rather than trusting the unit tests: `before != now` was accepted as
    evidence of movement. For a binary on/off a change means the OPPOSITE of what
    was asked, and an entity missing from the registry reads as an empty state
    that therefore also "changed" — so both of these reported `moved`."""
    import app as jev_router_app

    class _HA:
        def __init__(self, states):
            self.states = states

        async def get_states(self, force=False):
            return self.states

    # Asked to turn OFF, still on: not reached.
    monkeypatch.setattr(jev_router_app, "ha", _HA(
        [{"entity_id": "switch.coffemaker", "state": "on"}]))
    moved, _ = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], False)
    assert moved == [], "a device left in the opposite state was called moved"

    # Absent from the registry entirely: nothing there could have moved.
    monkeypatch.setattr(jev_router_app, "ha", _HA(
        [{"entity_id": "switch.что-то_другое", "state": "on"}]))
    moved, unmoved = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], True)
    assert moved == [], "an entity absent from the registry was called moved"
    assert unmoved == ["switch.coffemaker"]

    # unavailable and unknown are equally not-reached.
    for bad in ("unavailable", "unknown"):
        monkeypatch.setattr(jev_router_app, "ha", _HA(
            [{"entity_id": "switch.coffemaker", "state": bad}]))
        moved, _ = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], True)
        assert moved == [], f"a {bad} device was called moved"


@pytest.mark.asyncio
async def test_a_device_already_in_the_requested_state_counts_as_reached(monkeypatch):
    """The user asked for a state, not for an event — «включи свет» with the lamp
    already on is satisfied, and the caller says so before ever reaching here.

    With a power sensor this is settled by the appliance's own consumption, so the
    echo cannot enter into it: the lamp is lit whether or not anyone just asked.
    """
    import app as jev_router_app

    class _HA:
        async def get_states(self, force=False):
            return _switch_with_power("on", 42)   # lit, 42 W

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)
    moved, _ = await _moved_via_primitives(jev_router_app, ["switch.coffemaker"], True)
    assert moved == ["switch.coffemaker"]


# --- «сними с паузы» was PAUSING, and «пауза» had no room (06.10.2026 20:10) ---
#
# Measured on the living-room camera, two commands in a row:
#
#     20:10:20 'иметь паузу'   -> media_pause on media_player.le_vlada  «Поставила на паузу»
#     20:10:40 'сними из паузы' -> media_target_ambiguous_or_absent — escalating
#
# Two separate faults, and the user described both: the router PAUSED when asked
# to unpause, and it picked a box in somebody else's bedroom and then asked where
# to pause.


def test_removing_the_pause_is_not_a_pause():
    """`\\bпауз\\w*` sat FIRST in RE_MEDIA, matched the bare stem inside «паузы», and
    the loop breaks on the first hit — so every unpause phrasing became a pause.
    Order IS the semantics here: resume phrases contain the word «паузы»."""
    from resolver import resolve_action

    for text in ("сними с паузы", "сними из паузы", "Сними с паузы гостиной",
                 "продолжай", "возобнови"):
        call = resolve_action(text, "livingroom")
        assert call is not None, f"{text!r} does not resolve at all"
        assert call.tool == "media__media_play", (
            f"{text!r} -> {call.tool}: the router PAUSED when asked to unpause"
        )


def test_a_bare_pause_still_pauses():
    """The reorder must not swallow the verb it was protecting."""
    from resolver import resolve_action

    for text in ("поставь на паузу", "пауза", "приостанови", "заморозь"):
        call = resolve_action(text, "livingroom")
        assert call is not None, f"{text!r} does not resolve at all"
        assert call.tool == "media__media_pause", f"{text!r} -> {call.tool}"


def test_a_bare_pause_carries_the_room_the_camera_is_in():
    """Measured: a bare «поставь на паузу» reached the router with
    `args={'service_data': {}}` — no area at all — so `_execute_media` guessed
    among four boxes and chose `media_player.le_vlada`, and the user was asked
    where to pause. The lights take the default area in the same breath
    (`{'domain': ['light'], 'area': 'Living Room'}`), so the asymmetry was here
    alone. "Pause whatever is playing near me" names exactly one player."""
    from resolver import resolve_action

    for room, area in (("livingroom", "Living Room"), ("kitchen", "Kitchen")):
        call = resolve_action("поставь на паузу", room)
        assert call is not None
        assert call.args.get("area") == area, (
            f"{room}: {call.args} — the camera's room was dropped, so the router "
            "guessed a player in someone else's bedroom"
        )


def test_the_relative_volume_case_still_drops_the_room():
    """The original reason for dropping it: «громче» said in a room is about a
    listener, not a claim about which player. That reasoning is untouched — the
    change is scoped to transport verbs."""
    from resolver import resolve_action

    call = resolve_action("громче", "kitchen")
    assert call is not None
    assert "area" not in call.args, (
        f"«громче» must not inherit the room as a player claim: {call.args}"
    )


# --- the on/off happy path was silent, so a false «Включила» was unauditable ---
#
# Kitchen 10.10.2026 11:51: «включи кофеварку» -> route=easy_action conf=0.92 ->
# `speaking: 'Включила'` in 0.32 s, and that was ALL the router logged. HA's own
# history showed `switch.coffemaker` still `off` for the whole window (the next
# change was at 11:54:20, by hand), and `switch.coffemaker_child_lock` never moved
# either. The word «кофеварка» resolves to BOTH, so a partial fan-out was speaking
# as a whole.
#
# Three changes, all about being able to tell afterwards what happened: the target
# list with its states, every per-call answer, and the read-back verdict including
# the entities that did NOT reach the target. A verdict that cannot be audited is
# the same class of problem as a verdict that is wrong.


# --- a partial on/off fan-out must never speak as a whole --------------------
#
# Kitchen 10.10.2026 11:51: «включи кофеварку» -> `speaking: 'Включила'` in
# 0.32 s, and that was ALL the router logged. HA's history showed
# `switch.coffemaker` still `off` for the whole window — the next change was
# 11:54:20, by hand — so the turn claimed a side effect that never happened, and
# nothing in the log recorded the targets, the per-call answers or the read-back.
#
# Two separate fixes are pinned here: the trace, and the refusal to speak for a
# partial fan-out. The partial case needs two entities that are NOT facets of each
# other — `dedupe_device_facets` drops `switch.coffemaker_child_lock` as a facet of
# `switch.coffemaker` (verified live), so the coffee maker alone cannot produce it.
# Two light relays can.


def _two_relays_stub_ha():
    return _DeadHA(
        states=[
            {"entity_id": "switch.living_room_light_swith_relay", "state": "off",
             "attributes": {"friendly_name": "living_room_light_swith Relay"}},
            {"entity_id": "switch.entrance_light_switch_relay", "state": "off",
             "attributes": {"friendly_name": "entrance_light_switch Relay"}},
        ],
        result={"ok": True, "claimed": [{"type": "entity",
                                         "id": "switch.living_room_light_swith_relay"}]},
    )


@pytest.mark.asyncio
async def test_a_partial_on_off_fan_out_never_speaks_as_a_whole():
    """One of two devices answering is not «Включила» for the devices the user
    named. A refusal that names what failed is recoverable; a success nobody can
    check is not."""
    mod = _router_app()
    _on_off_verdict = mod._on_off_verdict
    mod.ha = _two_relays_stub_ha()
    mod.find_action_targets = lambda states, areas, hint, area: [
        {"entity_id": "switch.living_room_light_swith_relay", "state": "off"},
        {"entity_id": "switch.entrance_light_switch_relay", "state": "off"},
    ]

    async def _only_one_reached(ids, target, delay=0.0):
        return [ids[0]], None

    # Stub the ONE-READ helper, not `_confirm_on_off_moved`: the fast path now
    # reads once and hands back a `_PendingVerify`. Stubbing the old wrapper tests
    # a function the path no longer calls — which is how a test stays green for
    # months while the thing it guarded has moved.
    mod.confirm_on_off_one_read = _only_one_reached

    outcome = await mod._execute_action(
        resolve_action("включи свет в гостиной", "livingroom")
    )
    sentence, err = outcome[0], outcome[1]

    assert err is None, f"a partial application must not surface as an error: {err}"
    assert sentence != "Включила", (
        "the room was told the whole command succeeded while half of it did not"
    )
    # It now answers in two parts: the acknowledgement goes out at once and the
    # verdict follows the settle.
    assert sentence == "Включаю."
    assert len(outcome) > 2 and outcome[2] is not None, (
        "a partial application must still be confirmed afterwards"
    )
    verdict = _on_off_verdict(*await outcome[2].settle())
    assert "не сработали" in verdict, f"the verdict must name what failed: {verdict!r}"
    assert "проверить нечем" not in verdict, (
        "a relay with no power sensor is still OBSERVABLE through its own state "
        "when a sibling sensor is absent — a partial fan-out must not be "
        "softened into «we could not check»"
    )


@pytest.mark.asyncio
async def test_a_full_on_off_fan_out_still_speaks_plain_success():
    """The partial case must not have broken the ordinary one."""
    mod = _router_app()
    _on_off_verdict = mod._on_off_verdict
    mod.ha = _two_relays_stub_ha()
    mod.find_action_targets = lambda states, areas, hint, area: [
        {"entity_id": "switch.living_room_light_swith_relay", "state": "off"},
        {"entity_id": "switch.entrance_light_switch_relay", "state": "off"},
    ]

    async def _all_reached(ids, target, delay=0.0):
        return list(ids), None

    mod.confirm_on_off_one_read = _all_reached

    outcome = await mod._execute_action(
        resolve_action("включи свет в гостиной", "livingroom")
    )
    sentence, err = outcome[0], outcome[1]

    assert err is None
    assert sentence == "Включила", f"got {sentence!r}"
    assert len(outcome) == 2, (
        "when the first read settles it, there is nothing to confirm afterwards — "
        f"a second «Включила» would be noise, got {outcome!r}"
    )


# --- the first read-back must be LATE: HA writes the state before physics does ---
#
# Measured 10.10.2026 on `switch.coffemaker`, with the user's explicit permission
# to toggle it:
#
#     t=+0.01  switch=on     power=1072 W
#     t=+0.26  switch=off    power=1072 W     <- HA already wrote the state
#     t=+0.77  switch=off    power=0 W        <- the physics agrees
#
# `switch.turn_on/off` updates the entity state OPTIMISTICALLY and `/api/states`
# serves it until the integration's next poll. The old schedule read at 0 / 0.25 /
# 0.5 s, i.e. entirely inside that window, so it was reading back the value HA
# had just written and calling it a side effect.


@pytest.mark.asyncio
async def test_the_read_back_waits_longer_than_the_optimistic_window(monkeypatch):
    """Asserted on the SCHEDULE, because that is the defect: a sub-second read
    cannot outlast a state HA writes before the device acts."""
    import inspect
    import re

    import app as jev_router_app

    # The first read is a named constant now, because the two-part answer needs to
    # happen part-way through the settle rather than after it.
    first = jev_router_app._FIRST_READ_S
    assert first >= 0.8, (
        f"the first read is at {first}s, inside the window in which HA's optimistic "
        f"state is still being served — measured divergence is 0.5 s (state at "
        f"+0.26 s, physics at +0.77 s)"
    )

    # And the retries must still back off, and must be explicit.
    src = inspect.getsource(jev_router_app._settle_on_off)
    m = re.search(r"delays\)|\(([^)]*)\)\n", src)
    assert "max(0.0, delay - prev)" in src, (
        "the retries must be spaced from the previous read, not from zero"
    )
    pending = inspect.getsource(jev_router_app._PendingVerify.settle)
    assert jev_router_app.ONOFF_READ_DELAYS[1:] == (1.5, 2.5, 3.5), (
        "the settle retries must be the shared schedule's tail "
        "(onoff_verify.ONOFF_READ_DELAYS, the same tuple the worker reads)"
    )
    assert "verify settled" in pending, (
        "the settle must log its own verdict — the first read is not the verdict"
    )


@pytest.mark.asyncio
async def test_a_device_that_moves_late_is_still_accepted(monkeypatch):
    """Moving the first read later must not turn slow relays into refusals — the
    retry exists precisely for that."""
    import app as jev_router_app

    calls = {"n": 0}

    class _HA:
        async def get_states(self, force=False):
            calls["n"] += 1
            # Nothing drawn on the first read, current on the second — a relay
            # that takes a moment, which the old schedule accepted at 0.25 s and
            # this must keep accepting.
            watts = 0 if calls["n"] == 1 else 1074
            return _switch_with_power("on", watts)

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    # The old _confirm_on_off_moved wrapper is gone (wave 4.5): the settle
    # primitives it wrapped are the test surface now.
    moved, _unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on", delay=0
    )
    moved, unmoved = await jev_router_app._settle_on_off(
        ["switch.coffemaker"], "on", moved,
        jev_router_app.ONOFF_READ_DELAYS[1:],
    )
    assert moved == ["switch.coffemaker"], (
        f"a relay that settled on the second read was refused: {unmoved}"
    )


# ---------------------------------------------------------------------------
# The read-back read our own request back. Measured 16.10.2026 on
# `switch.coffemaker`, twice, by hand:
#
#     16:16:20  switch.turn_on  -> HTTP 200 IMMEDIATELY
#     16:19:16  the appliance actually drew current      <- 2 min 56 s later
#     16:16:32  switch.turn_off -> HTTP 200 IMMEDIATELY
#     16:19:31  the current stopped                      <- 2 min 59 s later
#
# The router said «Включила» at 16:03:55 and «Выключила» at 16:04:07 for an
# appliance that ran 16:06:47-16:06:59. HA's recorder holds NO transition at
# 16:03:55 at all, so the value the read-back saw was the one HA writes
# OPTIMISTICALLY on accepting a call — our own request, echoed.
#
# These tests encode that: the state read must NOT be able to prove anything,
# and the power sensor must be the thing that decides.
# ---------------------------------------------------------------------------


def _off_call_for(text):
    """A call built by the REAL resolver, so `speak_ok` is the real phrase.

    Hand-writing a call object here would be a stub of a thing I have not read:
    the resolver is the authority on what a command looks like, and the whole
    point of this test is what happens to a genuine one.
    """
    return resolve_action(text, "device")


async def _no_sleep(_seconds):
    """Collapse the read-back schedule so a verification test costs no wall time.

    The delays are asserted separately, by source inspection: a test that really
    waited would be slow, and one that stubbed the wrong sleep would be green
    without testing anything.
    """
    return None


def _switch_with_power(switch_state, watts, device_class="power"):
    """The registry as HA serves it: a switch AND its paired power sensor.

    Deliberately keeps the switch in the OPTIMISTIC value (`switch_state`) while
    the appliance is physically elsewhere (`watts`) — that disagreement is the
    entire situation these tests exist for.
    """
    return [
        {"entity_id": "switch.coffemaker", "state": switch_state},
        {
            "entity_id": "sensor.coffemaker_power",
            "state": str(watts),
            "attributes": {"device_class": device_class, "unit_of_measurement": "W"},
        },
    ]


def test_a_power_sensor_is_paired_by_name_and_only_when_it_really_is_one():
    import app as jev_router_app

    states = _switch_with_power("on", 1074)
    assert jev_router_app._power_sensor_for("switch.coffemaker", states) == (
        "sensor.coffemaker_power"
    )
    # A same-named sensor that is NOT a power sensor must not be believed: a
    # wrong pairing means trusting a number about the wrong appliance.
    impostor = _switch_with_power("on", 5, device_class="voltage")
    assert jev_router_app._power_sensor_for("switch.coffemaker", impostor) is None
    # No sensor at all is None too — not a guess.
    assert jev_router_app._power_sensor_for("switch.coffemaker", [
        {"entity_id": "switch.coffemaker", "state": "on"}]) is None
    # Only switches get this treatment.
    assert jev_router_app._power_sensor_for("sensor.coffemaker_power", states) is None


def test_an_unreadable_power_sensor_is_no_opinion_not_success():
    import app as jev_router_app

    for bad in ("unknown", "unavailable", "", "not-a-number"):
        assert jev_router_app._physics_agrees(
            {"entity_id": "sensor.coffemaker_power", "state": bad}, "on"
        ) is None, f"{bad!r} was treated as evidence"
    assert jev_router_app._physics_agrees(None, "on") is None
    # A real reading is an opinion.
    assert jev_router_app._physics_agrees({"state": "1074"}, "on") is True
    assert jev_router_app._physics_agrees({"state": "0"}, "on") is False
    assert jev_router_app._physics_agrees({"state": "0"}, "off") is True
    assert jev_router_app._physics_agrees({"state": "1074"}, "off") is False


@pytest.mark.asyncio
async def test_the_optimistic_state_alone_can_no_longer_prove_a_move(monkeypatch):
    """THE regression test.

    The switch says `on` because HA wrote it there when it accepted our call;
    the appliance is drawing nothing. The old code read `state` and said
    «Включила» — the exact lie measured at 16:03:55 on 16.10.2026. Proving it
    requires the power sensor, and with one present the physics decides.
    """
    import app as jev_router_app

    class _HA:
        async def get_states(self, force=False):
            return _switch_with_power("on", 0)   # optimistic `on`, appliance off

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    moved, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on"
    )
    assert moved == [], (
        "the optimistic state was accepted as proof while the appliance drew "
        "0 W — this is the 16.10.2026 lie"
    )
    assert unproven == ["switch.coffemaker"], (
        "not yet drawing is not yet confirmed: the appliance takes 2 min 56 s "
        "and this read is at 2.5 s, so it must not be announced as a failure"
    )


@pytest.mark.asyncio
async def test_physics_confirms_a_move_the_state_could_have_faked(monkeypatch):
    import app as jev_router_app

    class _HA:
        async def get_states(self, force=False):
            return _switch_with_power("on", 1074)   # really drawing current

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    moved, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on"
    )
    assert moved == ["switch.coffemaker"]
    assert unproven is None


@pytest.mark.asyncio
async def test_a_device_with_no_power_sensor_is_reported_unproven_not_moved(
    monkeypatch,
):
    """Silence is not a movement, and it is not a failure either.

    With no instrument there is no verdict — so the room must be able to SAY
    that, instead of picking whichever of the two is less embarrassing.
    """
    import app as jev_router_app

    class _HA:
        async def get_states(self, force=False):
            return [{"entity_id": "switch.entrance_light_switch_relay",
                     "state": "on"}]

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_FIRST_READ_S", 0)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    moved, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.entrance_light_switch_relay"], "on"
    )
    assert moved == [], "an unverifiable read was reported as a movement"
    assert unproven == ["switch.entrance_light_switch_relay"], (
        "an unverifiable device must be reported apart from a failed one"
    )


def test_the_room_can_say_it_cannot_tell_either_way():
    """Three outcomes, not two. «Не получилось» for a device we could not even
    watch is a lie in the opposite direction, and this turn is the reason:
    HA accepted the call in 20 ms and the appliance acted 2 min 56 s later."""
    import app as jev_router_app

    v = jev_router_app._on_off_verdict(["switch.coffemaker"], [],
                                       unproven=["switch.relay"])
    assert v == "", (
        "an unwatchable device got a spoken verdict at all: measured 11.10.2026 "
        "18:38, the living-room relay acts 2 min 56 s after the call, so any "
        "second sentence here is a claim about a lamp that has not failed yet. "
        "The acknowledgement «Включаю.» was already spoken and is true"
    )
    assert "Не получилось" not in v
    # Proved: silence, because «Включила» was already spoken.
    assert jev_router_app._on_off_verdict(["switch.coffemaker"], []) == ""
    # Proved failure: still a failure.
    assert "Не получилось" in jev_router_app._on_off_verdict([], ["switch.coffemaker"])
    # Partial stays partial.
    assert "Частично" in jev_router_app._on_off_verdict(
        ["switch.a"], ["switch.b"], unproven=["switch.c"])


@pytest.mark.asyncio
async def test_a_two_minute_delay_does_not_produce_a_false_success(monkeypatch):
    """The measured field case, end to end through the fast path.

    `switch` flips to the target at once (optimistic), the appliance does not
    draw current for two minutes. The one-word answer must NOT come out.
    """
    import app as jev_router_app

    # `friendly_name` is REQUIRED here: `find_entity` runs before the room resolver
    # and a stub without it refuses with «Не нашла такого устройства». The real
    # entity's name is «coffeemaker», vendor spelling and all.
    mod = _router_app()
    mod.ha = _DeadHA(
        states=[
            {"entity_id": "switch.coffemaker", "state": "on",
             "attributes": {"friendly_name": "coffeemaker"}},
            {"entity_id": "sensor.coffemaker_power", "state": "0",
             "attributes": {"device_class": "power"}},
        ],
        result={"ok": True, "claimed": [{"type": "entity",
                                         "id": "switch.coffemaker"}]},
    )
    monkeypatch.setattr(mod, "_FIRST_READ_S", 0)
    monkeypatch.setattr(mod.asyncio, "sleep", _no_sleep)
    mod.find_action_targets = lambda states, areas, hint, area: [
        {"entity_id": "switch.coffemaker", "state": "off"},
    ]

    outcome = await mod._execute_action(
        _off_call_for("включи кофеварку"), "включи кофеварку"
    )
    sentence = outcome[0]
    assert sentence != "Включила", (
        "the room claimed success on an optimistic state with the appliance off"
    )
    assert sentence == "Включаю.", f"got {sentence!r}"
    assert len(outcome) > 2 and outcome[2] is not None, (
        "an unsettled device must still be confirmed afterwards"
    )


@pytest.mark.asyncio
async def test_the_read_back_consults_the_power_sensor(monkeypatch):
    """Behavioural version (13.12.2026): the read-back must consult the power
    sensor — the appliance took 2 min 56 s, so no sub-second read is past the
    optimistic window. State alone proves nothing; a sensor that has not
    started drawing yet is unproven, not a failure."""
    import app as jev_router_app

    class _HA:
        rows = []

        async def get_states(self, force=False):
            return list(self.rows)

    ha = _HA()
    monkeypatch.setattr(jev_router_app, "ha", ha)
    monkeypatch.setattr(jev_router_app.asyncio, "sleep", _no_sleep)

    ha.rows = _switch_with_power("on", 1074)
    reached, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on", delay=0
    )
    assert reached == ["switch.coffemaker"] and unproven is None

    ha.rows = _switch_with_power("on", 0)
    reached, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on", delay=0
    )
    assert reached == [] and unproven == ["switch.coffemaker"], (
        "a sensor that has not started drawing is unproven, not reached "
        "and not a failure"
    )

    ha.rows = [{"entity_id": "switch.coffemaker", "state": "on"}]
    reached, unproven = await jev_router_app.confirm_on_off_one_read(
        ["switch.coffemaker"], "on", delay=0
    )
    assert reached == [] and unproven == ["switch.coffemaker"], (
        "sensorless state==target is the optimistic echo: unproven"
    )


@pytest.mark.asyncio
async def test_an_unexposed_entity_is_not_a_fatal_error():
    """HA spells this in lower case; the check was upper-case.

    Measured 11.10.2026 14:24:13: the real relay call returned `ok=True`, the
    unexposed `switch.living_room_light_swith_network_led_switch` answered
    `No matching entities are exposed to the assistant`, and `"ASSISTANT" in et`
    was False — so a turn that had already succeeded was thrown away and
    escalated. A device that was never exposed is not a failure.
    """
    mod = _router_app()

    async def _ok(tool, args, rpc_id=1):
        return {"ok": True, "result": {}}

    async def _unexposed(tool, args, rpc_id=1):
        # The shape `ha_client.call_tool` really returns on failure — and
        # `_err_text` reads `error`/`raw` at the TOP level. A stub that parked
        # the message under `result` made `_err_text` answer "unknown", so the
        # branch under test was never reached: a green test asserting nothing,
        # which is the very mistake this test exists to catch.
        inner = {"error": (
            "Error calling tool: No matching entities are exposed to the "
            "assistant for this request")}
        return {"ok": False, "error": inner["error"], "raw": inner}

    calls = []

    async def _call_tool(name, args, rpc_id=1):
        calls.append(args.get("name"))
        if "network_led" in (args.get("name") or ""):
            return await _unexposed(name, args)
        return await _ok(name, args)

    mod.ha = type("HA", (), {
        "get_states": staticmethod(lambda force=False: _noop_states()),
        "get_entity_areas": staticmethod(lambda: _noop_areas()),
        "call_tool": staticmethod(_call_tool),
    })()
    # `get_states` is awaited by the code under test, so the stub must be a
    # coroutine function — a plain list here fails as a TypeError long before
    # the branch this test is about.
    async def _get_states(force=False):
        return _noop_states()
    mod.ha.get_states = _get_states
    # The targets must report `on`, or the "already in the requested state" branch
    # answers «В гостиной уже выключено.» and never reaches the call loop at
    # all — which is how the first version of this test passed on the BROKEN
    # code: green, and proving nothing about the branch it names.
    mod.find_action_targets = lambda states, areas, hint, area: [
        {"entity_id": "switch.living_room_light_swith_relay", "state": "on"},
        {"entity_id": "switch.living_room_light_swith_network_led_switch",
         "state": "on"},
    ]
    mod.confirm_on_off_one_read = _all_reached_ids

    outcome = await mod._execute_action(
        _off_call_for("выключи свет в гостиной"), "выключи свет в гостиной"
    )
    assert calls, (
        "the call loop never ran — this test was passing for the wrong reason, "
        "which is the exact failure it is written to catch"
    )
    assert "switch.living_room_light_swith_relay" in calls, (
        "the real device was never asked to switch: %r" % (calls,)
    )
    assert outcome[1] is None, (
        "an unexposed entity was treated as a fatal error and the turn was "
        "escalated even though the real device had already been switched: %r"
        % (outcome[1],)
    )


async def _noop_areas():
    return {}


def _noop_states():
    return [
        {"entity_id": "switch.living_room_light_swith_relay", "state": "on",
         "attributes": {"friendly_name": "living_room_light_swith Relay"}},
        {"entity_id": "switch.living_room_light_swith_network_led_switch",
         "state": "on",
         "attributes": {"friendly_name": "living_room_light_swith Network led switch"}},
    ]


async def _all_reached_ids(ids, target, delay=0.0):
    return list(ids), None


@pytest.mark.asyncio
async def test_an_unwatchable_device_is_re_read_when_the_answer_exists(monkeypatch):
    """The log must finally record what really happened.

    Measured 11.10.2026 18:38: `HassTurnOn` at 18:38:27.968 moved the living-room
    relay at 18:41:23 — 2 min 55 s. Every log ended at 2.5 s with the state still
    stale, so the real outcome was invisible and the room kept saying the device
    was unconfirmed for a lamp that was working.

    `_late_verify` re-reads at the moment `state` actually carries information
    about this command, and says so in the log. It must NOT speak: a verdict
    three minutes later arrives after the user has moved on.
    """
    import app as jev_router_app

    calls = []

    class _HA:
        async def get_states(self, force=False):
            # A plain counter, not a clock: what is under test is THAT the
            # re-read happens, and an import added for a timestamp would be one
            # more thing that can be missing when the test runs.
            calls.append(True)
            return [{"entity_id": "switch.living_room_light_swith_relay",
                     "state": "on"}]

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    # The DEFAULT has to be read before it is patched: the assertion below is
    # about the shipped value, and checking it after overwriting it with 0.01
    # asserts against my own test fixture. (First version of this test did
    # exactly that and failed for it.)
    real_delay = jev_router_app._LATE_VERIFY_S
    monkeypatch.setattr(jev_router_app, "_LATE_VERIFY_S", 0.01)

    p = jev_router_app._PendingVerify(
        ["switch.living_room_light_swith_relay"], {}, True, [],
    )
    p.unproven_at_settle = ["switch.living_room_light_swith_relay"]
    await p._late_verify()

    assert calls, "the late re-read never happened"
    assert real_delay >= 120, (
        f"the shipped re-read delay is {real_delay}s — it must be later than the "
        "player's 120 s sentinel timeout, or it races the end of the turn"
    )
    assert real_delay >= 150, (
        f"{real_delay}s does not cover the measured 2 min 56 s HA→device queue, "
        "so the re-read would still be reading a stale state"
    )


@pytest.mark.asyncio
async def test_a_real_lamp_is_not_refused_by_a_weaker_global_lookup():
    """Field case 11.10.2026 18:51: «выключи свет в прихожей» answered
    «Не нашла такого устройства» with `switch.entrance_light_switch_relay`
    sitting in area `Entrance`.

    The existence gate asked `find_entity` — a GLOBAL name lookup with no area
    and no domain — and refused when it came back empty, while
    `find_action_targets`, which knows the room, held the lamp throughout.

    That lookup is the weaker instrument by construction: for «свет» it finds
    nothing today, and for other words it lands on a same-named press-action
    button (`sensor.corridor1_light_switch_switch_press_action_switch`) rather
    than on a lamp. **It must not be able to veto the authoritative lookup.**
    """
    mod = _router_app()
    relay = {"entity_id": "switch.entrance_light_switch_relay", "state": "on",
             "attributes": {"friendly_name": "entrance_light_switch Relay"}}
    button = {
        "entity_id": "sensor.corridor1_light_switch_switch_press_action_switch",
        "state": "long_press",
        "attributes": {"friendly_name": "corridor1_light_switch switch press action"},
    }
    mod.ha = _DeadHA(
        states=[relay, button],
        result={"ok": True, "claimed": [{"type": "entity",
                                         "id": "switch.entrance_light_switch_relay"}]},
    )
    mod.find_action_targets = lambda states, areas, hint, area: [relay]
    mod.confirm_on_off_one_read = _all_reached_ids
    # **None — which is what the refusal actually requires.** The first version
    # of this test returned the button here, the same-named press action, and
    # therefore PASSED on the broken code: a truthy match does not trigger the
    # gate at all. The condition that refuses is "the global lookup found
    # NOTHING" while the area-scoped finder still holds the lamp.
    mod.find_entity = lambda states, hint, area, **kw: None

    outcome = await mod._execute_action(
        _off_call_for("выключи свет в прихожей"), "выключи свет в прихожей"
    )
    assert outcome[0] != "Не нашла такого устройства. Может, уточните название?", (
        "the room refused a lamp that is in the registry and in the named room, "
        "because a same-named button was what the global lookup happened to find"
    )
    assert outcome[1] is None, f"unexpected error: {outcome[1]!r}"


@pytest.mark.asyncio
async def test_a_device_that_is_absent_everywhere_is_still_refused(monkeypatch):
    """The other direction: a ghost device must NOT reach L2.

    The fix narrows the gate, it does not remove it — «включи кафеварку» with a
    STT typo was answered by a free model inventing a device (04.10.2026).
    """
    mod = _router_app()
    # NOT an empty state list: `_execute_action` skips the whole block when
    # `states` is empty (that is the "HA did not answer" path, refused for a
    # different reason). The ghost-device case is a registry that ANSWERS and
    # simply holds nothing for this word.
    mod.ha = _DeadHA(
        states=[{"entity_id": "light.wled", "state": "on",
                 "attributes": {"friendly_name": "wled"}}],
        result={"ok": True, "result": {}},
    )
    mod.find_action_targets = lambda states, areas, hint, area: []
    mod.find_entity = lambda states, hint, area, **kw: None

    outcome = await mod._execute_action(
        _off_call_for("выключи чайник"), "выключи чайник"
    )
    assert outcome[0] == "Не нашла такого устройства. Может, уточните название?", (
        "a device absent from the whole registry reached L2, where a free model "
        "will happily invent one"
    )


# ---------------------------------------------------------------------------
# Measured 13.10.2026 09:49, living room. The user said «выключи свет» and
# Whisper wrote it as TWO separate distortions in one utterance:
#
#     text='Цвет выключен'   route=complex_logic conf=0.60 -> L2, nothing spoken
#
#   * «свет» -> «Цвет» (colour): `_DEVICE_NOUN` has no «цвет», so the sentence
#     names no device at all;
#   * «выключи» -> «выключен»: a past participle instead of an imperative, and
#     `RE_OFF` matches `выключи|выключить|погаси|...` but not `выключен`.
#
# With neither a device nor a known verb the text cannot reach the on/off path at
# all — it is not a wrong action, it is no action. The same turn's sibling
# («Свет включи») went through at conf 0.92 and switched the relay.
#
# Both repairs are gated so that a STATEMENT about a light is not executed:
# a question mark blocks the participle mapping, and «цвет» counts as a device
# only inside that exact construction, which no sentence about paint produces.
# ---------------------------------------------------------------------------


def test_the_past_participle_of_the_off_verb_is_read_as_an_imperative():
    """`выключен` is what Whisper actually wrote. RE_OFF knows none of it."""
    from resolver import normalize_stt_verbs, resolve_action

    assert normalize_stt_verbs("свет выключен") == "свет выключи"
    assert normalize_stt_verbs("Свет выключен") == "Свет выключи"

    call = resolve_action("свет выключен", "livingroom")
    assert call is not None, "'свет выключен' still escalates instead of acting"
    assert "TurnOff" in call.tool, f"-> {call.tool}, expected TurnOff"


def test_the_past_participle_of_the_on_verb_is_read_as_an_imperative():
    """The same distortion on the ON side — 'включен' is what the log showed."""
    from resolver import normalize_stt_verbs, resolve_action

    assert normalize_stt_verbs("свет включен") == "свет включи"

    call = resolve_action("свет включен", "livingroom")
    assert call is not None, "'свет включен' still escalates instead of acting"
    assert "TurnOn" in call.tool, f"-> {call.tool}, expected TurnOn"


def test_asking_whether_the_light_is_on_does_not_switch_it():
    """The whole reason the mapping is gated: a question is not an order."""
    from resolver import normalize_stt_verbs

    for text in ("свет выключен?", "свет включен?", "Свет выключен ?"):
        assert normalize_stt_verbs(text) == text, (
            f"{text!r} was rewritten into a command — this is the exact error "
            f"the gate exists to prevent"
        )


def test_colour_is_a_device_only_inside_the_light_state_construction():
    """«цвет» is an ordinary Russian word (paint, colour). Mapping it anywhere
    would turn «переключи цвет» into a lamp command, so it is admitted only in
    the one construction Whisper actually produced."""
    from resolver import normalize_stt_verbs

    assert normalize_stt_verbs("Цвет выключен") == "Свет выключи"

    for text in ("переключи цвет", "какого цвета стены", "цвет обоев"):
        assert normalize_stt_verbs(text) == text, f"{text!r} was rewritten"


# --- manual light control vs. the motion automations ---------------------------
#
# Reported 14.10.2026: the corridor lamp is driven by a motion sensor, and someone
# working at a desk does not move enough, so the sensor decides the room is empty
# and switches the light off. «включи свет» must disarm that automation.
#
# The second half of that sentence — «выключи свет» must re-arm it — was wrong
# from the day it was written, and cost the lamp coming back every 40-80 s until
# 19.10.2026. The rule is not "re-arm the sensor", it is "disarm whatever would
# UNDO the command". See
# test_turning_the_light_off_disarms_the_automation_that_would_turn_it_back_on.

def _motion_automation_ha(relay_state="off", sensor_state="on", auto_state="on",
                        on_auto_state="on"):
    """A HA stub with one lamp, its two motion automations AND the sensor.

    The sensor is what decides when a manual override may end, and the
    automation's trigger names the DEVICE, not the entity — the trigger's
    `entity_id` is the device registry's hex id. So the stub answers
    `get_automation_config` and `device_entities` the way HA does.
    """

    class _HA:
        def __init__(self):
            self.services = []
            self.sensor_state = sensor_state
            self.areas = {
                "switch.corridor1_light_switch_relay": "Corridor",
                "automation.corridor2_light_off_2": "Corridor",   # "Corridor1 light OFF"
                "automation.corridor1_light_on": "Corridor",     # "Corridor1 light ON"
            }

        async def get_entity_areas(self):
            return dict(self.areas)

        async def get_states(self, force=False):
            return [
                {"entity_id": "switch.corridor1_light_switch_relay",
                 "state": relay_state, "attributes": {}},
                {"entity_id": "automation.corridor2_light_off_2",
                 "state": auto_state,
                 "attributes": {"friendly_name": "Corridor1 light OFF",
                                "id": "cfg-off"}},
                {"entity_id": "automation.corridor1_light_on",
                 "state": on_auto_state,
                 "attributes": {"friendly_name": "Corridor1 light ON",
                                "id": "cfg-on"}},
                {"entity_id": "binary_sensor.corridor1_move_sensor_occupancy",
                 "state": self.sensor_state, "attributes": {}},
            ]

        async def get_automation_config(self, config_id):
            return {"id": config_id,
                    "triggers": [{"type": "occupied", "device_id": "dev-corridor1"}]}

        async def device_entities(self, device_id):
            return [
                "sensor.corridor1_move_sensor_battery",
                "binary_sensor.corridor1_move_sensor_occupancy",
                "binary_sensor.corridor1_move_sensor_battery_low",
            ]

        async def call_service(self, domain, service, data):
            self.services.append((domain, service, data.get("entity_id", "")))
            return {"ok": True, "changed": [], "error": ""}

    return _HA()


@pytest.mark.asyncio
async def test_a_manual_command_records_the_override_and_its_sensor():
    """«выключи свет» disarms the "motion -> on" half and says WHEN it may come
    back: the occupancy sensor of THAT room."""
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _motion_automation_ha()
    mod.ha = ha
    mod._LIGHT_OVERRIDE.clear()
    await mod._tie_light_automation(
        ha.areas, ["switch.corridor1_light_switch_relay"], False
    )
    assert ("automation", "turn_off", "automation.corridor1_light_on") in ha.services, (
        "the sensor that would switch the light back on must stand down"
    )
    rec = mod._LIGHT_OVERRIDE["corridor1"]
    assert rec["sensor"] == "binary_sensor.corridor1_move_sensor_occupancy", (
        f"the override must name the sensor that ends it: {rec}"
    )
    assert "automation.corridor1_light_on" in rec["automations"]


@pytest.mark.asyncio
async def test_a_failed_tie_call_records_no_override():
    """W1.3 (13.12.2026): ha.call_service never raises — it returns ok=False.
    A tie that HA rejected must not be logged as disarmed, touched, or
    recorded as an override: the still-armed automation would switch the
    lamp back on 35 s later (the 19.10.2026 fault) while the log claims
    the opposite."""
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _motion_automation_ha()
    mod.ha = ha
    mod._LIGHT_OVERRIDE.clear()

    async def _reject(domain, service, data):
        ha.services.append((domain, service, data.get("entity_id", "")))
        return {"ok": False, "error": "http_500", "raw": "boom"}

    ha.call_service = _reject
    touched = await mod._tie_light_automation(
        ha.areas, ["switch.corridor1_light_switch_relay"], False
    )
    assert touched == [], f"a rejected tie was reported as applied: {touched}"
    assert mod._LIGHT_OVERRIDE == {}, (
        f"a rejected tie recorded an override the sensor will act on: "
        f"{mod._LIGHT_OVERRIDE}"
    )


@pytest.mark.asyncio
async def test_a_failed_restore_keeps_the_override_record():
    """W1.3: restore turn_on rejected by HA must keep the override record
    for the next watcher tick — popping it leaves the automation disarmed
    forever (the half-dead pair of 20.10.2026)."""
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _motion_automation_ha(sensor_state="off")
    mod.ha = ha
    mod._LIGHT_OVERRIDE.clear()
    await mod._tie_light_automation(
        ha.areas, ["switch.corridor1_light_switch_relay"], False
    )
    assert mod._LIGHT_OVERRIDE, "setup: the successful tie must record an override"

    async def _reject(domain, service, data):
        return {"ok": False, "error": "http_500", "raw": "boom"}

    ha.call_service = _reject
    restored = await mod._restore_light_automations_once()
    assert restored == []
    assert mod._LIGHT_OVERRIDE, (
        "a rejected restore popped the override record anyway — the "
        "automation stays disarmed with nobody left to hand it back"
    )


@pytest.mark.asyncio
async def test_the_disarmed_automation_comes_back_when_the_room_empties():
    """The 20.10.2026 complaint: after «выключи свет» the motion automation was
    half dead FOREVER and the sensor could not switch the light on any more.

    The manual command holds while somebody is in the room — the 19.10.2026
    report, «выключи» must not be cancelled 35 s later — and the automation
    goes back as soon as the room empties.
    """
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _motion_automation_ha()
    mod.ha = ha
    mod._LIGHT_OVERRIDE.clear()
    await mod._tie_light_automation(
        ha.areas, ["switch.corridor1_light_switch_relay"], False
    )
    ha.services.clear()

    # Somebody is still in the corridor: the manual command holds.
    assert await mod._restore_light_automations_once() == []
    assert ha.services == [], (
        "the sensor must not undo the manual command while the room is occupied"
    )

    # The room emptied: the automation goes back to the sensor.
    ha.sensor_state = "off"
    restored = await mod._restore_light_automations_once()
    assert restored == ["automation.corridor1_light_on"], (
        f"the automation must come back when the room empties: {restored}"
    )
    assert ("automation", "turn_on", "automation.corridor1_light_on") in ha.services
    assert not mod._LIGHT_OVERRIDE, "the override must be cleared once it ended"


@pytest.mark.asyncio
async def test_a_re_armed_automation_is_no_longer_overridden():
    """«включи свет» re-arms the "motion -> on" half, so it must not be listed
    as overridden any more — otherwise the watcher would re-arm it again later
    and the manual override would outlive its own reason."""
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _motion_automation_ha(on_auto_state="off")
    mod.ha = ha
    mod._LIGHT_OVERRIDE.clear()
    await mod._tie_light_automation(
        ha.areas, ["switch.corridor1_light_switch_relay"], True
    )
    assert ("automation", "turn_on", "automation.corridor1_light_on") in ha.services
    rec = mod._LIGHT_OVERRIDE.get("corridor1")
    if rec is not None:
        assert "automation.corridor1_light_on" not in rec["automations"], (
            "an automation that was just re-armed is not overridden"
        )


@pytest.mark.asyncio
async def test_the_satellite_room_narrows_the_light_targets():
    """«Включи свет» from the corridor1 camera switches corridor1's lamp ONLY.

    Measured 20.10.2026 12:46: the command reached
    `on/off HassTurnOn свет: 4 target(s)` — BOTH corridor lamps and both of
    their status LEDs — and disarmed the automations of BOTH rooms. The two
    corridor lamps share the HA area `Corridor` and are two different rooms
    with two different motion sensors, and the user said so: «должна включаться
    только corridor1_light_switch и его автоматизация отключаться, а
    corridor2_light_switch и его автоматизация — это другое помещение».
    """
    mod = _router_app()
    ha = _corridor_rooms_ha()
    mod.ha = ha
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    mod._LIGHT_OVERRIDE.clear()

    async def _reached(ids, target, delay=0.0):
        return list(ids), None

    mod.confirm_on_off_one_read = _reached

    call = resolve_action("включи свет", "camera-corridor1")
    assert call.area_source == "default", (
        "the room came from the satellite — that is what makes it the room"
    )
    outcome = await mod._execute_action(call, "включи свет", "camera-corridor1")
    assert outcome[1] is None, f"unexpected error: {outcome[1]!r}"
    called = [args.get("name") for _, args in ha.tools]
    assert called == ["switch.corridor1_light_switch_relay"], (
        f"only the lamp of the room the camera is in: {ha.tools}"
    )
    # And the automation of THAT room is the only one touched. The room is in
    # the ALIAS, not in the entity id: `automation.corridor2_light_off_2` is
    # aliased «Corridor1 light OFF» and belongs to corridor1.
    aliases = {
        "automation.corridor1_light_on": "Corridor1 light ON",
        "automation.corridor2_light_on": "Corridor2 light ON",
        "automation.corridor2_light_off": "Corridor2 light OFF",
        "automation.corridor2_light_off_2": "Corridor1 light OFF",
    }
    automation_calls = [e for _, _, e in ha.services]
    assert automation_calls, "the motion automation of the room must be disarmed"
    for eid in automation_calls:
        assert "Corridor1" in aliases.get(eid, eid), (
            f"the automation of the OTHER room must not be touched: "
            f"{eid} ({aliases.get(eid)})"
        )


@pytest.mark.asyncio
async def test_a_room_the_user_named_is_not_narrowed_by_the_satellite():
    """«Включи свет в гостиной» said from the corridor switches the LIVING ROOM
    lamp. The satellite's room narrows an ambiguous name; it never overrides a
    room the user named."""
    mod = _router_app()
    ha = _corridor_rooms_ha()
    mod.ha = ha
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)

    async def _reached(ids, target, delay=0.0):
        return list(ids), None

    mod.confirm_on_off_one_read = _reached

    call = resolve_action("включи свет в гостиной", "camera-corridor1")
    assert call.area_source == "explicit"
    outcome = await mod._execute_action(call, "включи свет в гостиной", "camera-corridor1")
    assert outcome[1] is None, f"unexpected error: {outcome[1]!r}"
    called = [args.get("name") for _, args in ha.tools]
    assert called == ["switch.living_room_light_swith_relay"], (
        f"the room the user named wins: {ha.tools}"
    )


def _corridor_rooms_ha():
    """Two corridor lamps in the SAME HA area, plus a living-room lamp.

    The two corridor lamps share the area `Corridor` and are two different
    rooms with two different motion sensors — that is the whole point of the
    20.10.2026 report, so the fixture reproduces that shape exactly.
    """

    class _HA:
        def __init__(self):
            self.tools = []
            self.services = []
            self.areas = {
                "switch.corridor1_light_switch_relay": "Corridor",
                "switch.corridor2_light_switch_relay": "Corridor",
                "switch.corridor1_light_switch_network_led_switch": "Corridor",
                "switch.corridor2_light_switch_network_led_switch": "Corridor",
                "switch.living_room_light_swith_relay": "Living Room",
                "automation.corridor1_light_on": "Corridor",
                "automation.corridor2_light_on": "Corridor",
                "automation.corridor2_light_off": "Corridor",
                "automation.corridor2_light_off_2": "Corridor",
            }

        async def get_entity_areas(self):
            return dict(self.areas)

        async def get_states(self, force=False):
            names = {
                "automation.corridor1_light_on": "Corridor1 light ON",
                "automation.corridor2_light_on": "Corridor2 light ON",
                "automation.corridor2_light_off": "Corridor2 light OFF",
                "automation.corridor2_light_off_2": "Corridor1 light OFF",
            }
            out = []
            for eid in self.areas:
                if eid.startswith("automation."):
                    out.append({"entity_id": eid, "state": "on",
                                "attributes": {"friendly_name": names[eid],
                                               "id": "cfg-" + eid}})
                else:
                    out.append({
                        "entity_id": eid, "state": "off",
                        "attributes": {
                            "friendly_name": eid.split(".", 1)[1].replace("_", " ")}
                    })
            return out

        async def get_automation_config(self, config_id):
            return {"id": config_id,
                    "triggers": [{"type": "occupied", "device_id": "dev-corridor1"}]}

        async def device_entities(self, device_id):
            return ["binary_sensor.corridor1_move_sensor_occupancy"]

        async def call_tool(self, name, args, rpc_id=1):
            self.tools.append((name, args))
            return {"ok": True,
                    "claimed": [{"type": "entity", "id": args.get("name", "")}]}

        async def call_service(self, domain, service, data):
            self.services.append((domain, service, data.get("entity_id", "")))
            return {"ok": True, "changed": [], "error": ""}

    return _HA()


def _automation_ha(relay_state="off", auto_state="on"):
    """A HA stub carrying one relay and the two automations beside it."""
    import asyncio

    class _HA:
        def __init__(self):
            self.services = []
            self.areas = {
                "switch.corridor1_light_switch_relay": "Corridor",
                "automation.corridor2_light_off_2": "Corridor",   # "Corridor1 light OFF"
                "automation.corridor1_light_on": "Corridor",     # "Corridor1 light ON"
                "automation.entrance_light_off": "Entrance",     # another room
            }

        async def get_entity_areas(self):
            return dict(self.areas)

        async def get_states(self, force=False):
            return [
                {"entity_id": "switch.corridor1_light_switch_relay",
                 "state": relay_state, "attributes": {}},
                {"entity_id": "automation.corridor2_light_off_2",
                 "state": auto_state,
                 "attributes": {"friendly_name": "Corridor1 light OFF"}},
                {"entity_id": "automation.corridor1_light_on",
                 "state": "on",
                 "attributes": {"friendly_name": "Corridor1 light ON"}},
                {"entity_id": "automation.entrance_light_off",
                 "state": "on",
                 "attributes": {"friendly_name": "Entrance light OFF"}},
            ]

        async def call_service(self, domain, service, data):
            # entity_id stays a STRING, as HA expects. Turning it into a tuple
            # here made the assertion compare against a tuple of characters and
            # fail on a call that had in fact been made correctly.
            self.services.append((domain, service, data.get("entity_id", "")))
            return {"ok": True, "changed": [], "error": ""}

    return _HA()


def test_turning_the_light_on_disarms_its_motion_automation():
    """The arm is the inverse of the lamp: on by hand means the sensor stands down."""
    import asyncio

    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _automation_ha()
    mod.ha = ha
    asyncio.run(
        mod._tie_light_automation(
            ha.areas, ["switch.corridor1_light_switch_relay"], True
        )
    )
    assert ("automation", "turn_off", "automation.corridor2_light_off_2") in ha.services, (
        "the lamp is on by hand, so the automation that would switch it off must "
        "be disarmed"
    )
    assert not any("corridor1_light_on" in e for _, _, e in ha.services), (
        "the motion-ON automation AGREES with a lamp the user just switched on, "
        "so it must be left armed and untouched"
    )
    assert not any("entrance" in e for _, _, e in ha.services), (
        "another room's automation must not be touched by a corridor command"
    )


def test_a_sensorless_relay_that_still_reads_the_old_value_is_never_a_failure():
    """The false «Не получилось», measured 19.10.2026 10:32 on the corridor:

        verify settled want=off moved=[] unmoved=['switch.corridor1_light_switch_relay']
        speaking: 'Не получилось: устройство не переключилось.'

    and both relays were `off` three minutes later, `last_changed` 10:35:54 and
    10:35:49 against a 10:32:31 call. The room contradicted the switch, in front
    of the user, about a command that had worked.

    The first version let a sensorless entity fall through to `unmoved` unless
    the state happened to already equal the target. `_on_off_verdict` has always
    answered `""` for an all-unproven read — the verdict was never the bug, the
    classification above it was.
    """
    import asyncio

    mod = _router_app()

    class _HA:
        async def get_states(self, force=False):
            return [{
                "entity_id": "switch.corridor1_light_switch_relay",
                "state": "on", "attributes": {},
            }]

        async def call_service(self, *a, **k):
            return {"ok": True, "changed": [], "error": ""}

    mod.ha = _HA()
    moved, unproven = asyncio.run(
        mod.confirm_on_off_one_read(
            ["switch.corridor1_light_switch_relay"], "off", delay=0.0
        )
    )
    assert moved == []
    assert unproven == ["switch.corridor1_light_switch_relay"], (
        "no power sensor means there is no instrument behind this entity, and a "
        "read that does not show the target is the ABSENCE of an observation, "
        "not an observation of failure — measured 2:55 and 2:56 on this relay"
    )
    # And that is what makes the room say nothing at all rather than complain.
    assert mod._on_off_verdict(moved, [], unproven) == ""


def test_a_power_sensor_that_contradicts_the_target_is_not_unproven():
    """The opposite direction, and the one that must not be softened.

    Where a sensor EXISTS and disagrees, something was observed. That is the
    only shape in which a refusal is supportable, and it must stay distinct
    from the sensorless case above.
    """
    import asyncio

    mod = _router_app()

    class _HA:
        async def get_states(self, force=False):
            return [
                {"entity_id": "switch.corridor1_light_switch_relay",
                 "state": "off", "attributes": {}},
                {"entity_id": "sensor.corridor1_power",
                 "state": "0", "attributes": {"device_class": "power",
                                               "unit_of_measurement": "W"}},
            ]

        async def call_service(self, *a, **k):
            return {"ok": True, "changed": [], "error": ""}

    mod.ha = _HA()
    moved, unproven = asyncio.run(
        mod.confirm_on_off_one_read(
            ["switch.corridor1_light_switch_relay"], "on", delay=0.0
        )
    )
    assert moved == [], "1072 W is not agreement with an `on` target"
    assert unproven is not None, (
        "a sensor that has not started drawing is still 'not yet observed' — "
        "the 2 min 56 s lag means it cannot be called a failure either"
    )


def test_turning_the_light_off_disarms_the_automation_that_would_turn_it_back_on():
    """The mirror of the ON case, and the one that was actually broken.

    Measured 19.10.2026 10:32, `camera-corridor1`, after a manual «выключи»
    whose light command succeeded and whose answer was «Не получилось»:

        10:32:31  automations ENABLED for manual control (the two OFF ones)
        10:45:48  corridor1 -> off      (the command, delivered)
        10:46:23  corridor1 -> on       <- 35 s later, by the sensor
        10:47:44  corridor1 -> off
        10:47:49  corridor1 -> on
        10:48:22  corridor1 -> off

    The command worked and the light came back every 40-80 s. The automations
    that turn it ON are `automation.corridor1_light_on` and
    `automation.corridor2_light_on`, and the old code could not have found them
    at all: it required the word "off" in the name and set
    `want_enabled = not want_on`, so on «выключи» it ENABLED the OFF automations
    and left the ON ones armed.
    """
    import asyncio

    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _automation_ha(auto_state="on")
    mod.ha = ha
    asyncio.run(
        mod._tie_light_automation(
            ha.areas, ["switch.corridor1_light_switch_relay"], False
        )
    )
    assert ("automation", "turn_off", "automation.corridor1_light_on") in ha.services, (
        "the sensor that turns this lamp back ON must be disarmed, or the "
        "user's «выключи» is undone within the minute"
    )
    assert not any(
        ("automation", "turn_on", e) in ha.services for _, _, e in ha.services
    ), (
        "«выключи» must not ENABLE anything: the automation that agrees with "
        "the lamp is simply left alone, never re-armed"
    )


def test_the_tie_is_off_by_default():
    """Not every room was asked for this. A flag that defaults to "do it
    everywhere" would silently disarm sensors nobody asked about."""
    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ()
    ha = _automation_ha()
    mod.ha = ha
    import asyncio

    asyncio.run(
        mod._tie_light_automation(ha.areas, ["switch.corridor1_light_switch_relay"], True)
    )
    assert ha.services == [], "with no rooms configured nothing may be called"


def test_an_automation_already_in_the_wanted_state_is_left_alone():
    """Otherwise every turn would re-issue the same call, and the log would
    claim work that was not needed."""
    import asyncio

    mod = _router_app()
    mod.LIGHT_AUTOMATION_ROOMS = ("corridor",)
    ha = _automation_ha(auto_state="off")   # already disarmed, lamp going on
    mod.ha = ha
    asyncio.run(
        mod._tie_light_automation(ha.areas, ["switch.corridor1_light_switch_relay"], True)
    )
    assert ha.services == []


# --- the default area table -------------------------------------------------
#
# Measured 14.10.2026 16:50:40: «включи свет» in camera-corridor1 reached HA with
# no Area at all, matched 9 devices across the whole house and escalated
# (`ambiguous_no_area: 9 targets`), while the same sentence from `livingroom` and
# `kitchen` worked. `entrance1` and `camera-corridor1` — the two NEWEST rooms —
# were simply absent from STREAM_DEFAULT_AREA, and nothing in the table can notice
# a room that was added without it.

LIVE_CAMERA_STREAMS = (
    "livingroom", "kitchen", "entrance1", "camera-corridor1", "balcony", "pantry",
)


def test_a_bare_verb_still_refuses_in_the_resolver_and_that_is_correct():
    """`resolve_action` must keep returning None for «выключи».

    The fix for the 19.10.2026 field case lives in `_handle`, NOT here, and
    putting it here was tried and reverted: inside the resolver the fallback
    fires before anything can tell an unknown DEVICE WORD from a sentence with
    no word at all, and «Выключи кашеварку» — the field case from 28.09.2026 —
    does not match `_DEVICE_NOUN`. It looked exactly like «выключи», and the
    fallback turned a coffee maker into a light.

    So this test is the regression guard for that revert: if someone puts the
    light fallback back inside `resolve_action`, this fails before the
    kitchen does.
    """
    assert resolve_action("выключи", "camera-corridor1") is None
    assert resolve_action("Выключи кашеварку.", "kitchen") is None
    assert resolve_action("а теперь выключи", "livingroom") is None


def test_the_bare_verb_fallback_is_the_last_thing_handle_tries():
    """`_handle` must reach for the room's lights only AFTER both of these
    have failed, and never when either says the sentence DID name something:

        10:17:37  Whisper OK: 'выключи'
        10:17:38  route=easy_action conf=0.97
        10:17:38  resolver ambiguous -> complex_logic: 'выключи'

    The audio path was clean — pip 0.55 s, utterance ended in 2.48 s via
    `pause` — and the turn still died there. The escalation was worse than
    slow: L2 spent nine steps and ~45k tokens on a bare verb and ended reading
    `media_player` in an unrelated room («владиная комната»), touching no
    light. Fifty seconds of monologue and no switch.
    """
    import app as jev_router_app

    # Since wave 4.2 the ordering lives inside _preflight_turn — that is
    # the unit the invariant is about now.
    src = inspect.getsource(jev_router_app._preflight_turn)
    borrow = src.find("borrowed = ")
    near = src.find("near = unresolved_hint(text)")
    lit = src.find('resolve_action(f"{text} свет"')
    assert borrow and near and lit, (
        "the borrow, the near-miss check and the light fallback must all be "
        f"present: borrow={borrow} near={near} light={lit}"
    )
    assert borrow < near < lit, (
        "order matters and is the whole guard: a follow-up must BORROW first "
        f"({borrow}), an unknown device word must be NAMED first ({near}), and "
        f"only a sentence that named nothing may reach the lights ({lit})"
    )
    # And both must be required, not merely present.
    tail = src[near:lit]
    assert "if not hint and not near and area_hint:" in tail, (
        "the fallback must be gated on all three: no borrowed device, no "
        "near-miss device word, and a known room"
    )


def test_every_live_camera_room_has_a_default_area():
    """The four rooms in `CAMERA_STREAMS`, asserted BY NAME.

    A test that only checked «the resolver can map some stream to some area»
    passes with two of four rooms missing, which is the state this was written
    against. Stream names are spelled out rather than imported from the compose
    file precisely so that adding a camera does not silently edit the test too.
    """
    from resolver import STREAM_DEFAULT_AREA

    missing = [s for s in LIVE_CAMERA_STREAMS if not STREAM_DEFAULT_AREA.get(s)]
    assert not missing, (
        f"эти комнаты живы, но у них нет Area по умолчанию: {missing} — команда без "
        "слова комнаты уйдёт в эскалацию"
    )


@pytest.mark.parametrize("stream", LIVE_CAMERA_STREAMS)
def test_a_roomless_light_command_carries_the_speakers_own_area(stream):
    """«включи свет» says nothing about rooms; the satellite's location is the
    only room information there is, so it has to become the Area."""
    call = resolve_action("включи свет", stream)
    assert call is not None, f"{stream}: команда не разрешилась"
    assert call.args.get("area"), (
        f"{stream}: команда без слов комнаты обязана нести Area самой комнаты, "
        "иначе 9 целей по всему дому и эскалация"
    )


def test_the_historical_corridor_stream_names_still_map():
    """The go2rtc streams were renamed on 11.10.2026 while the HA relays kept
    their ids, so both spellings have to keep working — a set holding only one of
    them fails silently, exactly as this table did."""
    from resolver import STREAM_DEFAULT_AREA

    for name in ("corridor1", "corridor2", "corridor"):
        assert STREAM_DEFAULT_AREA.get(name) == "Corridor", (
            f"{name} — историческое имя потока должно работать наравне с текущим"
        )


# --- knowledge questions: the missing ladder step (12.11.2026) ---------------
#
# Measured on the 08:51 kitchen turn: «Сколько будет город из трех» (STT
# mangle of «корень из трех») went easy_query -> complex_logic -> the tool
# agent burned 161.5 s / 6 steps / 69k tokens on a phantom media title, and
# WORKER_TIMEOUT killed the turn; the corridor mangle «только будет корень
# трех» (18:54) went low_confidence(0.19) -> complex_logic -> 343 s / 16
# steps -> NOTHING. Hermes answers the question in one sentence. The
# whitelist recognises exactly the observed question shapes; everything the
# house owns stays on the ladder.

def test_the_observed_knowledge_questions_are_recognised():
    assert knowledge_question("Сколько будет корень из трех")
    assert knowledge_question("что такое корень из трех")
    # «сколько» -> «только» is the second observed mangle of the same phrase
    assert knowledge_question("только будет корень трех")
    assert knowledge_question("Сколько будет 17 умножить на 4")


def test_home_questions_stay_on_the_ladder():
    """The chat brain cannot see the house: these are the turns L2 and the
    resolvers own today, and they must not move to Hermes."""
    assert not knowledge_question("Сколько выключателей в нашей гостиной")
    assert not knowledge_question("сколько времени")
    assert not knowledge_question("сколько будет времени")
    assert not knowledge_question("какая погода на завтра")
    assert not knowledge_question("сколько градусов на улице")


def test_device_sentences_never_reach_the_chat_brain():
    """The device-noun guard lives INSIDE knowledge_question, so a caller
    cannot forget it: «процент» is a home word too («сколько процентов
    заряда», «включи свет на 50 процентов»)."""
    assert not knowledge_question("включи свет на 50 процентов")
    assert not knowledge_question("сколько процентов заряда пылесоса")
    assert not knowledge_question("включи кофеварку")
    assert not knowledge_question("")


@pytest.mark.asyncio
async def test_the_knowledge_redirect_reaches_hermes_with_its_persona(monkeypatch):
    """A low-confidence knowledge question must reach Hermes FIRST with the
    knowledge persona — the 11.11 corridor turn burned 343 s in the worker.
    """
    import app as jev_router_app

    seen = []

    async def _classify(*a, **k):
        return _route_decision("complex_logic", 0.19, "low_confidence(0.19<0.85)")

    async def _worker(*a, **k):
        raise AssertionError("a knowledge question must not reach the worker")
        yield

    async def _chat(text, **kwargs):
        seen.append(kwargs)
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "что такое корень из трех")
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == ["Ответ Гермеса."], events
    assert seen and seen[0].get("expert") is True, seen
    assert seen[0].get("knowledge") is True, seen


def test_the_low_confidence_redirect_sits_before_the_verb_note():
    """The verb-missing note is written for L2 («НЕ угадывай направление»),
    so a turn that is about to leave for Hermes must not be annotated with
    it — and the note gates on route == complex_logic, which the redirect
    changes. The redirect has to come first.

    Since wave 4.2 the invariant is the orchestrator's call order:
    _classify_turn (which contains the redirect) must run before
    _preflight_turn (which computes the verb note) inside _handle."""
    import app as jev_router_app
    import inspect

    src = inspect.getsource(jev_router_app._handle)
    assert src.index("_classify_turn(req, text)") < src.index("_preflight_turn(")
    # And the redirect itself still lives in the classify phase.
    classify_src = inspect.getsource(jev_router_app._classify_turn)
    assert "knowledge_low_confidence" in classify_src
    assert "action_verb_missing" not in classify_src


def test_the_knowledge_persona_is_not_the_diagnostics_one():
    """EXPERT_SYSTEM is a smart-home DIAGNOSTICS persona («2-3 вероятные
    причины и один первый шаг проверки»); an answer to «что такое корень из
    трех» framed as a network outage diagnosis is nonsense. The knowledge
    escalation carries its own persona, and stream_chat accepts the switch.
    Read as text, not imported: the host has no aiohttp."""
    import os

    path = os.path.join(_ROUTER, "chat_proxy.py")
    src = open(path, encoding="utf-8").read()
    assert "KNOWLEDGE_SYSTEM" in src
    assert "knowledge: bool = False" in src
    diag_at = src.index("EXPERT_SYSTEM = (")
    know_at = src.index("KNOWLEDGE_SYSTEM = (")
    assert "диагностике" in src[diag_at:know_at], (
        "EXPERT_SYSTEM lost its diagnostics identity — which persona does "
        "the classifier's own expert verdict get now?"
    )
    assert "диагностике" not in src[know_at:], (
        "KNOWLEDGE_SYSTEM must not reuse the diagnostics framing"
    )


# --- a later command must not be read back as this command's failure -------
# Measured 25.11.2026 21:40/21:41 on the living room: HassTurnOn at 21:40:39.33
# moved the relay (`on` at 21:40:39.450406 in HA's recorder), then the user's
# «выключит свет» turned it `off` at 21:41:01.204291. The +185 s late verify
# saw `off` and logged "THE DEVICE NEVER MOVED" — a verdict about a state that
# a LATER command had changed, not about the ON call it was judging.


def _late_verify_pending(monkeypatch, jev_router_app, state, changed_after_s):
    eid = "switch.living_room_light_swith_relay"
    # Hand-built fixture from the measured field case: ON at 21:40:39.450406,
    # OFF at 21:41:01.204291 — 22 s apart, i.e. the state was changed by a
    # later command relative to the moment this verify was created. A plain
    # negative number is the control: nothing changed after our call.
    last_changed = datetime.fromtimestamp(
        time.time() + changed_after_s, tz=timezone.utc,
    ).isoformat()

    class _HA:
        async def get_states(self, force=False):
            return [{"entity_id": eid, "state": state,
                     "last_changed": last_changed}]

    monkeypatch.setattr(jev_router_app, "ha", _HA())
    monkeypatch.setattr(jev_router_app, "_LATE_VERIFY_S", 0.01)
    logs = []
    monkeypatch.setattr(
        jev_router_app.logger, "info",
        lambda msg, *a: logs.append(msg % a if a else msg),
    )
    p = jev_router_app._PendingVerify([eid], {}, True, [])
    return p, logs


@pytest.mark.asyncio
async def test_late_verify_does_not_condemn_a_device_a_later_command_changed(monkeypatch):
    import app as jev_router_app

    p, logs = _late_verify_pending(monkeypatch, jev_router_app, "off", 22.0)
    await p._late_verify()

    assert not any("THE DEVICE NEVER MOVED" in line for line in logs), logs
    assert any("later command" in line for line in logs), logs


@pytest.mark.asyncio
async def test_late_verify_still_condemns_a_device_that_never_changed(monkeypatch):
    import app as jev_router_app

    p, logs = _late_verify_pending(monkeypatch, jev_router_app, "off", -600.0)
    await p._late_verify()

    assert any("THE DEVICE NEVER MOVED" in line for line in logs), logs


def test_the_scale_mangle_is_not_a_tare_when_it_is_a_question():
    """23.11.2026: «обнулились» is an observed STT form of «обнули весы» and
    must keep working as a command. But «весы обнулились?» is a question about
    the scale's state, and `resolve_scale` checked tare before any question
    handling — so the router performed a real tare (Zero button) on it.
    """
    from resolver import resolve_scale

    # Command side: the three observed mangles and the explicit imperative all
    # still tare a loaded platform (the Zero button zeroes what is on it).
    for text in ("обнулились", "обнулились ты", "обнулились ли", "обнули весы"):
        call = resolve_scale(text)
        assert call is not None and call.kind == "tare", (text, call)

    # Question side: no side effect, and a weight question is still answered.
    for text in ("весы обнулились?", "обнулились весы?", "что весы обнулились?"):
        assert resolve_scale(text) is None, f"{text!r} performed a tare"
    assert resolve_scale("Сколько весит?").kind == "weight"


# --- 26.11.2026: a time question gets ONLY the clock, a date question ONLY the date ---
#
# The user's decision: «Сколько времени?» -> hours and minutes in 24-hour form,
# nothing else; «Какое сегодня число?» -> day, month and year, nothing else.
# The combined phrase stays for questions that ask both.


def test_time_and_date_questions_get_their_own_answer_mode():
    time_q = resolve_query("Сколько времени?", "device")
    assert time_q is not None and time_q.kind == "datetime"
    assert time_q.mode == "time", time_q

    date_q = resolve_query("Какое сегодня число?", "device")
    assert date_q is not None and date_q.kind == "datetime"
    assert date_q.mode == "date", date_q

    both = resolve_query("Какое сегодня число и сколько времени?", "device")
    assert both is not None and both.mode == "all", both

    for phrase in ("который час", "какое сейчас время"):
        q = resolve_query(phrase, "device")
        assert q is not None and q.mode == "time", (phrase, q)
    for phrase in ("какая дата", "дата сегодня"):
        q = resolve_query(phrase, "device")
        assert q is not None and q.mode == "date", (phrase, q)


def test_datetime_phrase_in_time_mode_has_no_date_or_weekday():
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 20, 23), "time")
    assert s == "Сейчас двадцать часов двадцать три минуты.", s
    assert not any(w in s for w in ("ноября", "пятница", "2026", "две тысячи"))
    assert not any(ch.isdigit() for ch in s)


def test_datetime_phrase_in_date_mode_has_no_time_or_weekday():
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 20, 23), "date")
    assert s == "Тринадцатое ноября две тысячи двадцать шестого года.", s
    assert not any(w in s for w in ("Сейчас", "двадцать часов", "пятница"))
    assert not any(ch.isdigit() for ch in s)


@pytest.mark.asyncio
@pytest.mark.parametrize("text,want,forbidden", [
    ("Сколько времени?", "Сейчас двадцать часов двадцать три минуты.",
     ("ноября", "пятница", "две тысячи")),
    ("Какое сегодня число?", "Тринадцатое ноября две тысячи двадцать шестого года.",
     ("Сейчас", "двадцать часов", "пятница")),
])
async def test_the_router_speaks_only_what_was_asked(monkeypatch, text, want, forbidden):
    """Wiring test: the app must pass the resolver's mode into _datetime_phrase.
    A resolver-only test would stay green if the call site dropped the mode.
    """
    import app as jev_router_app

    async def _classify(*a, **k):
        return type("D", (), {"route": "easy_query", "confidence": 0.9,
                              "reason": ""})()

    async def _call_tool(name, args):
        assert name == "llm__GetDateTime"
        return {"ok": True, "result": _dt_payload(13, 11, 2026, 20, 23)}

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app.ha, "call_tool", _call_tool)

    events = await _drive_router(jev_router_app, text)
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == [want], (text, sentences)
    assert not any(w in sentences[0] for w in forbidden), sentences


# --- 26.11.2026: the weekday question must be answered by L1, not lost in L2 ---
#
# «Какой сегодня день недели?» used to reach complex_logic(query_resolver_ambiguous),
# the worker produced NO sentence and NO lesson, and the user heard nothing —
# although the HA clock payload already carries "weekday". Teach the lower level.


def test_weekday_question_gets_its_own_answer_mode():
    for phrase in ("Какой сегодня день недели?", "Какой день недели?",
                   "Какой сегодня день?"):
        q = resolve_query(phrase, "device")
        assert q is not None and q.kind == "datetime", (phrase, q)
        assert q.mode == "weekday", (phrase, q)

    both = resolve_query("Какой день недели и сколько времени?", "device")
    assert both is not None and both.mode == "all", both


def test_datetime_phrase_in_weekday_mode_has_no_time_or_date():
    s = _datetime_phrase(_dt_payload(13, 11, 2026, 20, 23), "weekday")
    assert s == "Сегодня пятница.", s
    assert not any(w in s for w in ("ноября", "две тысячи", "двадцать часов"))
    assert not any(ch.isdigit() for ch in s)


def test_weekday_mode_without_a_weekday_in_the_payload_escalates():
    assert _datetime_phrase(_dt_payload(13, 11, 2026, 20, 23, weekday=""),
                            "weekday") is None


@pytest.mark.asyncio
async def test_the_router_answers_the_weekday_without_l2(monkeypatch):
    """Wiring: classifier -> easy_query -> resolver mode -> HA clock -> sentence.
    Stub the worker so a regression into complex_logic fails the test loudly.
    """
    import app as jev_router_app

    async def _classify(*a, **k):
        return type("D", (), {"route": "easy_query", "confidence": 0.9,
                              "reason": ""})()

    async def _call_tool(name, args):
        assert name == "llm__GetDateTime"
        return {"ok": True, "result": _dt_payload(13, 11, 2026, 20, 23)}

    async def _worker(*a, **k):
        raise AssertionError("the weekday question must not reach L2")

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app.ha, "call_tool", _call_tool)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)

    events = await _drive_router(jev_router_app, "Какой сегодня день недели?")
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == ["Сегодня пятница."], (events, sentences)


# --- 26.11.2026: an unanswered question must reach Hermes, not end in silence ---
#
# The standing rule: whatever the lower level cannot answer goes UP, and the
# upper level must answer it. A downward teaching instruction is desirable but
# secondary. complex_logic used to be a dead end when the worker spoke nothing.


def _route_decision(route, confidence, reason):
    return type("D", (), {"route": route, "confidence": confidence,
                          "reason": reason})()


@pytest.mark.asyncio
async def test_a_question_the_worker_cannot_answer_reaches_hermes(monkeypatch):
    import app as jev_router_app

    seen = []

    async def _classify(*a, **k):
        return _route_decision("complex_logic", 0.6, "probe")

    async def _worker(*a, **k):
        return
        yield  # make it an async generator that speaks nothing

    async def _chat(text, **kwargs):
        seen.append(kwargs)
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "как работает кофеварка?")
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == ["Ответ Гермеса."], events
    assert seen and seen[0].get("expert") is True, seen
    assert seen[0].get("knowledge") is True, seen


@pytest.mark.asyncio
async def test_a_silent_action_does_not_summon_hermes(monkeypatch):
    """The fallback is for QUESTIONS. A silent action must not produce speech."""
    import app as jev_router_app

    async def _classify(*a, **k):
        return _route_decision("complex_logic", 0.6, "probe")

    async def _worker(*a, **k):
        return
        yield

    async def _chat(*a, **k):
        raise AssertionError("an action must not fall back to Hermes")
        yield

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "включи кофеварку")
    assert not [e for e in events if e.get("type") == "sentence"], events


@pytest.mark.asyncio
async def test_a_question_never_reaches_the_worker(monkeypatch):
    """After the 26.11.2026 rule, a question L1 cannot resolve goes UP before
    the tool agent. Even a worker that WOULD have answered must not be called.
    """
    import app as jev_router_app

    async def _classify(*a, **k):
        return _route_decision("complex_logic", 0.6, "probe")

    async def _worker(*a, **k):
        raise AssertionError("a question must not be handed to the tool agent")
        yield

    async def _chat(*a, **k):
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "как работает кофеварка?")
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert sentences == ["Ответ Гермеса."], events


@pytest.mark.asyncio
async def test_an_ambiguous_question_goes_up_before_the_worker(monkeypatch):
    """The standing rule: if L1 cannot commit to a QUESTION, go UP first.
    Do not spend two minutes in a tool agent that returns nothing.
    """
    import app as jev_router_app

    worker_calls = []

    async def _classify(*a, **k):
        return _route_decision("complex_logic", 0.24, "ambiguous(0.24<0.55)")

    async def _worker(*a, **k):
        worker_calls.append(True)
        return
        yield

    async def _chat(text, **kwargs):
        yield "Ответ Гермеса.", ""

    monkeypatch.setattr(jev_router_app.classifier, "classify", _classify)
    monkeypatch.setattr(jev_router_app, "_run_worker", _worker)
    monkeypatch.setattr(jev_router_app.chat_proxy, "stream_chat", _chat)

    events = await _drive_router(jev_router_app, "как работает кофеварка?")
    sentences = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert not worker_calls, events
    assert sentences == ["Ответ Гермеса."], events


# --- 27.11.2026 02:00 MSK: Hermes streamed 5 sentences, then timed out ------
#
# `stream_chat` treated a post-content exception as "this target failed" and
# moved to the next model. The next one returned empty, so the user heard a
# partial answer and then 55 s of silence. Once a target has SPOKEN, failover
# must stop: keeping the answer is better than replacing it with nothing.


@pytest.mark.asyncio
async def test_failover_stops_after_the_first_spoken_sentence(monkeypatch):
    import chat_proxy

    seen = []

    async def _stream(url, model, messages, api_key="", **kwargs):
        seen.append(model)
        if model == "hermes-agent":
            yield "Первое предложение.", ""
            raise RuntimeError("stream died after real content")
        yield "Фолбэк.", ""

    monkeypatch.setattr(chat_proxy, "stream_sentences", _stream)
    out = [s async for s, _ in chat_proxy.stream_chat("тест", expert=True,
                                                     knowledge=True)]
    assert out == ["Первое предложение."], out
    assert seen == ["hermes-agent"], seen


@pytest.mark.asyncio
async def test_failover_shares_one_total_budget(monkeypatch):
    """W2.2 (13.12.2026): the 90 s CHAT_TOTAL_TIMEOUT was PER TARGET, so
    failover doubled it to ~180 s against config's stated promise. One
    deadline per stream_chat call; the second target gets the remainder."""
    import asyncio as _aio
    import chat_proxy

    budgets = []

    async def _stream(url, model, messages, api_key="", **kwargs):
        budgets.append(kwargs.get("total_timeout"))
        if model == "hermes-agent":
            await _aio.sleep(0.3)
            raise RuntimeError("slow then dead")
        yield "Фолбэк.", ""

    monkeypatch.setattr(chat_proxy, "stream_sentences", _stream)
    monkeypatch.setattr(chat_proxy.config, "CHAT_TOTAL_TIMEOUT", 5.0)
    out = [s async for s, _ in chat_proxy.stream_chat("тест", expert=True,
                                                     knowledge=True)]
    assert out == ["Фолбэк."], out
    assert budgets[0] == pytest.approx(5.0)
    assert budgets[1] < budgets[0] - 0.2, (
        f"second target got a fresh budget: {budgets}"
    )


@pytest.mark.asyncio
async def test_failover_never_starts_past_the_deadline(monkeypatch):
    import asyncio as _aio
    import chat_proxy

    seen = []

    async def _stream(url, model, messages, api_key="", **kwargs):
        seen.append(model)
        await _aio.sleep(0.4)
        raise RuntimeError("ate the whole budget")
        yield  # unreachable — makes this an async generator like the real one

    monkeypatch.setattr(chat_proxy, "stream_sentences", _stream)
    monkeypatch.setattr(chat_proxy.config, "CHAT_TOTAL_TIMEOUT", 0.25)
    out = [s async for s, _ in chat_proxy.stream_chat("тест", expert=True,
                                                     knowledge=True)]
    assert out == []
    assert seen == ["hermes-agent"], (
        f"a second target started after the budget expired: {seen}"
    )


@pytest.mark.asyncio
async def test_failover_still_runs_when_nothing_was_spoken(monkeypatch):
    import chat_proxy

    seen = []

    async def _stream(url, model, messages, api_key="", **kwargs):
        seen.append(model)
        if model == "hermes-agent":
            raise RuntimeError("no content")
        yield "Фолбэк.", ""

    monkeypatch.setattr(chat_proxy, "stream_sentences", _stream)
    out = [s async for s, _ in chat_proxy.stream_chat("тест", expert=True,
                                                     knowledge=True)]
    assert out == ["Фолбэк."], out
    assert seen == ["hermes-agent", chat_proxy.config.OMNIROUTE_COMBO], seen


def test_math_without_a_question_marker_is_knowledge():
    """Field texts 27.11: both were spoken without «?» and without a lead word."""
    assert knowledge_question("шесть в квадрате")
    assert knowledge_question("два процента четырех тысяч")
    assert knowledge_question("умножь три на четыре")
    assert knowledge_question("подели сто на пять")


def test_home_math_stays_on_the_home_ladder():
    """Broadening the math vocabulary must not steal device questions."""
    assert not knowledge_question("включи свет на 50 процентов")
    assert not knowledge_question("сколько процентов заряда пылесоса")
    assert not knowledge_question("нагрей воду до ста градусов")


def test_strip_wake_words_leaves_only_the_command():
    """A bare wake word is a wake, not a request: stripping it to nothing is
    what lets the router answer instantly instead of spending a minute in
    L2/L3 (measured 21.12.2026: 87 s on a lone «компьютер»)."""
    assert strip_wake_words("Компьютер.") == ""
    assert strip_wake_words("домовой!") == ""
    assert strip_wake_words("Добби, ты тут?") == "ты тут"
    assert strip_wake_words("компьютер, включи свет") == "включи свет"
    assert strip_wake_words("включи свет") == "включи свет"
