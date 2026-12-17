"""Valetudo zone cache: cold start, malformed file, atomic refresh, zone lookup."""

import asyncio
import json
import os
import sys

import pytest

_ROUTER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "jev-router")
)
sys.path.insert(0, _ROUTER)

import vacuum_zones  # noqa: E402


@pytest.fixture
def cache_path(tmp_path, monkeypatch):
    p = tmp_path / "vacuum_zones.json"
    monkeypatch.setattr(vacuum_zones, "CACHE_PATH", str(p))
    return p


def test_missing_cache_uses_baked_fallback(cache_path):
    state = vacuum_zones.load()
    assert state["source"] == "baked"
    assert {s["id"] for s in state["segments"]} == {
        "16", "17", "18", "19", "20", "21",
    }


def test_malformed_cache_falls_back(cache_path):
    cache_path.write_text("{not-json", encoding="utf-8")
    state = vacuum_zones.load()
    assert state["source"] == "baked"
    assert len(state["segments"]) == 6


def test_apply_writes_atomic_json(cache_path):
    segs = [{"id": "99", "name": "Test", "area": "Test Room"}]
    state = vacuum_zones.apply(segs, "valetudo")
    assert state["source"] == "valetudo"
    assert json.loads(cache_path.read_text(encoding="utf-8"))["segments"] == segs


def test_zone_for_area_uses_aliases(cache_path):
    vacuum_zones.load()
    assert vacuum_zones.zone_for_area("Kitchen")["id"] == "17"
    assert vacuum_zones.zone_for_area("кухня")["id"] == "17"


def test_no_zone_room_refuses(cache_path):
    vacuum_zones.load()
    assert vacuum_zones.zone_for_area("Balcony") is None
    msg = vacuum_zones.refusal_for("пусть робот уберется на балконе", "Balcony")
    assert "Balcony" in msg


def test_refresh_failure_keeps_state(cache_path, monkeypatch):
    before = vacuum_zones.load()

    async def boom(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(vacuum_zones, "fetch_segments", boom)
    after = asyncio.run(vacuum_zones.refresh())
    assert after == before


def test_refresh_replaces_segments(cache_path, monkeypatch):
    vacuum_zones.load()

    async def fresh(*a, **k):
        return [{"id": "77", "name": "Kitchen", "metaData": {}}]

    monkeypatch.setattr(vacuum_zones, "fetch_segments", fresh)
    after = asyncio.run(vacuum_zones.refresh())
    assert [s["id"] for s in after["segments"]] == ["77"]
    assert after["source"] == "valetudo"


@pytest.mark.asyncio
async def test_lifespan_starts_and_cancels_zone_refresh(monkeypatch):
    import app as router_app

    started = []
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def fake_start(interval_s=3600):
        started.append(interval_s)
        return future

    async def noop(*a, **k):
        return None

    async def zero(*a, **k):
        return 0

    monkeypatch.setattr(router_app.vacuum_zones, "start_refresh", fake_start)
    monkeypatch.setattr(router_app.classifier, "start_warmup", lambda: None)
    monkeypatch.setattr(router_app.memory, "ensure_collections", noop)
    monkeypatch.setattr(router_app.lessons, "ensure_collection", noop)
    monkeypatch.setattr(router_app.lessons, "refresh", zero)
    monkeypatch.setattr(router_app, "_restore_light_automations", noop)
    monkeypatch.setattr(router_app.classifier.embedder, "close", noop)
    monkeypatch.setattr(router_app.ha, "close", noop)

    async with router_app.lifespan(router_app.app):
        pass

    assert started == [3600]
    assert future.cancelled() is True


def _reset_zone_map():
    vacuum_zones._set_state(vacuum_zones.BAKED_SEGMENTS, "baked")


def test_robot_uberetsya_kukhnya_goes_straight_to_clean_area():
    import resolver

    _reset_zone_map()
    call = resolver.resolve_action("пусть робот уберется на кухне", "kitchen")
    assert call is not None
    assert call.tool == "vacuum__HassVacuumCleanArea"
    assert call.args.get("area") == "Kitchen"


def test_uberitsya_form_is_not_stt_suspect():
    import resolver

    _reset_zone_map()
    assert resolver.is_unrecognised_utterance("пусть робот убирается на кухне") is False


def test_no_zone_room_refuses():
    import resolver

    _reset_zone_map()
    call = resolver.resolve_action("пусть робот уберется на балконе", "kitchen")
    assert call is not None
    assert call.tool == "__refuse__"
    assert "Balcony" in call.args["text"]


def test_named_room_beats_the_stream_default():
    import resolver

    _reset_zone_map()
    call = resolver.resolve_action("пусть робот уберется в гостиной", "kitchen")
    assert call is not None
    assert call.tool == "vacuum__HassVacuumCleanArea"
    assert call.args.get("area") == "Living Room"


def test_vacuum_request_needs_a_vacuum_action_not_just_the_word_robot():
    import resolver

    _reset_zone_map()
    assert resolver.is_vacuum_request("пусть робот уберется на кухне") is True
    assert resolver.is_vacuum_request("робот сломался") is False
    assert resolver.is_vacuum_request("убери робота со стола") is False


def test_vacuum_preflight_beats_the_classifier():
    import resolver

    _reset_zone_map()
    call = resolver.vacuum_preflight("пусть робот уберется на кухне", "kitchen")
    assert call is not None
    assert call.tool == "vacuum__HassVacuumCleanArea"
    assert resolver.vacuum_preflight("робот сломался", "kitchen") is None


def test_action_verb_missing_does_not_flag_a_vacuum_command():
    import resolver

    assert resolver.action_verb_missing("пусть робот уберется на кухне") is False


@pytest.mark.asyncio
async def test_route_intercepts_vacuum_before_the_classifier(monkeypatch):
    from types import SimpleNamespace

    import app as router_app

    _reset_zone_map()
    classified = []

    async def fake_classify(text):
        classified.append(text)
        return SimpleNamespace(route="complex_logic", confidence=0.0, reason="ambiguous")

    async def fake_execute(call, text, stream):
        return "Запустила уборку", None

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(router_app.classifier, "classify", fake_classify)
    monkeypatch.setattr(router_app, "_execute_action", fake_execute)
    monkeypatch.setattr(router_app.history, "block", lambda *a: "")
    monkeypatch.setattr(router_app.history, "last_text", lambda *a: "")
    monkeypatch.setattr(router_app.history, "push", lambda *a: None)
    monkeypatch.setattr(router_app.memory, "save_turn", noop)

    req = router_app.RouteRequest(
        text="пусть робот уберется на кухне", stream_name="kitchen"
    )
    events = []
    async for ev in router_app._handle(req):
        events.append(json.loads(ev.removeprefix("data: ").strip()))

    routes = [e for e in events if e.get("type") == "route"]
    assert routes[0]["route"] == "easy_action"
    assert classified == []
