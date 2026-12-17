"""W1.1 (13.12.2026 review): L1 and L2 must judge on/off identically.

Router semantics win, because they are the measured ones: a state read is
HA's own optimistic write echoed back, so a sensorless entity can never be
`reached` on state alone — it is `unproven`. The worker used to mark it
reached, which is the exact lie L1 was built to refuse. One shared judge
and one shared read schedule live in onoff_verify.py (byte-identical in
both service images); these tests pin both copies to it behaviourally.
"""

import importlib.util
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_WORKER = os.path.join(_ROOT, "modules", "cascade", "smolagents-worker")
_ROUTER = os.path.join(_ROOT, "modules", "cascade", "jev-router")
for _p in (_WORKER, _ROUTER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ha_match  # noqa: E402
from ha_match import confirm_on_off_verdict  # noqa: E402
import onoff_verify  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sensorless_state_match_is_unproven_not_reached(monkeypatch):
    monkeypatch.setattr(ha_match._time, "sleep", lambda _s: None)
    rows = [{"entity_id": "switch.relay", "state": "on"}]
    reached, unproven = confirm_on_off_verdict(
        ["switch.relay"], "on", lambda: rows
    )
    assert reached == [], "state alone proves nothing without a power sensor"
    assert unproven == ["switch.relay"]


def test_shared_judge_agrees_in_both_copies():
    router_copy = _load(os.path.join(_ROUTER, "onoff_verify.py"), "onoff_router_copy")
    worker_copy = _load(os.path.join(_WORKER, "onoff_verify.py"), "onoff_worker_copy")
    rows = [
        {"entity_id": "switch.coffeemaker", "state": "on"},
        {"entity_id": "sensor.coffeemaker_power", "state": "1031",
         "attributes": {"device_class": "power"}},
        {"entity_id": "switch.relay", "state": "on"},
    ]
    for mod in (router_copy, worker_copy):
        assert mod.judge_onoff_entity("switch.coffeemaker", "on", rows) == "reached"
        assert mod.judge_onoff_entity("switch.relay", "on", rows) == "unproven"
        assert mod.judge_onoff_entity("switch.absent", "on", rows) == "absent"
        assert mod.judge_onoff_entity("switch.coffeemaker", "off", rows) == "unproven"


def test_shared_facet_predicate_agrees_in_both_copies():
    """Wave 4.4: facet semantics used to differ per service (router:
    prefix + network_led/status_led substrings; worker: token set).
    One predicate in onoff_verify, byte-identical in both images."""
    router_copy = _load(os.path.join(_ROUTER, "onoff_verify.py"), "onoff_router_facet")
    worker_copy = _load(os.path.join(_WORKER, "onoff_verify.py"), "onoff_worker_facet")
    cases = {
        "switch.coffemaker_child_lock": True,
        "switch.corridor1_light_switch_network_led_switch": True,
        "switch.x_status_led": True,
        "switch.x_reset_switch": True,
        "switch.x_indicator": True,
        "light.wled_living_room": False,  # substring guard: "led" inside WLED is not a token
        "switch.living_room_light_swith_relay": False,
        "switch.coffemaker": False,
    }
    for mod in (router_copy, worker_copy):
        for eid, want in cases.items():
            assert mod.is_device_facet(eid) is want, (eid, want)


def test_one_shared_read_schedule():
    router_copy = _load(os.path.join(_ROUTER, "onoff_verify.py"), "onoff_router_sched")
    worker_copy = _load(os.path.join(_WORKER, "onoff_verify.py"), "onoff_worker_sched")
    assert router_copy.ONOFF_READ_DELAYS == worker_copy.ONOFF_READ_DELAYS
    assert router_copy.ONOFF_READ_DELAYS == (0.8, 1.5, 2.5, 3.5)
    assert onoff_verify.ONOFF_READ_DELAYS == router_copy.ONOFF_READ_DELAYS


def test_worker_reads_the_whole_shared_schedule_when_nothing_is_proved(monkeypatch):
    monkeypatch.setattr(ha_match._time, "sleep", lambda _s: None)
    calls = {"n": 0}

    def feed():
        calls["n"] += 1
        return [{"entity_id": "switch.relay", "state": "off"}]

    reached, unproven = confirm_on_off_verdict(["switch.relay"], "on", feed)
    assert reached == []
    assert unproven == ["switch.relay"]
    assert calls["n"] == len(onoff_verify.ONOFF_READ_DELAYS)
