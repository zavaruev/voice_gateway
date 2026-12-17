"""W1.2 (13.12.2026 review): media_control must not report success when
every post-call snapshot failed. HA accepting the service call is not the
box having done it — unverifiable is a failure the model must hear, the
same rule the router's _execute_media already applies.

Runs only where smolagents is installed (the worker image / a container
with it pip-installed); skips on the plain gateway test image.
"""

import os
import sys

import pytest

pytest.importorskip("smolagents")

_WORKER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "smolagents-worker")
)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

import tools  # noqa: E402

_FN = getattr(tools.media_control, "func", tools.media_control)
_ROW = {
    "entity_id": "media_player.le_test",
    "state": "playing",
    "attributes": {"volume_level": 0.5, "friendly_name": "LE-test"},
}


def _setup(monkeypatch, snapshot):
    monkeypatch.setattr(tools, "_raw_registry", lambda: ([dict(_ROW)], {}))
    monkeypatch.setattr(tools, "resolve_media_targets", lambda *a, **k: [dict(_ROW)])
    monkeypatch.setattr(tools, "_http_json", lambda *a, **k: {})
    monkeypatch.setattr(tools, "_entity_snapshot", lambda eid: snapshot())
    monkeypatch.setattr(tools.time, "sleep", lambda _s: None)
    tools.reset_action_events()


def test_all_snapshots_failing_is_not_a_success(monkeypatch):
    _setup(monkeypatch, lambda: {})
    out = _FN("media_pause", "", "", "")
    events = tools.get_action_events()
    assert events and events[-1]["ok"] is False, (
        f"unverifiable media call recorded ok: {events} ({out})"
    )
    assert "выполнено" not in out


def test_a_snapshot_showing_the_change_is_a_success(monkeypatch):
    changed = {
        "entity_id": "media_player.le_test",
        "state": "paused",
        "attributes": {"volume_level": 0.5, "friendly_name": "LE-test"},
    }
    _setup(monkeypatch, lambda: dict(changed))
    out = _FN("media_pause", "", "", "")
    events = tools.get_action_events()
    assert events and events[-1]["ok"] is True, (
        f"a verified pause was not recorded ok: {events} ({out})"
    )
    assert "выполнено" in out
