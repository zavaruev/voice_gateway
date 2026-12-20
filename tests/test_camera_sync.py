"""The camera reconciler: the NVR is the source, the session list is live.

Every test drives `main.sync_camera_sessions()` with a fake session class and
a stubbed `fetch_cameras`, so nothing touches the network or a model.
"""
import asyncio
import json

import main
import nvr_voice_config as nvc

CAM_A = "e21e0a29-be66-4f2b-b245-e6383bbec74d"
CAM_B = "2f6452ef-eed7-47fd-a4bf-5bf44b73285c"


class FakeSession:
    events: list = []
    fail_names: set = set()
    start_delay: float = 0.0

    def __init__(self, config, backend=None, dev_backend=None):
        self.stream_name = config.stream_name
        self.config = config
        self.stopped = False

    async def start(self):
        if FakeSession.start_delay:
            await asyncio.sleep(FakeSession.start_delay)
        if self.stream_name in FakeSession.fail_names:
            raise RuntimeError("stream dead")
        FakeSession.events.append(("start", self.stream_name))

    async def stop(self):
        self.stopped = True
        FakeSession.events.append(("stop", self.stream_name))


class FakeConfig:
    def __init__(self, name):
        self.stream_name = name


def _reset(monkeypatch):
    FakeSession.events = []
    FakeSession.fail_names = set()
    FakeSession.start_delay = 0.0
    # Global state of the events module: must not leak between tests.
    main.nvr_events.set_camera_ids({})
    main.nvr_events.set_nats_url("")
    monkeypatch.setattr(main, "_camera_sessions", [])
    monkeypatch.setattr(main, "_camera_configs", {})
    monkeypatch.setattr(main, "_camera_http_session", object())
    monkeypatch.setattr(main, "CameraSession", FakeSession)
    monkeypatch.setattr(main, "_build_camera_config", lambda name, http, voice=None: FakeConfig(name))
    monkeypatch.delenv("DISABLE_CAMERAS", raising=False)


def _voice(name, settings=None):
    return nvc.VoiceCamera(name=name, camera_id=CAM_A, settings=settings or {})


def _run(coro):
    return asyncio.run(coro)


def test_go2rtc_configured_accepts_per_room_override(monkeypatch):
    """A one-room pilot may set only GO2RTC_HOST_<NAME>; the global guard
    must not disable every room in that deployment."""
    monkeypatch.delenv("GO2RTC_HOST", raising=False)
    monkeypatch.delenv("GO2RTC_HOST_LIVINGROOM", raising=False)
    assert main._go2rtc_configured() is False
    monkeypatch.setenv("GO2RTC_HOST_LIVINGROOM", "127.0.0.1")
    assert main._go2rtc_configured() is True
    monkeypatch.delenv("GO2RTC_HOST_LIVINGROOM")
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")
    assert main._go2rtc_configured() is True


def test_go2rtc_configured_accepts_per_room_override(monkeypatch):
    """A deployment may set only GO2RTC_HOST_<NAME>; the room endpoints are
    what actually matter, so the guard must accept them."""
    import os

    monkeypatch.delenv("GO2RTC_HOST", raising=False)
    for k in [k for k in os.environ if k.startswith("GO2RTC_HOST_")]:
        monkeypatch.delenv(k)
    assert main._go2rtc_configured() is False
    monkeypatch.setenv("GO2RTC_HOST_LIVINGROOM", "127.0.0.1")
    assert main._go2rtc_configured() is True
    monkeypatch.delenv("GO2RTC_HOST_LIVINGROOM")
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")
    assert main._go2rtc_configured() is True


def test_missing_go2rtc_host_disables_rooms(monkeypatch):
    """No go2rtc endpoint means no camera room can start: the reconciler must
    return before touching the NVR, instead of looping reconnects to nowhere."""
    _reset(monkeypatch)
    monkeypatch.delenv("GO2RTC_HOST", raising=False)
    called = []
    monkeypatch.setattr(
        main.nvr_voice_config, "fetch_cameras",
        lambda *a, **k: called.append(1),
    )
    _run(main.sync_camera_sessions())
    assert main._camera_sessions == []
    assert called == [], "the NVR must not be queried when go2rtc is unset"


def test_sync_adds_a_camera_from_nvr(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setattr(
        main.nvr_voice_config, "fetch_cameras",
        lambda *a, **kw: _ret([_voice("pantry")]),
    )
    _run(main.sync_camera_sessions())
    assert FakeSession.events == [("start", "pantry")]
    assert [s.stream_name for s in main._camera_sessions] == ["pantry"]


async def _ret(value):
    return value


def test_sync_removes_a_camera_no_longer_in_nvr(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    old = FakeSession(FakeConfig("kitchen"))
    main._camera_sessions.append(old)
    main._camera_configs["kitchen"] = "old"
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([_voice("pantry")]))
    _run(main.sync_camera_sessions())
    assert old.stopped, "a removed room must be stopped, not just forgotten"
    assert ("stop", "kitchen") in FakeSession.events
    assert [s.stream_name for s in main._camera_sessions] == ["pantry"]


def test_empty_nvr_list_stops_every_room_even_with_env(monkeypatch):
    # An empty list from a reachable NVR is authoritative: "all unticked",
    # not "NVR unreachable, fall back to env".
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    old = FakeSession(FakeConfig("livingroom"))
    main._camera_sessions.append(old)
    main._camera_configs["livingroom"] = "env"
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([]))
    _run(main.sync_camera_sessions())
    assert old.stopped
    assert main._camera_sessions == []


def test_unreachable_nvr_at_startup_uses_env(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom,kitchen")
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret(None))
    _run(main.sync_camera_sessions())
    assert sorted(s.stream_name for s in main._camera_sessions) == ["kitchen", "livingroom"]


def test_unreachable_nvr_at_runtime_keeps_sessions(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    keep = FakeSession(FakeConfig("kitchen"))
    main._camera_sessions.append(keep)
    main._camera_configs["kitchen"] = "x"
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret(None))
    _run(main.sync_camera_sessions())
    assert not keep.stopped, "an outage must never stop a working room"
    assert [s.stream_name for s in main._camera_sessions] == ["kitchen"]


def test_a_room_in_both_env_and_nvr_is_one_session(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setenv("CAMERA_STREAMS", "livingroom")
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([_voice("livingroom")]))
    _run(main.sync_camera_sessions())
    assert [s.stream_name for s in main._camera_sessions] == ["livingroom"]


def test_the_sessions_list_is_never_rebound(monkeypatch):
    # voice_mcp holds THIS list by reference: rebinding the object would
    # leave MCP with rooms that no longer exist.
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    before = main._camera_sessions
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([_voice("pantry")]))
    _run(main.sync_camera_sessions())
    assert main._camera_sessions is before


def test_changed_settings_restart_only_that_room(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    a = FakeSession(FakeConfig("kitchen"))
    b = FakeSession(FakeConfig("livingroom"))
    main._camera_sessions.extend([a, b])
    main._camera_configs["kitchen"] = main._voice_fingerprint(_voice("kitchen", {"wake_word": "x"}))
    main._camera_configs["livingroom"] = main._voice_fingerprint(_voice("livingroom"))
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([
        _voice("kitchen", {"wake_word": "y"}), _voice("livingroom"),
    ]))
    _run(main.sync_camera_sessions())
    # Kitchen restarted: stop BEFORE the new start. Living room untouched.
    assert FakeSession.events == [("stop", "kitchen"), ("start", "kitchen")]
    assert not b.stopped


def test_a_failed_start_is_removed_and_retried(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    FakeSession.fail_names = {"kitchen"}
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([
        _voice("kitchen"), _voice("livingroom"),
    ]))
    _run(main.sync_camera_sessions())
    # The dead room was not left half-started and did not block its neighbour.
    assert [s.stream_name for s in main._camera_sessions] == ["livingroom"]
    # The next cycle tries again.
    FakeSession.fail_names = set()
    _run(main.sync_camera_sessions())
    assert sorted(s.stream_name for s in main._camera_sessions) == ["kitchen", "livingroom"]


def test_disable_cameras_starts_nothing(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("DISABLE_CAMERAS", "true")
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([_voice("pantry")]))
    _run(main.sync_camera_sessions())
    assert main._camera_sessions == []


def test_two_syncs_do_not_duplicate(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    FakeSession.start_delay = 0.05
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([_voice("pantry")]))

    async def both():
        await asyncio.gather(main.sync_camera_sessions(), main.sync_camera_sessions())

    _run(both())
    assert [s.stream_name for s in main._camera_sessions] == ["pantry"]


def test_sync_sets_the_nats_url_from_nvr(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("NVR_VOICE_URL", "http://nvr/x")
    v = nvc.VoiceCamera(name="pantry", camera_id=CAM_A, nats_url="nats://nvr:4222")
    monkeypatch.setattr(main.nvr_voice_config, "fetch_cameras", lambda *a, **kw: _ret([v]))
    try:
        _run(main.sync_camera_sessions())
        assert main.nvr_events.nats_url() == "nats://nvr:4222"
    finally:
        main.nvr_events.set_nats_url("")


def test_the_fingerprint_follows_the_settings(monkeypatch):
    assert main._voice_fingerprint(_voice("a")) == main._voice_fingerprint(_voice("a"))
    assert main._voice_fingerprint(_voice("a")) != main._voice_fingerprint(
        _voice("a", {"pause_endpoint": True})
    )
    # Key order must not create a false restart.
    one = _voice("a", {"wake_word": "x", "pause_endpoint": True})
    two = nvc.VoiceCamera(name="a", camera_id=CAM_A,
                          settings={"pause_endpoint": True, "wake_word": "x"})
    assert main._voice_fingerprint(one) == main._voice_fingerprint(two)
