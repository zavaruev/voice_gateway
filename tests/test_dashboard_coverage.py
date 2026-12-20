"""Dashboard coverage: every admin REST function has a control in the UI.

The web UI is one template (templates/index.html). A function without a
control is invisible to the operator, so this pins the mapping between the
admin REST surface and the UI's fetch calls / element ids. Machine-facing
endpoints with their own Bearer tokens (identity capture, face greeting)
are deliberately NOT part of the operator UI.
"""

import os

os.environ.setdefault("NANOBOT_WS_URL", "ws://test_nanobot")
os.environ.setdefault("WHISPER_URL", "http://test_whisper")
os.environ.setdefault("TTS_URL", "http://test_tts")
os.environ.setdefault("SPEAKER_ID_URL", "http://test_speaker")

import pytest  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

import main as main_mod  # noqa: E402


@pytest.fixture
def client():
    main_mod.app.dependency_overrides[main_mod.verify_auth] = lambda: "admin"
    yield TestClient(main_mod.app)
    main_mod.app.dependency_overrides.clear()


def test_dashboard_renders_with_auth(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Voice Gateway" in r.text


def test_dashboard_requires_auth():
    r = TestClient(main_mod.app).get("/")
    assert r.status_code == 401


def test_dashboard_covers_every_admin_function(client):
    html = client.get("/").text
    for endpoint in ("/api/devices/config", "/api/devices", "/mcp/",
                     "/api/firmware", "/api/tts/backends", "/api/camera/tts",
                     "/api/tts"):
        assert endpoint in html, f"no UI control for {endpoint}"
    for element in ("voice-backends", "voice-override", "voice-room-text",
                    "voice-room-name", "voice-session", "voice-device-text"):
        assert element in html, f"missing UI element {element}"


def test_tts_backends_rest_lists_all_presets(client):
    r = client.get("/api/tts/backends")
    assert r.status_code == 200
    body = r.json()
    assert set(body["backends"]) >= {"edge", "coqui", "silero"}
