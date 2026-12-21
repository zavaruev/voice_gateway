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
                     "/api/tts", "/api/cameras", "/api/identity", "/api/people"):
        assert endpoint in html, f"no UI control for {endpoint}"
    for element in ("voice-backends", "voice-override", "voice-room-text",
                    "voice-room-name", "voice-session", "voice-device-text",
                    "camera-table", "identity-card", "people-table",
                    "people-person", "people-honorific", "people-name",
                    "people-telegram", "people-enroll-links",
                    "people-enroll-voice"):
        assert element in html, f"missing UI element {element}"


def test_cameras_api_lists_live_rooms(client, monkeypatch):
    from types import SimpleNamespace

    import main as main_mod

    stub = SimpleNamespace(
        stream_name="kitchen",
        config=SimpleNamespace(
            go2rtc_host="127.0.0.1", go2rtc_port=1984,
            play_audio_url="http://cam/play_audio", wake_vosk_model="m",
            pause_endpoint=True, webrtc=False,
            whisper_url="http://stt", tts_url="http://tts",
        ),
    )
    monkeypatch.setattr(main_mod, "_camera_sessions", [stub])
    assert client.get("/api/cameras").json() == [{
        "room": "kitchen",
        "go2rtc": "127.0.0.1:1984",
        "playback": True,
        "wake": "vosk",
        "pause_endpoint": True,
        "webrtc": False,
        "stt": True,
        "tts": True,
        "muted": False,
    }]


def test_camera_mute_and_pause_are_live_toggles(client, monkeypatch):
    from types import SimpleNamespace

    import main as main_mod

    stub = SimpleNamespace(
        stream_name="kitchen", manual_muted=False, _pause_endpoint_on=False,
        config=SimpleNamespace(
            go2rtc_host="h", go2rtc_port=1, play_audio_url="",
            wake_vosk_model="", pause_endpoint=False, webrtc=False,
            whisper_url="", tts_url="",
        ),
    )
    monkeypatch.setattr(main_mod, "_camera_sessions", [stub])

    assert client.post("/api/cameras/kitchen/mute").status_code == 200
    assert stub.manual_muted is True
    assert client.get("/api/cameras").json()[0]["muted"] is True
    assert client.post("/api/cameras/kitchen/unmute").status_code == 200
    assert stub.manual_muted is False

    r = client.post("/api/cameras/kitchen/pause", json={"enabled": True})
    assert r.status_code == 200
    assert stub._pause_endpoint_on is True
    assert client.get("/api/cameras").json()[0]["pause_endpoint"] is True

    assert client.post("/api/cameras/nope/mute").status_code == 404


def test_people_api_lists_updates_and_deletes(client, monkeypatch, tmp_path):
    import main as main_mod

    # The local-file path, with no identity service in the picture.
    monkeypatch.setattr(main_mod.identity_client, "IDENTITY", None)

    hon_file = tmp_path / "hon.json"
    name_file = tmp_path / "names.json"
    display_file = tmp_path / "display.json"
    hon_file.write_text('{"alexander": "сэр"}', encoding="utf-8")
    name_file.write_text('{"alexander": "Александр"}', encoding="utf-8")
    monkeypatch.setattr(main_mod, "HONORIFIC_FILE", str(hon_file))
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_FILE", str(name_file))
    monkeypatch.setattr(main_mod, "DISPLAY_NAME_FILE", str(display_file))
    monkeypatch.setattr(main_mod, "HONORIFIC_MAP", {"alexander": "сэр"})
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_MAP", {"alexander": "Александр"})
    monkeypatch.setattr(main_mod, "DISPLAY_NAME_MAP", {})
    monkeypatch.setattr(main_mod, "VOICE_UIDS", frozenset({"alexander"}))

    monkeypatch.setattr(main_mod, "TG_PERSON", {"111": "alexander"})
    tg_file = tmp_path / "tg.json"
    monkeypatch.setattr(main_mod, "TG_PERSON_FILE", str(tg_file))
    # Faces come from the face-captures gallery on disk, voices from the
    # SpeakerID name map — the identity service only ADDS to those.
    gallery = tmp_path / "pending"
    (gallery / "Alexander").mkdir(parents=True)
    monkeypatch.setenv("FACE_PENDING_DIR", str(gallery))

    people = client.get("/api/people").json()
    assert people == [{"person": "alexander", "honorific": "сэр",
                       "display_name": "Александр", "telegram_id": "111",
                       "voice_enrolled": True, "face_enrolled": True,
                       "identity_profile": False}]

    r = client.put("/api/people/marina", json={"honorific": "мэм",
                                               "display_name": "Марина",
                                               "telegram_id": "222"})
    assert r.status_code == 200
    assert main_mod.HONORIFIC_MAP["marina"] == "мэм"
    assert main_mod.TG_PERSON["222"] == "marina"
    import json as _json
    assert _json.loads(hon_file.read_text())["marina"] == "мэм"
    # A dashboard name must not enter the SpeakerID map: that map is what the
    # People card reads as "voice enrolled", and no voice was enrolled here.
    assert "marina" not in main_mod.SPEAKER_NAME_MAP
    assert _json.loads(display_file.read_text())["marina"] == "Марина"
    assert _json.loads(tg_file.read_text())["222"] == "marina"
    by_person = {p["person"]: p for p in client.get("/api/people").json()}
    assert by_person["marina"]["voice_enrolled"] is False
    assert by_person["marina"]["display_name"] == "Марина"
    assert by_person["alexander"]["voice_enrolled"] is True

    # Re-pointing one person's chat id replaces the old one.
    client.put("/api/people/marina", json={"telegram_id": "333"})
    assert "222" not in main_mod.TG_PERSON
    assert main_mod.TG_PERSON["333"] == "marina"

    # Editing an existing person replaces, does not duplicate.
    client.put("/api/people/alexander", json={"honorific": ""})
    assert "alexander" not in main_mod.HONORIFIC_MAP
    assert main_mod.SPEAKER_NAME_MAP["alexander"] == "Александр"

    assert client.delete("/api/people/marina").status_code == 200
    assert "marina" not in main_mod.HONORIFIC_MAP
    assert "marina" not in main_mod.SPEAKER_NAME_MAP
    assert "marina" not in main_mod.DISPLAY_NAME_MAP
    assert "333" not in main_mod.TG_PERSON


def test_people_identity_is_the_source_of_truth(client, monkeypatch, tmp_path):
    """With identity configured it owns the person fields: reads come from it,
    edits go to it (no local double-write), and a failed write is a visible
    502 instead of a silent local divergence."""
    import main as main_mod

    hon_file = tmp_path / "hon.json"
    monkeypatch.setattr(main_mod, "HONORIFIC_FILE", str(hon_file))
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_FILE", str(tmp_path / "names.json"))
    monkeypatch.setattr(main_mod, "DISPLAY_NAME_FILE", str(tmp_path / "display.json"))
    monkeypatch.setattr(main_mod, "TG_PERSON_FILE", str(tmp_path / "tg.json"))
    monkeypatch.setattr(main_mod, "HONORIFIC_MAP", {"alexander": "сэр"})
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_MAP", {})
    monkeypatch.setattr(main_mod, "DISPLAY_NAME_MAP", {})
    monkeypatch.setattr(main_mod, "TG_PERSON", {"111": "alexander"})
    monkeypatch.setenv("FACE_PENDING_DIR", str(tmp_path / "gallery"))

    class FakeIdentity:
        def __init__(self):
            self.profile_map = {"alexander": {
                "honorific": "сэр-из-identity", "display_name": "Александр",
                "telegram_chat_ids": ["999"], "voice_enrolled": True,
                "face_enrolled": False}}
            self.fail = False
            self.calls = []

        async def profiles(self):
            if self.fail:
                raise main_mod.identity_client.IdentityError(503, "down")
            return self.profile_map

        async def upsert(self, key, fields):
            self.calls.append(("upsert", key, fields))
            if self.fail:
                raise main_mod.identity_client.IdentityError(503, "down")
            return {"key": key, **fields}

        async def delete(self, key):
            self.calls.append(("delete", key))
            if self.fail:
                raise main_mod.identity_client.IdentityError(503, "down")
            return True

    fake = FakeIdentity()
    monkeypatch.setattr(main_mod.identity_client, "IDENTITY", fake)

    person = {p["person"]: p for p in client.get("/api/people").json()}["alexander"]
    assert person["honorific"] == "сэр-из-identity"
    assert person["telegram_id"] == "999"

    r = client.put("/api/people/marina",
                   json={"honorific": "мэм", "display_name": "Марина"})
    assert r.status_code == 200
    assert fake.calls[-1] == (
        "upsert", "marina", {"honorific": "мэм", "display_name": "Марина"})
    assert not hon_file.exists(), "identity owns the data: no local write"

    assert client.delete("/api/people/marina").status_code == 200
    assert ("delete", "marina") in fake.calls

    fake.fail = True
    assert client.put("/api/people/marina", json={"honorific": "мэм"}).status_code == 502
    assert client.delete("/api/people/marina").status_code == 502


def test_cameras_api_survives_a_half_built_session(client, monkeypatch):
    """The list is mutated by the NVR sync and a session may be half-built:
    one incomplete entry must not take the whole endpoint down (500 in prod,
    2026-12-20), and a snapshot iteration must not raise on concurrent adds."""
    from types import SimpleNamespace

    import main as main_mod

    partial = SimpleNamespace(
        stream_name="kitchen",
        config=SimpleNamespace(go2rtc_host="h", go2rtc_port=1),
    )
    monkeypatch.setattr(main_mod, "_camera_sessions", [partial])
    rows = client.get("/api/cameras").json()
    assert rows[0]["room"] == "kitchen"
    assert rows[0]["playback"] is False
    assert rows[0]["wake"] == "openwakeword"


def test_people_delete_archives_the_face_gallery(client, monkeypatch, tmp_path):
    """Delete must remove the person from EVERY source it lists, or she
    reappears on the next load (vadislava, 21.12.2026). Matching is exact on
    the case-insensitive name: deleting the typo entry must never take the
    correctly-spelled person's gallery with it. Archived, not destroyed, so
    a mistaken delete stays recoverable."""
    import main as main_mod

    monkeypatch.setattr(main_mod, "HONORIFIC_FILE", str(tmp_path / "hon.json"))
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_FILE", str(tmp_path / "names.json"))
    monkeypatch.setattr(main_mod, "TG_PERSON_FILE", str(tmp_path / "tg.json"))
    monkeypatch.setattr(main_mod, "HONORIFIC_MAP", {"vadislava": "мэм"})
    monkeypatch.setattr(main_mod, "SPEAKER_NAME_MAP", {"vadislava": "Вадислава"})
    monkeypatch.setattr(main_mod, "TG_PERSON", {})
    gallery = tmp_path / "pending"
    for name in ("Vadislava", "Vladislava", "alexander"):
        (gallery / name).mkdir(parents=True)
    (gallery / "_archive").mkdir()
    monkeypatch.setenv("FACE_PENDING_DIR", str(gallery))

    body = client.delete("/api/people/vadislava").json()

    assert body["removed_from_gallery"] == 1
    assert not (gallery / "Vadislava").exists()
    assert (gallery / "Vladislava").exists(), "the correctly-spelled person must stay"
    assert (gallery / "alexander").exists(), "other people must stay"
    archived = [p.name for p in (gallery / "_archive").iterdir()]
    assert len(archived) == 1 and "-" in archived[0]
    assert all(p["person"] != "vadislava" for p in client.get("/api/people").json())


def test_identity_api_reports_configuration(client, monkeypatch):
    import main as main_mod

    monkeypatch.setattr(main_mod, "SPEAKER_ID_URL", "")
    monkeypatch.setattr(main_mod, "HONORIFIC_MAP", {"alexander": "сэр"})
    body = client.get("/api/identity").json()
    assert body["speaker_id"] is False
    assert body["honorifics"] == {"alexander": "сэр"}
    assert "identity_service" in body and "last_honorific" in body


def _script(html: str) -> str:
    start = html.index("<script>") + len("<script>")
    return html[start:html.rindex("</script>")]


def test_dashboard_js_references_resolve(client):
    """Every literal getElementById target exists somewhere in the document,
    and every function called from an inline onclick is defined. Ids in the
    script's innerHTML templates count: modal forms (f-mac, mcp-payload…)
    are injected at runtime and then legitimately read by id. This catches a
    rename typo that the endpoint-presence check above cannot see."""
    import re

    html = client.get("/").text
    script = _script(html)
    ids = set(re.findall(r'id="([^"]+)"', html))
    refs = set(re.findall(r"getElementById\(['\"]([^'\"]+)['\"]\)", script))
    assert not refs - ids, f"JS references missing ids: {sorted(refs - ids)}"
    defined = set(re.findall(r"function\s+(\w+)\s*\(", script))
    called = set(re.findall(r'onclick="(\w+)\(', html))
    assert called <= defined, f"onclick calls undefined: {sorted(called - defined)}"


def test_voice_backend_switch_response_is_rendered(client):
    """No dead result containers: the switch answer is written, not mentioned."""
    import re

    script = _script(client.get("/").text)
    assert re.search(
        r"getElementById\('voice-backend-result'\)\.innerHTML", script
    ), "switchBackend must render its answer into voice-backend-result"


def test_voice_speak_buttons_lock_themselves(client):
    """The double-click guard lives in the markup argument: without `this`
    the functions run unlocked and no other test would notice."""
    html = client.get("/").text
    assert 'onclick="voiceSpeakRoom(this)"' in html
    assert 'onclick="voiceSpeakDevice(this)"' in html


def test_switch_backend_survives_a_non_json_error(client):
    """A 500 with an HTML body must still surface in the result container:
    the script reads text first and parses JSON defensively."""
    script = _script(client.get("/").text)
    start = script.index("async function switchBackend")
    end = script.index("async function", start + 10)
    body = script[start:end]
    assert "await r.text()" in body
    assert "JSON.parse" in body


def test_tts_backends_rest_lists_all_presets(client):
    r = client.get("/api/tts/backends")
    assert r.status_code == 200
    body = r.json()
    assert set(body["backends"]) >= {"edge", "coqui", "silero"}
