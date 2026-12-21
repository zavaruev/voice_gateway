"""Tests for the OTA/admin auth guards in main.py (FastAPI TestClient).

/ota is device-facing: the ESP firmware cannot send HTTP Basic credentials,
so it must answer without auth (the WebSocket is still protected by
DEVICE_TOKEN). The admin API keeps its 401/403 matrix. The environment is
deliberately reset at import (vars deleted first) so a developer's real .env
cannot leak into the assertions. Requires the FastAPI stack; Docker-only like
test_main.
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
import os

# Ensure clean environment
if "ADMIN_USERNAME" in os.environ:
    del os.environ["ADMIN_USERNAME"]
if "ADMIN_PASSWORD" in os.environ:
    del os.environ["ADMIN_PASSWORD"]

# Set environment variables for authentication and other dependencies
os.environ["NANOBOT_WS_URL"] = "ws://test_nanobot"
os.environ["WHISPER_URL"] = "http://test_whisper"
os.environ["TTS_URL"] = "http://test_tts"
os.environ["SPEAKER_ID_URL"] = "http://test_speaker"

with patch("main.ort.InferenceSession"):
    import main
    # Explicitly override the global vars since module might be already imported
    main.ADMIN_USERNAME = "admin"
    main.ADMIN_PASSWORD = "password"
    app = main.app

client = TestClient(app)


def test_ota_is_open_for_devices():
    """The firmware sends no Basic auth, so /ota must answer without it."""
    assert client.get("/ota").status_code == 200
    assert client.post("/ota").status_code == 200


def test_admin_api_requires_auth():
    assert client.get("/api/devices").status_code == 401
    assert client.get("/api/devices", auth=("admin", "wrongpassword")).status_code == 401
    assert client.get("/api/devices", auth=("admin", "password")).status_code == 200
