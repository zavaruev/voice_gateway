"""Shared test isolation (13.12.2026 wave 3.2).

test_engine.py and test_rms.py replace ``onnxruntime.InferenceSession``
with a MagicMock at IMPORT time and never restore it. Pytest imports
every test module during collection, so in a full run the mock is in
place before any test executes — which is why
test_ring_buffer_scores_identically failed in-suite for months while
passing alone (measured 13.12.2026: green alone, red after
test_engine.py). File separation does not isolate a process-global
attribute; this fixture restores the real class around the ring-buffer
tests only, leaving the mock in place for the engine tests that rely
on it.
"""

import os

import pytest

# The core carries no service addresses anymore (independence gate): give the
# suite neutral defaults BEFORE anything imports main, so tests that exercise
# the STT path do not depend on which test module imported main first.
os.environ.setdefault("WHISPER_URL", "http://test_whisper")

try:
    import onnxruntime as _ort

    _REAL_INFERENCE_SESSION = _ort.InferenceSession
except Exception:  # pragma: no cover — onnxruntime missing on host runs
    _ort = None
    _REAL_INFERENCE_SESSION = None


@pytest.fixture(autouse=True)
def _neutral_camera_endpoint(monkeypatch):
    """The core carries no go2rtc address anymore (independence gate).

    Tests that exercise camera wiring need an endpoint, and none of them is
    about the address itself; a test that checks the missing-endpoint guard
    deletes it explicitly.
    """
    monkeypatch.setenv("GO2RTC_HOST", "127.0.0.1")


@pytest.fixture(autouse=True)
def _ring_buffer_inference_session_isolation(request):
    if _ort is None or "test_wake_ring_buffer" not in request.node.nodeid:
        yield
        return
    saved = _ort.InferenceSession
    _ort.InferenceSession = _REAL_INFERENCE_SESSION
    try:
        yield
    finally:
        _ort.InferenceSession = saved
