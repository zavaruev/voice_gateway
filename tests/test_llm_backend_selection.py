"""LLM backend selection: generic OpenAI agent + fail-fast on typos.

`LLM_BACKEND=openai` (aliases `hermes`, `agent`) must build the
OpenAI-compatible backend with the model from env. An unknown non-empty
name must raise instead of silently falling back to Nanobot — a typo in
prod env then fails at startup, not as a mysteriously wrong brain.
"""

import os

os.environ["NANOBOT_WS_URL"] = "ws://test_nanobot"
os.environ["WHISPER_URL"] = "http://test_whisper"
os.environ["TTS_URL"] = "http://test_tts"
os.environ["SPEAKER_ID_URL"] = "http://test_speaker"

import pytest  # noqa: E402

import backends  # noqa: E402
import main as main_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _backend_endpoints(monkeypatch):
    """The factory fails fast on a selected backend without its URL (the
    core carries no home default). These tests are about selection."""
    monkeypatch.setattr(main_mod, "HERMES_API_URL", "http://agent.test")
    monkeypatch.setattr(main_mod, "NANOBOT_WS_URL", "ws://nanobot.test")


def test_openai_alias_builds_openai_backend_with_env_model(monkeypatch):
    monkeypatch.setattr(main_mod, "HERMES_API_URL", "http://agent:1234")
    monkeypatch.setattr(main_mod, "HERMES_API_KEY", "k")
    monkeypatch.setattr(main_mod, "LLM_MODEL", "my-model-1")
    be = main_mod._build_llm_backend("openai")
    assert isinstance(be, backends.HermesBackend)
    assert be.url == "http://agent:1234"
    assert be.model == "my-model-1"
    assert be._model_name() == "my-model-1"


def test_hermes_name_still_works(monkeypatch):
    monkeypatch.setattr(main_mod, "LLM_MODEL", "m2")
    be = main_mod._build_llm_backend("hermes")
    assert isinstance(be, backends.HermesBackend)
    assert be._model_name() == "m2"


def test_agent_alias_builds_openai_backend(monkeypatch):
    monkeypatch.setattr(main_mod, "LLM_MODEL", "m3")
    be = main_mod._build_llm_backend("agent")
    assert isinstance(be, backends.HermesBackend)


def test_unknown_backend_fails_fast():
    with pytest.raises(ValueError, match="unknown LLM_BACKEND"):
        main_mod._build_llm_backend("hermess")


def test_selected_backend_without_url_fails_fast(monkeypatch):
    """Selecting a backend whose URL is unset is a startup error, never a
    silent fallback to a different brain."""
    monkeypatch.setattr(main_mod, "HERMES_API_URL", "")
    with pytest.raises(ValueError, match="HERMES_API_URL"):
        main_mod._build_llm_backend("openai")
    monkeypatch.setattr(main_mod, "NANOBOT_WS_URL", "")
    with pytest.raises(ValueError, match="NANOBOT_WS_URL"):
        main_mod._build_llm_backend("nanobot")


def test_factory_normalizes_case(monkeypatch):
    """The factory itself lowercases: callers must not depend on the env
    reads having done it (a direct call with 'OpenAI' once fell through
    to the wrong brain, now it would raise)."""
    monkeypatch.setattr(main_mod, "LLM_MODEL", "m")
    for alias in ("OpenAI", "HERMES", "Agent"):
        be = main_mod._build_llm_backend(alias)
        assert isinstance(be, backends.HermesBackend), alias
    assert isinstance(main_mod._build_llm_backend("CASCADE"), backends.CascadeBackend)
    assert isinstance(main_mod._build_llm_backend("NaNoBoT"), backends.NanobotBackend)


def test_device_token_prefers_the_neutral_name():
    """The satellite/OTA auth secret is not a Nanobot setting: the neutral
    DEVICE_TOKEN wins, the old NANOBOT_TOKEN still works as an alias."""
    import main as main_mod

    assert main_mod.resolve_device_token(
        {"DEVICE_TOKEN": "new", "NANOBOT_TOKEN": "old"}) == "new"
    assert main_mod.resolve_device_token({"NANOBOT_TOKEN": "old"}) == "old"
    assert main_mod.resolve_device_token({}) == ""


def test_model_falls_back_to_env_then_historical_default(monkeypatch):
    monkeypatch.delenv("HERMES_MODEL", raising=False)
    assert backends.HermesBackend("http://x")._model_name() == "omniroute/oc/hy3-free"
    monkeypatch.setenv("HERMES_MODEL", "env-model")
    assert backends.HermesBackend("http://x")._model_name() == "env-model"
    # Constructor model wins over env.
    assert backends.HermesBackend("http://x", model="ctor")._model_name() == "ctor"
