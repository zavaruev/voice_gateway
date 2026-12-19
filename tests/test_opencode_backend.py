"""OpenCode connector (`LLM_BACKEND=opencode`) against the server's v2 API.

Contract under test (verified against a live `opencode serve` OpenAPI):
- POST /api/session            -> {"data": {"id": ...}}   (cached per chat)
- POST /api/session/{id}/prompt {"text": ...}              (async enqueue)
- GET  /api/event  (SSE)       session.text.delta events carry the reply,
                               session.execution.* terminates the turn.
The backend must honour the BaseLLMBackend contract: speakable sentences
into the queue, exactly one None, never raise.
"""

import os

os.environ["NANOBOT_WS_URL"] = "ws://test_nanobot"
os.environ["WHISPER_URL"] = "http://test_whisper"
os.environ["TTS_URL"] = "http://test_tts"
os.environ["SPEAKER_ID_URL"] = "http://test_speaker"

import asyncio  # noqa: E402
import json  # noqa: E402

import pytest  # noqa: E402

import backends  # noqa: E402
import main as main_mod  # noqa: E402


def _ev(etype, **data):
    # Real wire shape (verified against a live `opencode serve` stream:
    # the frame IS the event object {id, type, data:{...}}).
    payload = {"id": "e1", "type": etype, "data": data}
    return ("data: " + json.dumps(payload) + "\n").encode()


def _delta(sid, ordinal, text):
    return _ev(
        "session.text.delta",
        sessionID=sid, assistantMessageID="msg1", ordinal=ordinal, delta=text,
    )


class _Resp:
    def __init__(self, status=200, payload=None, lines=None):
        self.status = status
        self._payload = payload or {}
        self._lines = lines or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return json.dumps(self._payload)

    @property
    def content(self):
        async def gen():
            for line in self._lines:
                yield line
        return gen()


def _install_fake(monkeypatch, lines, create_status=200, prompt_status=200,
                  prompt_statuses=None):
    captured = {"posts": [], "gets": [], "session_kwargs": {}}
    statuses = list(prompt_statuses or [])

    class _Sess:
        def __init__(self, *a, **kw):
            captured["session_kwargs"].update(kw)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, url, json=None, **kw):
            captured["posts"].append((url, json))
            if url.endswith("/api/session"):
                return _Resp(create_status, {"data": {"id": "ses_1"}})
            if url.endswith("/prompt"):
                st = statuses.pop(0) if statuses else prompt_status
                return _Resp(st, {"data": {"id": "inbox1"}})
            return _Resp(200, {"data": {}})  # interrupt etc.

        def get(self, url, **kw):
            captured["gets"].append(url)
            return _Resp(200, lines=lines)

    monkeypatch.setattr(backends.aiohttp, "ClientSession", _Sess)
    return captured


async def _drain(be, text="привет", session="s1"):
    q = asyncio.Queue()
    await asyncio.wait_for(
        be.generate_response(text, session, "room1", q), timeout=10
    )
    items = []
    while not q.empty():
        items.append(q.get_nowait())
    return items


@pytest.mark.asyncio
async def test_happy_path_speaks_sentences_and_ignores_other_sessions(monkeypatch):
    lines = [
        _delta("ses_other", 0, "Чужой текст. "),
        _delta("ses_1", 0, "Привет. Как "),
        _delta("ses_1", 1, "дела? Хорошо."),
        _ev("session.execution.succeeded", sessionID="ses_1"),
    ]
    captured = _install_fake(monkeypatch, lines)
    be = backends.OpenCodeBackend("http://oc:4096")
    items = await _drain(be)
    # sentence_boundary peels to the LAST valid boundary (the shared
    # TTS-chunking contract), so the second delta yields one chunk
    # containing both remaining sentences.
    assert items == ["Привет.", "Как дела? Хорошо.", None]
    create_posts = [p for p in captured["posts"] if p[0].endswith("/api/session")]
    prompt_posts = [p for p in captured["posts"] if p[0].endswith("/prompt")]
    assert len(create_posts) == 1
    assert len(prompt_posts) == 1
    assert "привет" in prompt_posts[0][1]["text"]


@pytest.mark.asyncio
async def test_session_is_reused_across_turns(monkeypatch):
    lines = [
        _delta("ses_1", 0, "Ответ."),
        _ev("session.execution.succeeded", sessionID="ses_1"),
    ]
    captured = _install_fake(monkeypatch, lines)
    be = backends.OpenCodeBackend("http://oc:4096")
    await _drain(be, "раз")
    await _drain(be, "два")
    creates = [p for p in captured["posts"] if p[0].endswith("/api/session")]
    prompts = [p for p in captured["posts"] if p[0].endswith("/prompt")]
    assert len(creates) == 1
    assert len(prompts) == 2


@pytest.mark.asyncio
async def test_execution_failure_speaks_apology(monkeypatch):
    lines = [_ev("session.execution.failed", sessionID="ses_1")]
    _install_fake(monkeypatch, lines)
    be = backends.OpenCodeBackend("http://oc:4096")
    items = await _drain(be)
    assert len(items) == 2
    assert items[0] == backends.OpenCodeBackend.SORRY
    assert items[1] is None


@pytest.mark.asyncio
async def test_create_401_speaks_apology_and_never_raises(monkeypatch):
    _install_fake(monkeypatch, [], create_status=401)
    be = backends.OpenCodeBackend("http://oc:4096")
    items = await _drain(be)
    assert items == [backends.OpenCodeBackend.SORRY, None]


@pytest.mark.asyncio
async def test_password_becomes_basic_auth(monkeypatch):
    lines = [
        _delta("ses_1", 0, "Ок."),
        _ev("session.execution.succeeded", sessionID="ses_1"),
    ]
    captured = _install_fake(monkeypatch, lines)
    be = backends.OpenCodeBackend("http://oc:4096", password="secret1")
    await _drain(be)
    auth = captured["session_kwargs"].get("auth")
    assert auth is not None
    assert auth.login == "opencode"
    assert auth.password == "secret1"


@pytest.mark.asyncio
async def test_busy_session_409_interrupts_and_retries_once(monkeypatch):
    lines = [
        _delta("ses_1", 0, "После прерывания."),
        _ev("session.execution.succeeded", sessionID="ses_1"),
    ]
    captured = _install_fake(monkeypatch, lines, prompt_statuses=[409, 200])
    be = backends.OpenCodeBackend("http://oc:4096")
    items = await _drain(be)
    assert items == ["После прерывания.", None]
    interrupts = [p for p in captured["posts"] if p[0].endswith("/interrupt")]
    prompts = [p for p in captured["posts"] if p[0].endswith("/prompt")]
    assert len(interrupts) == 1
    assert len(prompts) == 2


def test_model_ref_parsing():
    be = backends.OpenCodeBackend("http://x", model="anthropic/claude-x")
    assert be._model_ref == {"providerID": "anthropic", "id": "claude-x"}
    assert backends.OpenCodeBackend("http://x")._model_ref is None
    with pytest.raises(ValueError, match="provider/model"):
        backends.OpenCodeBackend("http://x", model="noslash")


def test_factory_builds_opencode_backend(monkeypatch):
    monkeypatch.setattr(main_mod, "OPENCODE_URL", "http://oc:4096")
    monkeypatch.setattr(main_mod, "OPENCODE_PASSWORD", "pw")
    monkeypatch.setattr(main_mod, "OPENCODE_MODEL", "prov/mod")
    be = main_mod._build_llm_backend("opencode")
    assert isinstance(be, backends.OpenCodeBackend)
    assert be.url == "http://oc:4096"
    assert be._model_ref == {"providerID": "prov", "id": "mod"}
    # Case-insensitive through the factory normalization.
    assert isinstance(main_mod._build_llm_backend("OpenCode"), backends.OpenCodeBackend)
