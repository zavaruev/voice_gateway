"""Embeddings endpoint shape: OpenAI /v1/embeddings (llama-server + Ollama).

The classifier embedder, router memory and worker memory search all talk to
one embeddings server. The wire format is the OpenAI-compatible
POST /v1/embeddings -> {"data": [{"index": i, "embedding": [...]}]}, which
both llama-server (the dedicated fast embeddings container) and Ollama
serve, so switching backends is a URL change, not a code change.
"""

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROUTER = os.path.join(_ROOT, "modules", "cascade", "jev-router")
if _ROUTER not in sys.path:
    sys.path.insert(0, _ROUTER)

import classifier as clf  # noqa: E402
import memory as router_memory  # noqa: E402


class _Resp:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return "{}"


def _install(fake_post):
    class _Sess:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, url, json=None, **kw):
            return fake_post(url, json)

    return _Sess


@pytest.mark.asyncio
async def test_embedder_parses_openai_shape_sorted_by_index(monkeypatch):
    seen = {}

    def fake_post(url, payload):
        seen["url"] = url
        seen["payload"] = payload
        return _Resp(200, {"data": [
            {"index": 1, "embedding": [0.0, 2.0]},
            {"index": 0, "embedding": [3.0, 0.0]},
        ]})

    monkeypatch.setattr(clf.aiohttp, "ClientSession", _install(fake_post))
    emb = clf.Embedder(url="http://emb:8093", model="m1")
    rows = await emb.embed(["раз", "два"])
    assert seen["url"].endswith("/v1/embeddings")
    assert seen["payload"] == {"model": "m1", "input": ["раз", "два"]}
    # L2-normalised, index order restored despite reversed wire order.
    assert rows.tolist() == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.asyncio
async def test_router_memory_embed_parses_openai_shape(monkeypatch):
    seen = {}

    def fake_post(url, payload):
        seen["url"] = url
        return _Resp(200, {"data": [{"index": 0, "embedding": [0.5, 0.5]}]})

    monkeypatch.setattr(router_memory.aiohttp, "ClientSession", _install(fake_post))
    vec = await router_memory._embed("привет")
    assert seen["url"].endswith("/v1/embeddings")
    assert vec == [0.5, 0.5]


@pytest.mark.asyncio
async def test_router_memory_embed_none_on_http_error(monkeypatch):
    def fake_post(url, payload):
        return _Resp(500, {})

    monkeypatch.setattr(router_memory.aiohttp, "ClientSession", _install(fake_post))
    assert await router_memory._embed("привет") is None


def test_module_compose_has_embeddings_service():
    with open(os.path.join(_ROOT, "modules", "cascade", "compose.yml"),
              encoding="utf-8") as fh:
        compose = fh.read()
    assert "embeddings:" in compose
    assert "llama.cpp" in compose
    assert "--embeddings" in compose
    assert "8093" in compose
    assert "EMBEDDINGS_URL" in compose
