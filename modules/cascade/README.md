# Cascade Module (L1 + L2)

The three-level voice cascade as a separately deployable module:

- **L1 — `jev-router`** (`./jev-router`, port 8091): semantic intent
  classification on local embeddings, offline slot resolution, direct Home
  Assistant calls for simple actions, weather, dialogue history, and the
  SSE `POST /route` endpoint the gateway consumes.
- **L2 — `smolagents-worker`** (`./smolagents-worker`, port 8092): a
  `CodeAgent` with Home Assistant / Qdrant / expert / weather / Kodi tools
  and honesty vetoes — a spoken claim of success must be backed by a
  verified tool result.
- **L3 — the expert agent** is external to this module (Hermes by default in
  production; any OpenAI-compatible endpoint works).

The gateway core does **not** require this module: with
`LLM_BACKEND=hermes|nanobot|opencode` it talks to an agent directly. The
module is selected with `LLM_BACKEND=cascade` and reached only through the
HTTP contract in [CONTRACT.md](CONTRACT.md).

## Run standalone

```sh
cp .env.example .env   # fill in your own values; never commit .env
docker compose up -d --build
curl http://localhost:8091/health
curl http://localhost:8092/health
```

Both services use host networking (production parity: LAN devices, and
L1↔L2 over localhost). An empty variable in `.env` disables only its
feature — e.g. no `HA_URL` means no direct easy actions, turns escalate
instead of failing to start.

## Module dependencies

Declared here, not by the gateway core: Ollama (embeddings, calibrated
against `qwen3-embedding:0.6b`), Qdrant (memory/lessons, optional), Home
Assistant (optional tool backend), an expert/LLM endpoint, and optional
tool backends (scale, torrent-updater, NVR MCP, Valetudo, Kodi boxes).
See `.env.example` for the full variable list with degradation notes.

## Production note (cutover)

Production currently runs this code from the parent `ai-prod` compose,
building `voice_gateway/services/jev-router` and
`voice_gateway/services/smolagents-worker`. Those legacy paths resolve
through the compatibility symlink `voice_gateway/services ->
modules/cascade` until cutover. The cutover step changes the parent
compose build contexts to `voice_gateway/modules/cascade/...`, recreates
only `jev-router` and `smolagents-worker`, verifies the voice matrix, and
then removes the symlink. Until then, do not run this compose on the same
host as production (host-network ports would collide).
