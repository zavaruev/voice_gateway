# Voice Gateway Independence — Design

Date: 2026-12-17
Status: approved by user ("делай, только ничего не ломай" — production is live locally)

## Intent

Make `voice_gateway` a product that runs independently: the core may depend
only on four external ports — an STT container (OpenAI-compatible), a TTS
container (OpenAI-compatible), go2rtc, and any agent (Hermes, Nanobot,
OpenCode, or another OpenAI-compatible brain). Everything else the current
production stack needs (Home Assistant, Ollama embeddings, Qdrant, OmniRoute,
speaker/face identity, Telegram, NVR/Frigate glue, Kodi, scale, torrent,
Valetudo) must not be required by the core.

## Decisions (user-approved)

1. **L1/L2 are preserved.** The cascade (`jev-router` L1 + `smolagents-worker`
   L2) is not deleted. It becomes a separate, independently deployable
   **module** behind the existing SSE `POST /route` contract.
2. **Monorepo module, not a separate repository (for now).** The module lives
   at `modules/cascade/` with its own compose, `.env.example`, README,
   CONTRACT and tests. Rationale: gateway and cascade change atomically today
   (persona/history/honesty fixes cross the boundary), and CI already runs
   their tests in each other's images. Deploy independence comes from the HTTP
   boundary, not from a repository boundary. A later `git subtree` split
   remains possible without protocol changes.
3. **Production safety.** Production containers are live on this host. No
   container is rebuilt, restarted or recreated as part of this work. All
   changes land on a feature branch in an isolated worktree; cutover is a
   separate, explicit step. Image tags used for testing must never collide
   with production tags (`ai-prod-*`), and the parent `ai-prod` compose is not
   edited by the extraction increment.

## Target architecture

```text
voice_gateway (core)
  ESP32 + cameras via go2rtc, VAD/wake-word, echo guards
  ports: STT · TTS · go2rtc · agent adapter
       │
       ├─ LLM_BACKEND=cascade ──► modules/cascade (L1+L2, own deps)
       ├─ LLM_BACKEND=openai|hermes ──► any OpenAI-compatible agent
       ├─ LLM_BACKEND=nanobot ──► Nanobot WS (legacy)
       └─ LLM_BACKEND=opencode ──► OpenCode serve (later increment)

modules/cascade
  L1 jev-router:      classifier/resolver, HA direct, weather, lessons,
                      history, scale, download, NVR, vacuum zones
  L2 smolagents-worker: CodeAgent + tools, honesty vetoes, HA verification
  own deps (feature-gated): Ollama embeddings, Qdrant, HA, expert agent,
                      OMNIROUTE_*, HERMES_*, Kodi, Valetudo
```

## Increment scope

This design covers the whole program; it is executed as separate,
independently testable increments (one plan each):

1. **Cascade module extraction** (this increment): move `services/jev-router`
   and `services/smolagents-worker` to `modules/cascade/`, give the module
   its own compose/env/README/CONTRACT, keep a compatibility symlink
   `services -> modules/cascade` so the existing parent compose build
   contexts keep resolving until cutover, update in-repo CI/tests/docs
   references. No behavior change.
2. **Core de-hardcoding**: remove LAN defaults and TTS-preset URLs from core
   code; generic `openai` backend (model from env, `hermes` as alias);
   fail-fast on unknown `LLM_BACKEND`.
3. **OpenCode adapter**: spike against `opencode serve`, then an adapter
   behind the same `BaseLLMBackend` contract.
4. **Standalone go2rtc profile + optional-core plugins default OFF**
   (Telegram/Face/Identity/SpeakerID/NVR-sync), root compose packaging,
   INSTALL rewrite, production cutover checklist.

## Non-goals

- No change to cascade routing behavior, thresholds, honesty vetoes or
  prompts in increment 1.
- No change to the `/route` SSE wire format (contract v1 is documented, not
  revised).
- No deployment, restart, or parent-compose edit in increment 1.

## Acceptance criteria (increment 1)

- `modules/cascade/` is a self-contained deployable unit: compose builds
  both images from module-local contexts; every secret is an env
  placeholder, never a literal.
- Core tests no longer need `services/` staged under that name; canonical
  paths are `modules/cascade/...` (the symlink only serves the parent
  compose until cutover).
- Existing cascade/gateway test subset passes in test-built images.
- Running production containers are untouched (verified by `docker ps`
  start times before/after).

## Risks

- Path churn breaking CI staging or test `sys.path` inserts — mitigated by
  grep-driven reference updates and running the affected tests in images.
- Symlink `services -> modules/cascade` surprising Docker build contexts —
  mitigated by documenting it as temporary and testing the module compose
  build with a throwaway tag.
- Watchtower is running on this host — test builds must use unique tags,
  never production tags.
