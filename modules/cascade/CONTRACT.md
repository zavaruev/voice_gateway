# Cascade Module Contract — v1

The wire contract between `voice_gateway` (core) and this module. The gateway
side is `backends.CascadeBackend`; the module side is `jev-router` (L1) and
`smolagents-worker` (L2). This document describes the implementation as it
exists today; changing any of it is a contract version bump.

## Endpoints

| Endpoint | Service | Purpose |
|---|---|---|
| `POST /route` | jev-router (L1) | One voice turn in, SSE event stream out |
| `GET /weather` | jev-router (L1) | Weather payload reused by L2 tools |
| `GET /health` | jev-router (L1) | Liveness |
| `POST /invoke` | smolagents-worker (L2) | One complex turn, SSE stream with heartbeats |
| `GET /health` | smolagents-worker (L2) | Liveness |

## `POST /route` request

JSON body:

- `text` (string, required) — the transcript.
- `session_id` (string) — stable per-device session id; keys dialogue history.
- `stream_name` (string) — room/device name the utterance came from.
- `room` (string, optional) — default-area hint (Telegram `/room` binding);
  omitted when empty. Used only as a resolver default, never as history key.
- `persona` (string, optional) — per-address persona (e.g. `dobbi`).
- `honorific` (string, optional) — speaker honorific for persona phrasing.

## `POST /route` SSE events

Server-sent events, each `data: <json>`; stream ends with `[DONE]` or `done`.

- `route` — routing verdict chosen: fields `route`, `confidence`, `reason`.
  Routes: `easy_action`, `easy_query`, `chat`, `complex_logic`, `expert`
  (plus deterministic sub-routes reported via `reason`, e.g. `download_request`).
- `sentence` — one speakable sentence, fields `text` and optional `emotion`
  (structured emotion tag stripped from the text; `sad`/`angry` slow TTS).
- `progress` — L2 heartbeat phrase, field `text`. Progress is **not** content:
  it must not suppress the gateway-side apology if the turn later fails.
- `error` — failure, field `message`. If no sentence was spoken yet, the
  gateway speaks its apology instead of leaving the room silent.
- `done` — terminal event, fields `route`, `elapsed`.

Unknown event types are ignored by the gateway consumer.

## Ack semantics (gateway-owned)

Ack phrases («Секунду, занимаюсь…») are the gateway's responsibility
(`CascadeBackend`), not the module's: immediate ack on `complex_logic` /
`expert`, 3 s delayed ack on fast routes, cancelled by the first real
`sentence`. The module only emits `progress` heartbeats (at most every
20 s; worker default 15 s) while L2 runs.

## Timeouts

- Gateway side: total 300 s per turn, 60 s socket-read silence.
- L1 → L2: `WORKER_TIMEOUT` 120 s (worker's own hard cap).
- L1 → expert chat: `CHAT_TOTAL_TIMEOUT` 90 s including failover.
- L2 → expert tool: `EXPERT_TIMEOUT` 25 s (must stay well below the
  gateway's 90 s turn watchdog).

## Guarantees the gateway relies on

- Every `/route` stream terminates (`done`, `[DONE]`, or connection close);
  a missing terminal event surfaces to the user as the spoken apology, never
  as a hung microphone.
- Deterministic L1 actions are never restyled by persona: persona changes
  phrasing of chat answers only, never the executed action.
- A reply claiming a side effect must be backed by a verified tool result
  (L2 honesty veto); unverifiable success is reported as failure.
- This file is the normative description of the v1 contract; on conflict
  with code, the code wins until this file is updated in the same change.
