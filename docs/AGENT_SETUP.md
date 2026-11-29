# Agent setup runbook — voice gateway for OpenIPC cameras

This file is written for an AI agent. Give an agent this file and the values
listed under *Inputs*; it should be able to bring the system up without asking
questions the file does not answer. The human-facing overview is
[INSTALL.md](INSTALL.md); this runbook is the executable contract.

## Contract — read before acting

1. Execute the steps **in order**. After every step run its verification
   command and compare with the stated expected output.
2. Stop on the first mismatch. Report the step, the command, the actual output
   and the expected output. Do not "fix" a failed verification by changing the
   verification.
3. Never invent a credential, an address or a stream name. If an input is
   missing, ask the operator for that one value.
4. **Read-only toward cameras.** Do not reboot a camera, restart `majestic`,
   change `/etc/majestic.yaml`, disable or re-register a go2rtc stream, or POST
   audio to a camera directly. Bring the gateway up; let its own heal paths
   handle stream recovery. A state change on a camera requires a fresh,
   explicit instruction for that exact action.
5. Do not modify code or compose files to make an install work. Fix inputs and
   missing prerequisites instead.
6. If the shell has no `docker` CLI but exposes `/var/run/docker.sock`, the
   commands below are the canonical intent: create/start/wait a container
   through the socket API rather than guessing an alternative install path.

## What this system is

A FastAPI service on port **18792**. Its primary microphone source is the RTSP
audio feed of **OpenIPC IP cameras** registered in go2rtc. Each camera room
decodes the wake word locally with Vosk, sends the command to an LLM backend,
and plays the answer back through that camera's `/play_audio` endpoint.
ESP32 satellites are a second, optional source over WebSocket. There is no
separate voice assistant process to start — this one process owns timing,
echo guards, arbitration and playback.

## Inputs — collect before step 1

| Name | Required for | Meaning |
|---|---|---|
| `<HOST>` | both | Linux host address reachable by the cameras |
| `<TOKEN>` | both | non-empty device token; also the OTA access token |
| `<ADMIN_USER>`, `<ADMIN_PASSWORD>` | both | dashboard/REST Basic auth; password ≥ 8 chars, not equal to user |
| `<STT_ENDPOINT>` | speaking | OpenAI-compatible transcription base URL |
| `<TTS_ENDPOINT>` | speaking | OpenAI-compatible speech base URL |
| `<LLM_ENDPOINT>`, `<LLM_KEY>` | speaking (hermes) | OpenAI-compatible chat base URL and key |
| `<ROOM_A>`, `<ROOM_B>`, … | cameras | go2rtc stream names, one per OpenIPC camera |
| `<CAM_IP>`, `<CAM_USER>`, `<CAM_PASS>` | cameras | camera address and RTSP credentials |
| `<HA_URL>`, `<HA_TOKEN>` | full stack | Home Assistant URL and token |
| `<OLLAMA_URL>`, `<QDRANT_URL>` | full stack | local embeddings and dialogue memory |
| `<HERMES_ENDPOINT>`, `<HERMES_KEY>` | full stack | L3 expert answers |
| `<REPO_URL>` | both | URL of this repository to clone |

## Decide the path

- **Minimal gateway** — no cameras yet, or you only need the device/OTA and
  operator API. It does **not** answer spoken commands until STT, an LLM
  backend and TTS are configured. Go to *Path A*.
- **Full stack** — OpenIPC camera rooms are in scope, or the three-level
  cascade is wanted. Go to *Path B*. This is the normal installation for this
  project.

---

## Path A — minimal gateway

**A1. Clone and build**

```sh
git clone <REPO_URL> voice_gateway
cd voice_gateway
docker build -t voice_gateway .
```

Verify: the build ends with `Successfully tagged voice_gateway:latest` (or a
newer BuildKit equivalent) and exit code 0.

**A2. Run on the host network**

```sh
docker run --name voice_gateway --network host \
  -e NANOBOT_TOKEN='<TOKEN>' \
  -e ADMIN_USERNAME='<ADMIN_USER>' \
  -e ADMIN_PASSWORD='<ADMIN_PASSWORD>' \
  voice_gateway
```

Verify: `docker logs voice_gateway | grep -E 'Uvicorn running|Application startup complete'`
returns a line; no traceback in the last 20 log lines.

**A3. Verify the surface**

```sh
curl -fsS http://<HOST>:18792/health
# {"status":"ok"}

curl -s -o /dev/null -w '%{http_code}\n' http://<HOST>:18792/
# 401

curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/api/devices
curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/api/firmware
```

Verify: all four commands succeed with the shown results. A 200 on the bare
dashboard without credentials is a defect, not a convenience.

**A4. Optional — enable speech**

Remove the container and re-run with these added:

```sh
-e WHISPER_URL='<STT_ENDPOINT>/v1/audio/transcriptions' \
-e LLM_BACKEND=hermes \
-e HERMES_API_URL='<LLM_ENDPOINT>' \
-e HERMES_API_KEY='<LLM_KEY>' \
-e TTS_URL='<TTS_ENDPOINT>/v1/audio/speech'
```

Verify: a spoken command produces `Whisper OK` in the log followed by
`speaking:`. No `Whisper OK` with healthy audio means the STT endpoint is
unreachable, not that the room was quiet. `HERMES_API_URL` is the gateway's
own Hermes variable; the router uses `HERMES_URL` and ignores this one.

---

## Path B — full stack with OpenIPC cameras

**B1. Clone this repository and the three public companions**

```sh
git clone <REPO_URL> voice_gateway
cd voice_gateway
git clone https://github.com/zavaruev/coqui-tts-server.git
git clone https://github.com/zavaruev/silero-tts-server.git
git clone https://github.com/zavaruev/identity-service.git
```

Verify: each directory contains a `Dockerfile`.

**B2. Build TTS in dependency order**

```sh
cd coqui-tts-server && docker build -t coqui-tts:latest .
cd ../silero-tts-server && docker compose build
cd ..
```

Verify: `docker images | grep coqui-tts` shows the exact tag
`coqui-tts:latest`. Silero's Dockerfile is `FROM coqui-tts:latest`; building it
first is mandatory. Identity is optional and is built with
`docker compose build` in its own directory.

**B3. Start the optional services you chose**

For each companion: `cp .env.example .env`, replace every placeholder with
your own reachable URL or credential, then `docker compose up -d`.

Verify with `curl -fsS http://<HOST>:5051/health` (Coqui),
`http://<HOST>:5053/health` (Silero), `http://<HOST>:18794/health` (identity,
if installed). The Silero `/health` returns `"ready": true` only after warm-up.

**B4. Provide the Vosk wake model**

The model is **not** in this repository and is **not** downloaded at build
time. Download and unpack it so this directory exists in the repository root:

```sh
curl -fsSL -o /tmp/vosk-ru.zip \
  https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip
mkdir -p config
unzip -q /tmp/vosk-ru.zip -d config/
# result: config/vosk-model-small-ru-0.22/
```

Verify: `test -f config/vosk-model-small-ru-0.22/conf/model.conf && echo OK`.
Without it, each room logs a warning and silently falls back to the acoustic
head, which cannot reliably hear the wake word.

**B5. Write the compose file**

This repository ships no compose file. Save the following verbatim as
`docker-compose.yml` in the repository root:

```yaml
services:
  voice_gateway:
    build: .
    network_mode: host
    environment:
      - NANOBOT_TOKEN=<TOKEN>
      - ADMIN_USERNAME=<ADMIN_USER>
      - ADMIN_PASSWORD=<ADMIN_PASSWORD>
      - LLM_BACKEND=cascade
      - ROUTER_URL=http://localhost:8091
      - WHISPER_URL=<STT_ENDPOINT>/v1/audio/transcriptions
      - TTS_URL=<TTS_ENDPOINT>/v1/audio/speech
      - GATEWAY_LOG_DIR=/app/logs
    volumes:
      - ./config:/app/config:ro
      - ./logs:/app/logs
    depends_on:
      - jev-router
      - smolagents-worker
  jev-router:
    build: ./services/jev-router
    network_mode: host
    environment:
      - OLLAMA_URL=<OLLAMA_URL>
      - EMBED_MODEL=qwen3-embedding:0.6b
      - QDRANT_URL=<QDRANT_URL>
      - HA_URL=<HA_URL>
      - HA_TOKEN=<HA_TOKEN>
      - WORKER_URL=http://localhost:8092
      - HERMES_URL=<HERMES_ENDPOINT>
      - HERMES_API_KEY=<HERMES_KEY>
  smolagents-worker:
    build: ./services/smolagents-worker
    network_mode: host
    environment:
      - OLLAMA_URL=<OLLAMA_URL>
      - EMBED_MODEL=qwen3-embedding:0.6b
      - QDRANT_URL=<QDRANT_URL>
      - HA_URL=<HA_URL>
      - HA_TOKEN=<HA_TOKEN>
      - HERMES_URL=<HERMES_ENDPOINT>
      - HERMES_API_KEY=<HERMES_KEY>
      - HERMES_MODEL=hermes-agent
```

`TTS_BACKEND` is deliberately unset: `TTS_URL` is then used exactly as given.
The router's expert uses `HERMES_URL`; the gateway's own Hermes path would use
`HERMES_API_URL`. They are different variables.

**B6. Configure cameras**

Add to the gateway service's `environment:` list, one block per stream:

```yaml
      - DISABLE_CAMERAS=false
      - CAMERA_STREAMS=<ROOM_A>,<ROOM_B>
      - GO2RTC_SOURCE_URL_<ROOM_A>=rtsp://<CAM_USER>:<CAM_PASS>@<CAM_IP>/stream=0#backchannel=1
      - WAKE_VOSK_MODEL_<ROOM_A>=config/vosk-model-small-ru-0.22
      - CAMERA_PLAY_AUDIO_URL_<ROOM_A>=http://<CAM_IP>/play_audio
      - CAMERA_WEBRTC_<ROOM_A>=false
```

Rules, all measured: copy the go2rtc URL **verbatim** with credentials and
`#backchannel=1`, or the self-healer will re-register a dead stream; set
`CAMERA_WEBRTC_<NAME>=false` for a camera with `/play_audio`; leave
`CAMERA_PAUSE_ENDPOINT[_<NAME>]` and `CAMERA_STREAMING_STT[_<NAME>]` off until
that room's own logs have been read. Per-room variables use the uppercase
stream name, hyphens included.

**B7. Start and verify**

```sh
mkdir -p config logs
docker compose up -d --build voice_gateway jev-router smolagents-worker
curl -fsS http://<HOST>:18792/health
curl -fsS http://<HOST>:8091/health
docker logs voice_gateway | grep 'vosk diag' | tail -5
```

Verify: both health calls return HTTP 200; `vosk diag` shows `chunks`
advancing at about 12.5 per second per room (80 ms chunks = real time). A lower
rate means the camera link is slow — a stretched signal contains no word.
`triggers` should change only when the wake word is actually spoken; check
`hyp=` and the drop counters before judging a silent room.

**B8. Verify playback**

Look for a line like `play_audio 3.91s audio in 1.68s (x0.4)` in the gateway
log after a real answer. A ratio below 1.0 is healthy; 3 or more means
stuttering. Do not send test tones to a camera to investigate this — use the
log ratio and, with the operator's agreement, one quiet spoken phrase judged
by ear.

## Verification matrix

| Check | Command | Expected |
|---|---|---|
| Liveness | `curl -fsS http://<HOST>:18792/health` | `{"status":"ok"}` |
| Auth fail-closed | `curl -s -o /dev/null -w '%{http_code}' http://<HOST>:18792/` | `401` |
| Auth works | `curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/api/devices` | exit 0 |
| L1 router | `curl -fsS http://<HOST>:8091/health` | exit 0 |
| Wake input rate | `docker logs voice_gateway \| grep 'vosk diag'` | `chunks` ≈ 12.5/s per room |
| Wake decoded | `docker logs voice_gateway \| grep 'VOSK WAKE'` | one fire per spoken word |
| STT reached | `docker logs voice_gateway \| grep 'Whisper OK'` | transcript present after a command |
| Playback | `docker logs voice_gateway \| grep play_audio` | ratio < 1.0 healthy |

## Stop conditions

- Any verification does not match its expected output.
- A required input is missing: ask for it, do not guess.
- `Whisper empty` with healthy levels: treat as a failed STT call, not silence;
  check the endpoint and the log line reporting the transport error.
- A room does not wake but `vosk diag` shows the model loaded and real-time
  chunks: stop and report; do not lower thresholds or change camera gain.
- A camera is unreachable: report it. Restarting or reconfiguring hardware is
  never part of this runbook.

## Final report format

Return exactly four sections:

1. **Path** — `A` or `B`, and which optional services were started.
2. **Steps** — step id → `PASS` or `FAIL`, with the verification command.
3. **Failures** — step id, actual output, expected output, and the input or
   prerequisite you believe is missing.
4. **State** — what is running now, plus an explicit line stating that no
   camera was restarted, reconfigured or rebooted.
