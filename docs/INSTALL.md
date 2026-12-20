# Installation

This guide installs `voice_gateway`: a FastAPI service that terminates ESP32
satellite WebSockets and, optionally, the audio feeds of OpenIPC cameras, runs
VAD, wake-word detection, STT and speaker ID, then hands the transcript to a
pluggable LLM backend and speaks the answer back to the device that asked.

There are two supported ways to install it. Read *Choose a path* first: they
deliver very different things, and the smaller one is deliberately not a
talking assistant on its own.

## Choose a path

| Path | What you get | What you must supply |
|---|---|---|
| **Minimal gateway** | The gateway process: `/health`, the operator dashboard, device registry, OTA handshake, firmware upload, and authenticated ESP32 WebSocket sessions. No cameras, no optional services. | A non-empty device token and admin credentials. To answer speech you must additionally point it at an STT endpoint, an LLM backend and a TTS endpoint. |
| **Full stack** | The gateway plus the three-level cascade (`jev-router` L1, `smolagents-worker` L2, an external expert LLM L3), three switchable TTS engines, speaker ID, and camera sessions with decoding-based wake word. | Home Assistant, Ollama embeddings, Qdrant, an OpenAI-compatible STT endpoint, go2rtc, and (for rooms with microphones) OpenIPC cameras. Optional: the identity and face services. |

**A bare `voice_gateway` container cannot answer a spoken command.** It accepts
the device, authenticates it and exposes the operator API; speech handling needs
three endpoints. This is stated here rather than left for you to discover from
an empty reply: the defaults in the image point at services that exist only in
the original home network.

The rest of this guide uses placeholders: replace `<HOST>`, `<TOKEN>`,
`<ADMIN_USER>`, `<ADMIN_PASSWORD>`, `<STT_ENDPOINT>`, `<LLM_ENDPOINT>` and the
like with your own values. No credentials or device addresses are included.

## System requirements

| Item | Requirement | Basis |
|---|---|---|
| Operating system | Linux with Docker Engine and the Compose plugin. Host networking is used by the gateway and the cascade services, which behaves differently on Docker Desktop and remote daemons. | Required by the deployment |
| CPU | Minimum: 4 cores for the gateway plus an STT endpoint. Recommended for the full stack: 8 or more cores when local embeddings, Qdrant and two TTS services run on the same host. | Sizing advice, not a measured floor |
| Measured gateway cost | About 0.3 of one core with one camera and about 1.05 cores with eight cameras. The published TTS services are GPU-backed; their CPU path works but is much slower. | Measured on the production host |
| Measured production host | 24 cores, 47 GB RAM. This is the machine the numbers below were taken on, not a minimum. | Measured |
| Memory | 8 GB for the minimal path, 16 GB or more for the full stack. A local Whisper model and two GPU TTS containers raise this. | Sizing advice |
| Disk | Space for Docker images, plus about 1.7 GB downloaded on first start by Coqui XTTS, about 147 MB baked into the Silero image, and a Vosk wake model you download yourself (45 MB compressed, roughly 88 MB unpacked), plus anything you enable for utterance dumps. | Published component sizes |
| GPU | Optional for the minimal path. For the full stack: an NVIDIA GPU with the container toolkit. The published Coqui and Silero compose files pass the first visible GPU (`device_ids: ['0']`) and document the two-instance variant. Whisper runs best on a GPU. | Published component requirements |
| Network | Ports 18792 (gateway WebSocket/REST), 18793 (proactive MCP), 8091/8092 (cascade L1/L2), 5050–5054 (TTS), 18794 (identity), 8554 and 1984 (go2rtc RTSP/API), 8123 (Home Assistant), 11434 (Ollama), 6333 (Qdrant), 8000 (STT), 8001 (speaker ID), 8090 (face API). | Compose and code defaults |
| Cameras | OpenIPC cameras with an enabled ONVIF AudioOutput are needed for replies over `/play_audio`; without it the endpoint answers 200 and plays nothing. A stable WiFi link matters: one link carries both the outgoing stream and the incoming playback request. | Measured on the production cameras |

## Path A — minimal gateway

### 1. Get the source

```sh
git clone <GATEWAY_REPO_URL> voice_gateway
cd voice_gateway
```

### 2. Choose credentials

- `<TOKEN>` must be non-empty. Every satellite WebSocket compares its token
  against this value in constant time; an empty value rejects every socket.
- Set both `<ADMIN_USER>` and `<ADMIN_PASSWORD>`. If either is empty, the
  dashboard and REST API answer **401**, deliberately, rather than opening
  themselves. The password must be at least 8 characters and different from
  the username.

### 3. Build and run

The repository ships a root compose for exactly this path (gateway only;
the optional `cameras` profile adds an example go2rtc):

```sh
cp .env.example .env    # fill in NANOBOT_TOKEN, ADMIN_USERNAME, ADMIN_PASSWORD
docker compose up -d --build
```

Equivalent without compose:

```sh
docker build -t voice_gateway .
docker run --name voice_gateway --network host \
  -e NANOBOT_TOKEN='<TOKEN>' \
  -e ADMIN_USERNAME='<ADMIN_USER>' \
  -e ADMIN_PASSWORD='<ADMIN_PASSWORD>' \
  voice_gateway
```

`--network host` is not optional: ESP32 satellites connect to `<HOST>:18792`
from the LAN, and an unpublished bridge container is unreachable. It also keeps
the host name in the OTA response correct.

### 4. Verify what the bare gateway does

```sh
curl -fsS http://<HOST>:18792/health
# {"status":"ok"}

curl -s -o /dev/null -w '%{http_code}\n' http://<HOST>:18792/
# 401 — without Basic credentials

curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/api/devices
curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/api/firmware
curl -u '<ADMIN_USER>':'<ADMIN_PASSWORD>' -fsS http://<HOST>:18792/ota
```

An ESP32 connects to `ws://<HOST>:18792/?token=<TOKEN>` with its MAC in the
`device-id` header. A successful connection is logged as a device-connected
session and answered with a `hello` frame describing Opus, 16 kHz mono and
60 ms frames. Device registration and OTA firmware delivery work at this
point; spoken commands do not.

### 5. Making it answer speech

Add the three endpoints when you are ready:

```sh
docker rm -f voice_gateway
docker run --name voice_gateway --network host \
  -e NANOBOT_TOKEN='<TOKEN>' \
  -e ADMIN_USERNAME='<ADMIN_USER>' \
  -e ADMIN_PASSWORD='<ADMIN_PASSWORD>' \
  -e WHISPER_URL='<STT_ENDPOINT>/v1/audio/transcriptions' \
  -e LLM_BACKEND=hermes \
  -e HERMES_API_URL='<LLM_ENDPOINT>' \
  -e HERMES_API_KEY='<LLM_KEY>' \
  -e TTS_URL='<TTS_ENDPOINT>/v1/audio/speech' \
  voice_gateway
```

- `WHISPER_URL` is an OpenAI-compatible transcription endpoint; the request
  carries the `model` field, so a server that ignores it still works.
- `LLM_BACKEND` selects `nanobot` (a WebSocket brain), `hermes`/`openai`/`agent`
  (an OpenAI-compatible chat endpoint; `LLM_MODEL` names the model),
  `opencode` (an `opencode serve` server over its HTTP API) or `cascade`
  (the L1/L2/L3 stack described in *Path B*). The matching URL variables are
  `NANOBOT_WS_URL`, `HERMES_API_URL`, `OPENCODE_URL` (default
  `http://127.0.0.1:4096`) or `ROUTER_URL`. For `opencode` you may also set
  `OPENCODE_PASSWORD` (server basic-auth password), `OPENCODE_MODEL`
  (`providerID/modelID`), `OPENCODE_AGENT` and `OPENCODE_ACK_DELAY`; an
  unknown backend name is a startup error, not a silent fallback.
- `TTS_URL` is an OpenAI-compatible speech endpoint. `TTS_BACKEND` can name a
  boot preset (`edge`, `coqui` or `silero`); leave it empty to use the URL and
  voice variables exactly as given. Presets carry no hardcoded addresses:
  their URLs come from `TTS_EDGE_URL`, `TTS_COQUI_URL` (plus optional
  `TTS_COQUI_STREAM_URL`) and `TTS_SILERO_URL`, and switching to a preset
  without its URL is refused. `POST /api/tts/backends/{name}` switches
  engines on live sessions without a restart.
- `SPEAKER_ID_URL` is optional. Without it the gateway still transcribes and
  answers; it simply cannot address the speaker by name.

## Path B — full stack

This path brings up the cascade used in production. It is several projects, not
one compose file: the gateway and its two L1/L2 services live in the `ai-prod`
compose project, and the TTS and identity services are separate public repos.

### 1. Services and ports

| Service | Source | Port | Role |
|---|---|---|---|
| `voice_gateway` | this repository | 18792 / 18793 | Device sessions, audio front half, playback, proactive MCP |
| `jev-router` | `modules/cascade/jev-router/` in this repository | 8091 | L1: classify, resolve slots offline, call Home Assistant |
| `smolagents-worker` | `modules/cascade/smolagents-worker/` in this repository | 8092 | L2: multi-step tool use with honesty vetoes |
| `edge_tts` | this deployment | 5050 | OpenAI-compatible relay, fallback voice |
| STT | external, not published | 8000 | Whisper-compatible transcription |
| Coqui TTS | `https://github.com/zavaruev/coqui-tts-server` | 5051, 5052 | XTTS v2, including the streaming endpoint |
| Silero TTS | `https://github.com/zavaruev/silero-tts-server` | 5053, 5054 | Russian v5 TTS, warm before the port opens |
| Identity | `https://github.com/zavaruev/identity-service` | 18794 | Profiles, voice and face enrollment, operator UI |
| Home Assistant | external | 8123 | Entity states and services |
| Ollama / Qdrant | external | 11434 / 6333 | Local embeddings and dialogue memory |
| go2rtc | external, normally from the NVR | 8554 / 1984 | Camera stream registry |
| Speaker ID / face API | external | 8001 / 8090 | Speaker embeddings and face recognition |

STT is external on purpose: the local Whisper compose in this house served a
different model from the one the gateway requests, so publishing it would have
been misleading. Point `WHISPER_URL` at an endpoint you control.

### 2. Publishable companion services

```sh
git clone https://github.com/zavaruev/coqui-tts-server.git
git clone https://github.com/zavaruev/silero-tts-server.git
git clone https://github.com/zavaruev/identity-service.git
```

Build Coqui first. The Silero Dockerfile starts from `coqui-tts:latest` and
will not resolve without that tag:

```sh
cd coqui-tts-server && docker build -t coqui-tts:latest .
cd ../silero-tts-server && docker compose build
cd ../identity-service && docker compose build
```

For each service: copy `.env.example` to `.env`, fill in your own credentials
and reachable URLs, then `docker compose up -d`. Check each with its own
`/health` endpoint before starting the gateway. Replace the default host IPs in
those examples with your own addresses.

### 3. Gateway, L1 and L2

This repository does not ship a compose file. Save the following as
`docker-compose.yml` in the repository root — the build contexts are relative
to that file:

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
    build: ./modules/cascade/jev-router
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
    build: ./modules/cascade/smolagents-worker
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

`TTS_BACKEND` is deliberately absent: with it unset, `TTS_URL` is used exactly
as given. The edge relay on port 5050 is not defined in this snippet, so point
`TTS_URL` at a reachable speech service, for example the published Silero one.

The essential variables are:

| Variable | Purpose |
|---|---|
| `LLM_BACKEND=cascade` | Use the three-level router |
| `ROUTER_URL` | L1 endpoint, normally `http://localhost:8091` |
| `WORKER_URL` | L2 endpoint, normally `http://localhost:8092` |
| `WHISPER_URL`, `TTS_URL`, `TTS_BACKEND` | Audio endpoints and voice preset |
| `HA_URL`, `HA_TOKEN` | Home Assistant, used by L1 and L2 |
| `OLLAMA_URL`, `EMBED_MODEL`, `QDRANT_URL` | Local classifier embeddings and memory |
| `HERMES_URL`, `HERMES_API_KEY` | Expert answers for L3 |
| `NANOBOT_TOKEN`, `ADMIN_USERNAME`, `ADMIN_PASSWORD` | Device and operator authentication |

The two Hermes names are **not interchangeable**: the gateway's own
`LLM_BACKEND=hermes` path reads `HERMES_API_URL` (see Path A), while the
router's L3 expert reads `HERMES_URL`. Set the variable belonging to the path
you actually run; the other one is ignored without a warning.

Create the host directories and start all three:

```sh
mkdir -p config logs
docker compose up -d --build voice_gateway jev-router smolagents-worker
```

A single-backend deployment is also valid: set `LLM_BACKEND=hermes` or
`nanobot` and do not start the cascade services.

### 4. Cameras

The decoding wake word needs a model that is **not in this repository**: it is
excluded from the Docker build and is not downloaded at build time. Download
`https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip` and unpack
it so that `config/vosk-model-small-ru-0.22` exists in the repository root.
The compose snippet above bind-mounts `./config` into `/app/config`, which is
where the gateway looks for it. Without the model, `WAKE_VOSK_MODEL_<NAME>`
logs a warning and the room falls back to the acoustic head, which cannot hear
this wake word reliably.

Cameras are off until you name their streams:

```sh
DISABLE_CAMERAS=false
CAMERA_STREAMS=<ROOM_A>,<ROOM_B>
GO2RTC_SOURCE_URL_<NAME>='rtsp://<CAM_USER>:<CAM_PASS>@<CAM_IP>/stream=0#backchannel=1'
WAKE_VOSK_MODEL_<NAME>=config/vosk-model-small-ru-0.22
CAMERA_PLAY_AUDIO_URL_<NAME>=http://<CAM_IP>/play_audio
CAMERA_WEBRTC_<NAME>=false
```

Three rules matter here, all of them learned from broken rooms:

- The go2rtc source URL must be copied **verbatim**, including credentials and
  `#backchannel=1`. The gateway's self-healer cannot recover those from
  go2rtc's own listing, and a stream re-registered without them goes silent.
- Set `CAMERA_WEBRTC_<NAME>=false` for a room that has `/play_audio`. The
  WebRTC session carries no audio this gateway uses, and an abandoned offer
  can fill the camera's send queue and block its single media thread.
- `CAMERA_PAUSE_ENDPOINT[_<NAME>]` and `CAMERA_STREAMING_STT[_<NAME>]` are
  opt-in. They change *when* a command is dispatched. Read that room's own
  `UTTERANCE END` lines and replay its own recordings before enabling either.

Per-room variables are built from the uppercase stream name. A stream name
containing a hyphen produces a variable with a hyphen; that is valid in a
container environment.

### 5. Verify the whole path

```sh
curl -fsS http://<HOST>:18792/health
curl -fsS http://<HOST>:8091/health
docker logs voice_gateway | grep 'vosk diag' | tail -5
```

In `vosk diag`, `chunks` should advance at about 12.5 per second per room
(80 ms chunks, i.e. real time). A lower number means the audio link is slow;
a stretched signal contains no word for any decoder. Check `triggers`, the
decoder's own `hyp=` and the drop counters: `muted` frozen while `echo`
climbs means room noise is being claimed as our own playback.

Successful playback logs `play_audio <seconds> of audio in <seconds> (<ratio>)`.
A ratio below 1.0 is healthy; a ratio of 3 or more means stuttering. If a room
stutters while other rooms do not, compare the camera's wireless association
and signal quality before changing any audio setting.

## Troubleshooting

| Symptom | Instrument | What to do |
|---|---|---|
| Every ESP32 socket is rejected | Gateway log at startup | Set `NANOBOT_TOKEN` to a non-empty value and reconnect |
| Dashboard answers 401 with "credentials not configured" | `curl -i http://<HOST>:18792/` | Set both `ADMIN_USERNAME` and `ADMIN_PASSWORD` |
| Satellites cannot reach the gateway | Inspect the container network mode | Use `--network host` or `network_mode: host`; a published bridge port is not enough |
| Room does not wake | `vosk diag`, then `CAMERA_VOSK_DUMP_<NAME>` | Confirm the word is in the decoder's own bytes before touching thresholds; a room with nobody in it and a dead microphone look identical |
| Audio arrives at a fraction of real time | `chunks` rate and the gateway's rate watchdog | Check the camera's link and media stage; a restart of the gateway cannot fix a camera's uplink |
| Voice stutters | `play_audio` ratio, camera wireless association | Prefer a strong association to the main access point over a weak repeater fringe |
| `/play_audio` returns 200 but the room is silent | Camera's ONVIF AudioOutput | Enable the output on the camera and re-register the go2rtc stream |
| Microphone suddenly reads the noise floor everywhere | Camera config check | A firmware update may have dropped `audio.volume` and other keys; restore them and re-check after applying |
| Replies are replaced by an apology | TTS service health and gateway log | Check the TTS endpoint; switch engines at runtime with `POST /api/tts/backends/{name}` while diagnosing |

## Updating and rollback

- A plain restart is enough when the changed file is bind-mounted. A rebuild
  and container recreate are required when the change is baked into the image
  or when an environment variable changed. The dashboard UI
  (`templates/index.html`) is baked into the image: UI changes need a rebuild,
  not a restart.
- Rebuild images from source rather than copying individual scripts into a
  running container: a stale script inside an image fails in ways that look
  like a missing feature.
- To fall back from the cascade, set `LLM_BACKEND=hermes` or `nanobot` and
  recreate the gateway. The other services may keep running unused.
- Keep a host-backed log directory via `GATEWAY_LOG_DIR`: the container's own
  log dies with a recreate, and the history is what makes an intermittent
  fault diagnosable.

## Further reading

- [README](../README.md) — architecture, feature overview and design rules
- [Reference](REFERENCE.md) — full environment tables, REST API, known issues and changelog
