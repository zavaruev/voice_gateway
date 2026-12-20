# Voice Gateway

![version](https://img.shields.io/badge/version-v2.94-blue)
[![tests](https://github.com/zavaruev/voice_gateway/actions/workflows/tests.yml/badge.svg)](https://github.com/zavaruev/voice_gateway/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![backend](https://img.shields.io/badge/AI%20backend-Cascade-orange)
[![license](https://img.shields.io/badge/license-AGPL--3.0--or--later%20%2B%20commercial-blue)](LICENSE)
[![stars](https://img.shields.io/github/stars/zavaruev/voice_gateway?style=flat&logo=github&color=yellow)](https://github.com/zavaruev/voice_gateway/stargazers)
[![issues](https://img.shields.io/github/issues/zavaruev/voice_gateway)](https://github.com/zavaruev/voice_gateway/issues)

> **A voice gateway for OpenIPC IP cameras.** Every camera microphone becomes an always-on room input, and every answer comes back out of that same camera's speaker. ESP32 satellites join the same pipeline.

**Automated setup:** give an agent [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md) — a deterministic runbook with exact commands, expected outputs and stop conditions. For the human overview and system requirements see [docs/INSTALL.md](docs/INSTALL.md).

![architecture](docs/images/architecture.svg)

FastAPI service on port **18792** that terminates the RTSP audio feed of every OpenIPC camera (and the WebSocket of every ESP32 satellite), runs VAD, decoding-based wake word, STT and speaker ID, hands the transcript to a pluggable LLM backend, and streams the answer back through the camera's `/play_audio` endpoint or the satellite's speaker.

---

## Installation

Two supported paths, described in full in [docs/INSTALL.md](docs/INSTALL.md):

| Path | Use it when | Needs |
|---|---|---|
| **Minimal gateway** | you want the device and OTA surface without the rest of the stack | a non-empty device token and admin credentials |
| **Full stack** | you want spoken commands from satellites and cameras | STT, LLM and TTS endpoints, Home Assistant, local embeddings and go2rtc |

A bare gateway accepts satellites and serves the operator API, but it **cannot
answer a spoken command** until STT, an LLM backend and TTS are configured.
The guide covers system requirements, exact commands, verification and rollback.

---

## Why this and not something else

Home Assistant's own voice stack (Wyoming + ESPHome satellites) is the right answer if everything you own already lives inside HA. This project exists for the three things it does not cover:

| | HA + ESPHome / Wyoming satellites | **voice_gateway** |
|---|---|---|
| Microphone hardware | a purpose-built satellite board | **every ESP32 you already have, plus the mics inside your OpenIPC cameras** (RTSP backchannel, no firmware change) |
| Who answers | one conversation agent | a 3-level cascade: offline intent router → code agent with honesty vetoes → any OpenAI-compatible LLM |
| Several rooms hearing one utterance | preferred-satellite selection | per-chunk arbitration with a proximity steal (the room 5× louder takes the wake) and per-room wake thresholds |
| Who is speaking | — | CAMP++ speaker embeddings, cross-device speaker lock |
| False-wake protection | per-device threshold | an 8-gate cascade (echo ring, appliance noise, distance, clipping, crest factor, …) with a Whisper confirm-rescue band instead of silence |

The camera subsystem runs **five rooms** — `livingroom`, `kitchen`, `entrance1`, `camera-corridor1` and `balcony`. The wake word there is detected by **decoding** it with a local vosk model (`vosk_wake.py`, 88 MB, CPU-only, one per process shared by all rooms) rather than by scoring it acoustically: a head trained on 27 recordings of the word learned the envelope instead of the word and fired 114–229 times per hour on the television. Measured on the living room: 5/5 live detections, 0 false accepts over 7 minutes of TV. Set `WAKE_VOSK_MODEL_<NAME>` to enable per room; without it a room keeps the acoustic path. Since v2.82 the same decoder accepts **two address words** — see *Two address words* below.

Two lessons from bringing the rooms up are worth stating here, because both cost a day each and neither is visible in the code:

- **`audio.volume` must be *applied*, not just written.** The OpenIPC web UI writes the value to `/etc/majestic.yaml` and keeps the old one in memory until you press apply. A camera left on `volume: 30` read `rms 4` (−77.8 dB) with `volume: 100` already sitting in the config file, and looked indistinguishable from dead hardware — a 700× gap from a healthy room that announced itself nowhere in the log. Re-reading the file is not evidence that a setting is in force.
- **A room that does not wake and a room with nobody in it are indistinguishable from one measurement.** Every conclusion that a microphone was deaf came from a recording made while the room was empty. `CAMERA_VOSK_DUMP_<NAME>` (below) exists because that is the mistake you cannot catch by trying harder.
- **Two rooms stutter and two do not, on identical hardware, identical firmware and identical config — because of where the access point is.** Every camera here runs on `wlan0`, and the WiFi signal orders the rooms: 80/64 and 77/63 are the two fast rooms, 60/42 the corridor, and the kitchen has been seen at both 30/63 (0.29×) and 1.06× on the same hardware. `majestic` is single-threaded and one link carries both directions — the outgoing stream and the incoming `POST /play_audio` — so when it cannot keep up its output audio channel does not get data in time: `Device 0 is empty`, which is what stuttering *is*. Three days were spent comparing what was inside the cameras before anyone read `/proc/net/wireless`. **"Same hardware, same firmware, same config" is only what you checked.**
- **RETRACTED (17.10.2026): "capture speed predicts the stutter" — it predicts only the capture side.** Measured on the same day: the corridor delivers its stream at 0.96–0.79× while its `/play_audio` runs at ×4.45, with `Send-Q` 0 and no unread peer anywhere. Playback has its own cause and its own signature, and the two have to be measured separately. This sentence was written into 2.40 and it was wrong.

See [`docs/REFERENCE.md`](docs/REFERENCE.md) → *Known Issues & Current Problems*.

### Numbers from the production log

| What | Measured |
|---|---|
| Simple command, L1 fast path (after STT) | **0.08–0.23 s** («выключи свет в гостиной» → 0.08–0.11 s) |
| Weather on the deterministic L1 route | **0.38 s** |
| L2 turn with a verified side effect | **3.2–4.0 s** |
| Wake debounce | ~240 ms (2 of 3 chunks); a single chunk ≥ 0.68 fires immediately |
| Wake window / watchdog | 15 s / 90 s |
| Test suite | 1392 passed, 6 skipped; 67 files |

---

## Review hardening (v2.94)

A fresh-eyes review of the whole tree (13.12.2026), fixed in descending order of importance. The through-line: most findings were the project's own recurring class — *a guard that cannot fire*.

- **Reproducibility**: the live NVR modules (`nvr_events.py`, `nvr_voice_config.py`, router `nvr.py`/`vacuum_zones.py`) and the `identity/` service are now in git; local agent workspaces, capture dumps and run outputs are gitignored and dockerignored (~1.3 GB no longer rides the build context, and none of it can be staged by accident).
- **Speech honesty**: L1 and L2 now share ONE on/off verdict (sensorless state alone proves nothing, in both services, one read schedule); the worker is single-flight with a per-turn deadline its side-effect tools refuse to cross; `media_control` treats unverifiable-after-call as failure, not success; the light-automation tie/restore honour HA's rejection instead of logging success; a reminder request can no longer be routed as an executable easy action.
- **Loop & timeouts**: MP3 decode moved off the event loop in both playback paths; Hermes/Nanobot gained wire timeouts (the chat failover shares one 90 s budget); provider circuit breakers persist across calls (they were rebuilt per call and could never trip) and an empty Whisper result is silence, not a provider failure; camera audio is processed by one bounded consumer (drop-oldest, counted) instead of an unreferenced task per chunk; ffmpeg's stderr is drained continuously; the loop-stall watchdog is a thread on a heartbeat with timestamped dumps (the old fuse caught the monitor itself in 25 of 57 dumps).
- **CI honesty**: CI stages the ONNX models (the ring-buffer tests silently skipped before), pins the skip set by junit allowlist, builds the router/worker images and runs the worker tests inside the worker image; the doc gates, watchdog self-test and ruff (pyflakes) run in CI; all dependencies are pinned to the live containers' versions. The long-standing ring-buffer failure is fixed: it was `ort.InferenceSession` mock pollution from `test_engine.py`, isolated in `conftest.py` — the suite is fully green for the first time.
- **Structure**: `_vad_process` (~800 lines) is now six phase methods behind a thin locked orchestrator; `_handle` (783 lines) is classify/preflight/dispatch helpers behind a 155-line orchestrator; the hint/area tables are union-synced with value-equality tests; facet semantics and sentence splitting are single implementations byte-identical across the three images (`onoff_verify.py`, `sentence_split.py`); the dead legacy processor chain and other unreachable code are deleted (~900 lines).

---

## Download requests (v2.92)

A spoken request to download a series or film takes a deterministic path instead of a tool agent: `modules/cascade/jev-router/download.py` parses the command, calls the `search_and_download` tool of the torrent-updater MCP server, and speaks at two moments only.

1. **Immediately**, before the browser call: `Пытаюсь скачать.` (for Добби, `Домовой пытается скачать, сэр.` / `…мэм.`). The acknowledgement says the request was heard, never that a torrent was added.
2. **After the add**: `Скачивается третий сезон Симпсонов.` A definite refusal says `Не нашла подходящего релиза.`; a timeout that may have added the torrent says `Не удалось подтвердить добавление в закачки.` Neither outcome is retried through Hermes, because the add may already have happened.

This matters because a RuTracker search with a Cloudflare challenge took **2 min 24 s** on 28.11.2026 (12:29:47 → 12:32:11 MSK); without the first sentence the room was silent for the whole search. The factual confirmation is still emitted only after the add — the early sentence is an acknowledgement, not a completion claim.

**Text normalisation** is general, not a list of titles (`modules/cascade/jev-router/query_norm.py`, `pymorphy3==2.0.6` in both the router and gateway requirements):

- A declined object is sent in the form RuTracker indexes: `Симпсонов → Симпсоны` (plural nominative for plural inflected words), `серию → серия`, `Черного зеркала → Чёрное зеркало` (an adjective before a noun agrees with it).
- A conjugated download verb is brought to the infinitive: `скачает`, `загрузил`, `скачивает` all reach the download route, so the form Whisper happened to write does not change the route.
- Guards keep this narrow: past tense (`скачал серию…`) is a report, not an order; a preceding `не`/`нет` refuses; a capitalised proper name whose stem would change (`Влада → Влад`) is sent unchanged; an unknown token is passed through.

The browser search itself must have the **current** scripts in the image: a container running an old `rutracker_scraper.py` failed with `RutrackerScraper has no attribute attach` before reaching the tracker, and the router reported it as “nothing found”. Build from the repository; do not copy single scripts into a live container.

---

## Quick Start

![what you need to run it](docs/images/topology.svg)

The gateway needs three things to speak: an LLM backend, an STT endpoint and a TTS endpoint. All of them are env-overridable and default to the in-house services, so a minimal run is just:

```sh
docker build -t voice_gateway .
docker run --network host -e NANOBOT_TOKEN=token voice_gateway
```

- **`NANOBOT_TOKEN` must be non-empty** — every satellite WebSocket is authenticated against it with a constant-time compare; an empty token means every socket is rejected. `/ota` hands the same token to the firmware.
- **`--network host` is not optional** — ESP32 satellites reach the gateway at `<host>:18792` from the LAN, and an unpublished bridge container is unreachable. This exact misconfiguration once caused a total satellite outage; host networking also keeps the `req.url.hostname` in `/ota` responses correct.
- **`LLM_BACKEND`** picks the brain: `cascade` (default), `opencode`, `hermes`/`openai` or `nanobot`. Production runs `cascade` alongside the two companion services, which live in the parent `ai-prod` compose project (not part of this repo):

```sh
docker compose up -d --no-deps --build jev-router smolagents-worker voice_gateway
```

- **`TTS_BACKEND`** names the voice preset to boot with (`edge` / `coqui` /
  `silero`; empty = the legacy `TTS_URL` envs win unchanged), and
  `POST /api/tts/backends/{name}` switches engines on every live session without
  a restart — see *Speech* below.

- **`FACE_GREETINGS_ENABLED=1`** turns on the arrival watcher. It needs the face-captures `captures/` and `pending/` directories mounted at their **host paths** (meta.json carries absolute frame paths), `FACE_API_URL` (InsightFace, :8090), its own `FACE_TG_BOT_TOKEN`/`FACE_TG_CHAT_ID` (a different bot from the assistant's Telegram source) and `MCP_TOKEN`. Leave it unset for a plain voice gateway.
- **`MCP_TOKEN`** is the Bearer token of the proactive-speech MCP server on :18793; empty means the server does not start (fail closed).

Full environment table, backend variants, REST API and OTA: [`docs/REFERENCE.md`](docs/REFERENCE.md).

---

## Why a separate layer exists

1. **Audio is real-time, the LLM is not.** VAD cut points, TTS prefetch, echo windows and watchdogs all have their own timing. Something has to own that timing — that is this process.
2. **Devices differ, the brain does not.** ESP32 sends Opus frames over WebSocket, a camera streams raw PCM over RTSP. After `audio → text` both paths converge into the same queue and the same backend.
3. **Echo and false wakes are a system-level problem.** A mic hears its speaker, a camera hears the corridor satellite, a room hears its neighbour. The guards are shared and global (`GLOBAL_TTS_UNTIL`), because one device's playback must mute every other device's mic.

---

## What it is made of

| File | Responsibility | Why it is separate |
|---|---|---|
| **`main.py`** (~5,061 lines) | Core: ESP32 WebSocket protocol, REST API, OTA, web UI, camera session startup | Single entry point for everything |
| **`camera_client.py`** (~8,438 lines) | One `CameraSession` per stream: RTSP mic feed, wake word, cross-camera arbitration, replies over the camera's `/play_audio` | Cameras have their own transport and their own hard problem — the mic hears its own speaker |
| **`engine.py`** (~352 lines) | Silero VAD + openWakeWord scoring — the "science" part, pure ONNX calls | Testable without a network, without a camera |
| **`backends.py`** (1011 lines) | Who answers: `NanobotBackend` / `HermesBackend` (OpenAI-compatible) / `CascadeBackend` / `OpenCodeBackend` | One interface — the brain is swappable with a single env var |
| **`telegram_client.py`** (~1,617 lines) | Third request source: Telegram long-polling, chat allowlist, voice note → Whisper → the same backend → text reply (+ optional voice note) | No bot framework — three Bot API calls over the `aiohttp` the process already has; all main.py helpers injected (no import cycle) |
| **`audio_utils.py`** (~289 lines) | `pack_ogg()` (Opus → Ogg for Whisper) and `is_valid_text()` (drops hallucinations and mic echoes of our own TTS) | Shared by both device paths |
| **`vosk_wake.py`** (~594 lines) | Wake word by **decoding** it (per-room model, free decoder, no grammar) | Decoding has no ceiling where scoring has one — see *Three instruments* above |
| **`voice_mcp.py`** (~606 lines) | MCP (SSE) server on :18793: `speak(text, room)` / `rooms()` for Hermes, quiet hours, per-room gap, strict `room=all` chorus | Guards live in SERVER CODE, not in the skill prompt; one synthesis and the same bytes for every room |
| **`face_greeting.py`** (~260 lines) | LLM-written arrival phrases, generated in the background and cached by `(name, time-of-day bucket)`; no «Доброе утро» at 03:00 | A live generation takes 17 s — far too slow for a doorway; the cache makes the choice instant |
| **`face_events.py`** (~642 lines) | Watches face-captures events: streaming recognition, 2-frame vote, ambiguity margin, Telegram, `pending/`; speaks through `voice_mcp` | The whole arrival path in one process: one log, one auth model, one voice |
| **`streaming_stt.py`** (~155 lines) | LocalAgreement-2 stable-prefix STT; only committed text leaves the module | A live generation/transcription cannot happen at the doorway — see *Proactive speech* below |
| **`face_review.py`** (~134 lines) | Telegram inline review of door photos -> `pending/_review/<name>/` | Frigate's Train tab, but with the bot this house already has; callback names are validated against the stored record |
| **`frigate_events.py`** (~175 lines) | Injects Frigate `person` snapshots into an active capture burst | The HA trigger fires before anyone is in frame; Frigate already saw the person |
| **`providers.py`** (~132 lines) | Provider chain with circuit breaker for TTS/Whisper failures | A fallback must be LOGGED by name, or a dead service looks like a quiet room |
| **`nvr_events.py`** (~199 lines) | Wake word as an NVR audio event: one NATS `PUB` to the NVR's own `cameras.<uuid>.audio` channel, fire-and-forget | The NVR's YAMNet cannot detect a wake word, and this gateway is the authoritative detector — the event travels from here instead of being detected twice |
| **`modules/cascade/jev-router/`** | **L1** — intent classifier, offline slot resolver, direct Home Assistant calls, weather, chat/expert proxy | ~0.1 s for a simple command, no LLM in the loop |
| **`modules/cascade/smolagents-worker/`** | **L2** — smolagents `CodeAgent` with HA / Qdrant / Hermes / weather tools, plus honesty vetoes | Multi-step tasks that must not lie about side effects |
| **`tests/`** | 1201 tests across 49 files | Pins the wake-gate bands, the protocol, the cascade contract, the Telegram source, the utterance endpointing, the side-effect verification, the chorus verdict, the time-of-day greeting cache and the one-voice rule |

> Production (`docker-compose.yml`) runs `LLM_BACKEND=cascade` with **five cameras enabled** (`CAMERA_STREAMS=livingroom,kitchen,entrance1,camera-corridor1,balcony`, `DISABLE_CAMERAS=false`), all five decoding the wake word with vosk and playing replies over `/play_audio`; the ESP32 path remains the main one. The face-arrival watcher (`FACE_GREETINGS_ENABLED=1`) speaks greetings in `entrance1`; the old `face-greeting-handler` from the face-captures project is retired behind a `legacy` compose profile.

### Utterance endpointing (off by default, on in three rooms)

The living-room VAD never reports silence — Silero said `speech=True` for a whole
capture (0 `speech=False` in 15 live minutes) — so every command used to wait out
the full 7 s duration cap before reaching Whisper. `_PauseEndpoint` ends an
utterance on a dip in the **level** envelope instead, which happens between words
whatever the VAD thinks. Lowering the cap is not the fix: it is load-bearing for
long commands.

    CAMERA_PAUSE_ENDPOINT[_<NAME>]=true      # default false; true in livingroom, kitchen, camera-corridor1
    CAMERA_PAUSE_RATIO[_<NAME>]              # dip depth, default 0.55
    CAMERA_PAUSE_RUN_FRAMES[_<NAME>]         # dip run before the end, default 6 (0.96 s)
    CAMERA_PAUSE_MIN_SPEECH_FRAMES[_<NAME>]  # speech before a pause may end, default 5

Every end logs `via <reason>` with the `rms/ref/floor/run/speech` numbers behind
it and tallies per boot — `awake ends: {'pause': N, 'cap': M}` answers whether the
endpoint is doing anything without an argument. `0` means "unset, use the default",
so a half-filled override cannot silently disable a threshold. Enable it per room
only after reading that room's `UTTERANCE END` lines on real audio;
`bash scripts/verify_endpoint.sh` runs the whole check in one command.

`run_frames` sets the shortest utterance the detector will accept, and the default
of 6 is **below a short command**: the living room runs at 15 (minimum 3.20 s),
because at 6 the detector cut «включи свет» after the wake word and the ~0.96 s gap
before the command, and dispatched «В плечи свет». The direction is always to
under-run rather than over-run — a chopped command is a wrong command, while a slow
one is recoverable.

### Answering a question without the wake word

    CAMERA_FOLLOWUP[_<NAME>]=question   # none | question (default) | all

A camera that asks a question must be able to hear the answer, so the default is
`question`: the microphone stays open for `CAMERA_DIALOGUE_QUESTION_S` (30 s)
after **our own question** and a reply needs no keyword. It is a mode and not a
duration because `0` means "unset, use the built-in default" throughout the
configuration — a window of `0` would produce a 30 s window instead of none — and
an unrecognised value falls back to `question`, so a typo in the environment
cannot close the microphone for a question.

`all` also opens the 10 s statement window and is not the default, on a
measurement: in a room whose television is louder than its occupant a statement
window accepted noise while refusing the user, and **no peak threshold separates
them** (user 4725 / 9124, television and appliances 13197–32522). The wake word is
the only discriminator measured to work. `none` requires the wake word again after
every reply.

### Two address words: Компьютер and Домовой

One Vosk decoder on `small-ru-0.22`, two **exact address allowlists**. Each word owns its confirmation style, voice and chat persona:

| Spoken | Confirmation | Voice | Route |
|---|---|---|---|
| «компьютер» | attention pip, no spoken acknowledgement — same as every other camera | `baya` | normal cascade router and prompts |
| «домовой» | no pip; a short in-character line after a real pause, silence for a command in the same breath | `aidar` (male Silero voice) | same deterministic L1 for actions; a separate Dobbi system prompt for chat/knowledge/diagnostics |

The house-elf from «Гарри Поттера» is the character behind the second word. The code still calls this mode `dobbi` internally (`TTS_VOICE_DOBBI`, `LLM_BACKEND_DOBBI`, `persona="dobbi"`), but the word you say is «домовой». His lines here are his own: «Домовой рад помочь!», «Домовой свободен!», «Домовой ждёт!», «Добби слушает!». The router's chat persona uses the same voice and keeps the emotion-tag / no-markdown contract; **deterministic device commands are never restyled**.

```
WAKE_ALT_WORD[_<NAME>]=dobbi             # only "dobbi" is a known mode; empty = old path
WAKE_ALT_TOKENS[_<NAME>]=домовой         # gated forms are handled in vosk_wake.py, not here
TTS_VOICE_DOBBI=aidar                    # Silero-only speaker; empty = normal voice
LLM_BACKEND_DOBBI=cascade                # optional second brain, empty = shared normal backend
```

**Why the address word is now «домовой» — measured, not guessed:** the earlier address «добби» was a rare proper name whose mis-hearings needed an endless allowlist (`добрый`, `дарби`, `да`, `доме`, `давай без`, `тоби`, `зомби` — each found in the live dump, each a new spelling). The clean-synthesis screen was misleading: on the user's live voice in the living room the small model writes «ты ногой включи свет», «давай включи свет» and «два выключи свет» — never the word itself. Replaying 1049 s of the LIVE streaming dump through the production matcher gives three fires (one per attempt, `kind=dobbi`) and zero television false accepts. The gated forms (`ты ногой`, `давай`, `два`) are accepted only at the **start** of the hypothesis and immediately before a command or question word; bare «давай», «два раза», ordinary speech and television stay refused. Whisper additionally writes «Думовой»/«дымовой» on this speaker — those are stripped only on an alternate-address turn, so an unrelated sentence is never corrupted. Every firing is logged in `VOSK WAKE trig='…'`.

The big model (`vosk-model-ru-0.42`, 1.8 GB) was tried and rolled back: it contains the word but costs ~111 % of a core for one room (vs ~30 % total), Vosk has no GPU backend, and removing `rescore/` did not help. «Нафаня» was tried as an alternative and dropped because the small model has no such word at all (`find_word = -1`), so the decoder substituted ordinary words each time.

### Self-learning from L2 repairs

A clean L2 turn that repaired a measured STT near-miss can emit a **lesson** candidate — a narrow rewrite of the user's own words into a phrase L1 already understands (for example «включи кафеварку» → «включи кофеварку»). The answer text is never a source. The router validates the candidate against turns that already succeeded, persists it to Qdrant collection `voice_lessons`, and only then marks it `active`; a repeat of the same phrase quarantines the applied rule. `LEARN_ENABLED=0` disables the whole path.

Verified end to end on 26.11.2026 against the live Qdrant and the v2.84 router: `save` creates a `pending` point, `set_status("active")` plus `refresh()` makes `rewrite()` apply the rule, and `set_status("failed")` plus `refresh()` removes it. A uniquely named probe point was deleted afterwards (collection back to its original 43 points). **Decision still open:** those 43 pre-existing points are all `pending` duplicates of «кафеварку → кофеварку»; activating one is a live behaviour change and has not been done.

### Three instruments that decide whether the wake word is broken

They are the reason a mute room can be told apart from a deaf one:

| | Where | Answers |
|---|---|---|
| `vosk diag` | every 300 s per room | `chunks` advancing, `triggers`/`decodes`, `kind=` (which address word last fired), the decoder's own `hyp=`, and `drop[muted=… echo=…]` |
| `CAMERA_WAKE_MIN_PEAK[_<NAME>]` | `0` → 3000 | Refuses a decoded wake word on silence, so a dead mic cannot invent both the word and the command |
| `CAMERA_VOSK_DUMP_<NAME>` | off; per room | Writes the exact bytes handed to the decoder, so a question about the **live** path can be replayed offline |

`vosk diag` is deliberately rare rather than a health line — it is the debug aid
that settles a silent room, not something to read every turn. Two readings matter
more than the rest:

- **`muted` frozen while `echo` climbs** is the signature of room noise being
  counted as our own echo. Nothing was playing, so nothing could have been our
  echo, and yet the correlator kept firing.
- **`chunks` advancing at a fraction of its expected rate** means the camera is
  delivering audio slower than real time. A stretched signal contains no word for
  any decoder, so the wake word "not recognised" and the wake word "refused" look
  identical from the outside.

The gate reads the **loudest chunk of the last 1.9 s**, not the chunk that
triggered it — «компьютер» spans about ten 160 ms chunks and the trigger lands at
an arbitrary point inside the word. `VOSK WAKE` logs both numbers
(`peak=` and `window=<window max>/<threshold>`) so the number in the log is the
number the decision was made on.

`CAMERA_UTTERANCE_DUMP[_<NAME>]` is a fourth instrument, aimed at the STT side
rather than the wake side: it writes **every** utterance to a host directory as a
wav plus one `manifest.jsonl` line carrying `dur`, `raw_rms`, `peak_raw`, `dB`,
`gain`, the transcript and the verdict — and the verdict is written **after** the
transcript is known, because that is what the sample is for. A level threshold for
STT was attempted and withdrawn on 15.10.2026 for want of both classes of sample;
this is what makes obtaining them routine. It must point at a **host** directory:
the in-container `/tmp/utterances/` dump is a tmpfs and is wiped by every restart,
which is exactly why the samples were not there to measure.

`CAMERA_VOSK_DUMP_<NAME>=<dir>` appends the decoder's actual input to
`<dir>/<NAME>.raw`, after any wake-path filter and before `feed()`, capped at
64 MB (~33 min per room) and flushed every chunk so the file can be copied out of
a live room. It exists because **an external recording cannot answer a question
about the live path**: an `ffmpeg` capture of the same go2rtc stream clipped at the
rail (peak exactly 32768) while the gateway received 7448–11201 over the same
seconds. Two different signals, so every offline reproduction built on the capture
was invalid by construction. When you use it, confirm the utterance was actually
spoken — in the log, at the same timestamp — or the file is a recording of an empty
room and it will support any conclusion you put it to.

### The camera watchdog

    */3 * * * * voice_gateway/scripts/camera_watchdog.sh

Seven states, because four independent signals are measured: HTTP latency, whether
go2rtc holds a producer with a consumer, **how fast the audio arrives**, and the
microphone level. `audio-starved` is the one that matters in practice — a stream
that is alive and carrying audio at a fraction of real time is invisible to
latency and to `producers/consumers`, and it is not fixable by restarting the
gateway, so those rooms skip that step and go straight to restarting `majestic`
on the camera (the cheapest lever; a power cycle is the fallback, because ONVIF
`Reboot` is not implemented on OpenIPC). `mic-silent` and `slow-capture` are
deliberately report-only, and both were earned — `config_drift` never writes
either.

The rate is read from the gateway's own log rather than measured by a second
consumer: a watchdog must not perturb the single-threaded `majestic` it watches.
`DRY_RUN=1` decides and logs what it would do and touches nothing — the ladder's
first step restarts the gateway, so testing it the hard way is what once made it
restart a healthy container seventeen times in a day. An `flock` keeps overlapping
cron firings from running recovery ladders over each other, and the reboot rung
has its own cooldown, because a ladder able to reboot a camera every thirteen
minutes was measured doing exactly that.

Three checks report and never act, because acting would be the wrong answer:

- **`mic-silent`** — the stream runs at real time and the level lies on the floor
  (threshold 150, set between a broken p90 of 25 and a healthy minimum of 304):
  `audio.volume` has most likely been dropped from `/etc/majestic.yaml` — a
  firmware update did that to four cameras at once. Nothing is restarted: the
  setting is absent from the file, so a restart would re-read the same file, and
  the log names the room and the fix instead.
- **`slow-capture`** — the camera→go2rtc leg, read from go2rtc's own producer
  byte counter (no second consumer is created): healthy rooms deliver ~6,400 B/s
  of OPUS and the bar is 80 % of the room's own best observed rate. Reported, not
  acted on, until the slow side of the threshold is measured on a room that is
  really slow — the ladder ends in a camera reboot, and a destructive step is not
  armed on an inferred value.
- **`config_drift`** — reads twelve keys of `/etc/majestic.yaml` over SSH
  (`audio.volume`, `rtsp.backchannel`, the video keys the 14.10.2026 firmware
  update removed) and reports every missing or wrong value; it never writes the
  file. A key read as missing means *a build default is now in force*, which is
  the shape that outage took.

### Repository gates

    bash scripts/verify_endpoint.sh     # the full check, in one command
    python3 scripts/check_lang.py --self-test && python3 scripts/check_lang.py
    python3 scripts/check_doc_headings.py --self-test
    python3 scripts/check_env_wiring.py --self-test
    python3 scripts/check_doc_numbers.py --tests <N>

Two of these are about the documents and the source rather than the behaviour,
and both exist because of a specific way of being wrong:

- **`check_lang.py`** enforces the rule that prose is English and Cyrillic is
  data. The distinction is what makes it usable: «компьютер», «включи свет» and
  every other Russian string in this repository is payload, while the sentence
  around it is documentation. It removes string literals by AST, so the L2 system
  prompt and the `@tool` descriptions the model reads are never touched — those
  are data too, and translating them would change model behaviour.
- **`check_doc_headings.py`** catches a heading spliced to a copy of itself in
  `AGENTS.md`. Three earlier versions of that check passed *while the defect was
  present*, so the rule every gate here follows is: **`--self-test` first, and a
  check that has never been seen failing proves nothing.**
- **`check_env_wiring.py`** catches an environment variable set in
  `docker-compose.yml` that the code never reads — the quietest failure in this
  stack, because the container starts, the flag looks enabled, and nothing
  happens. It resolves the per-room scheme (`f"CAMERA_PAUSE_ENDPOINT_{name…}"`),
  without which it would report twenty-eight false positives on the first run.
- **`check_doc_numbers.py`** catches README numbers that have drifted from the
  repository. It found a real gap on its first run: `vosk_wake.py` was in the
  repository layout with no row in the component table. The suite size is passed
  in from the pytest run rather than starting a second one.

### One table, and a recorded history

    python3 scripts/gate_status.py [--days 7]

Four gates printing four blocks is readable; eight is not, and the failure is not
cosmetic — **a gate whose result scrolls off the screen is a gate that stops being
run**, and then it protects nothing while still being in the repository. So
`verify_endpoint.sh` ends with one table: every gate, its verdict now, what it
catches, and **when it last caught something**.

The history columns are read from `logs/gates.jsonl`, which every run appends to.
They are deliberately not hand-maintained — a typed-in number is exactly what
`check_doc_numbers.py` exists to stop. Before that history began the column reads
`unrecorded` rather than `never`, because two of these gates had already
demonstrably fired; nothing is backfilled, because an invented row is the kind of
fact this project keeps being corrected for.

**`RUNS` matters more than `FIRES`, and they mean opposite things.** A gate that
never fires because the tree is clean is working. A gate that never **runs**
protects nothing while still looking like protection — and the second is the
failure this whole table exists to catch, so it is marked `NORUN` and exits
non-zero. `NORUN` is only raised when a gate's neighbours *did* run in the window,
so a fresh clone with no history is not reported as four broken gates.

`gate_status.py` also treats **an unregistered `check_*.py` as a failure**. A gate
that exists and is not wired into the runner is indistinguishable from no gate at
all, which is the same shape as the bug in `check_lang.py`'s own first self-test,
where the sample passed on the code it was meant to refute.

All four run inside `verify_endpoint.sh` — the first three as step 1/7, before
anything is built, and the numbers at step 6/7 where pytest has already run. The
summary goes last, once the test count exists.

---

## One turn on an ESP32 satellite

1. **Connect** — `voice_ws()` (`main.py`) compares `?token=` against `NANOBOT_TOKEN` in constant time, allocates a session and its `state` dict, replies `hello` with the audio contract (Opus 16 kHz mono, 60 ms frames) and requests the device's MCP tool list (`tools/list`, id 999).
2. **Wake** — the wake word is detected **on the device**; it sends `listen:start` → status `LISTENING`, buffers cleared, VAD reset.
3. **Capture** — each binary message is one 60 ms Opus frame (v1 raw / v2 16-byte header / v3 4-byte header) → decoded to PCM16@16k → `VadEngine` counts silence.
4. **Cut** — on `listen:stop`, or after ~8 quiet frames following real speech → `PROCESSING` → `process_audio_and_send()`.
5. **Gates, cheapest first so noise costs nothing** — echo guard (`GLOBAL_TTS_UNTIL`: while our TTS plays we do not listen) → minimum 15 frames (~0.9 s) → `ENERGY_THRESHOLD` / `MIN_SPEECH_RATIO` → cross-device **speaker lock** (two satellites hearing the same person answer once).
6. **STT + identity in parallel** — `pack_ogg()` then two independent HTTP calls overlapped with `asyncio.gather`: Whisper and Speaker ID.
7. **Dispatch** — the transcript goes to the selected backend.
8. **Speak back** — sentences land on an `asyncio.Queue` → **prefetch player** (sentence N+1 is synthesised while N plays) → pydub decode/resample → Opus → speaker, bracketed by `tts start` / `tts stop`.
9. **Finalise** — if the reply ends with `?`, or matches a Russian interrogative/imperative, the mic stays open (`STANDBY_TIMEOUT_QUESTION`, 30 s); a plain statement drops to standby after 10 s.

A turn that produces no answer inside `WATCHDOG_TIMEOUT` (90 s) is cut short with the fallback apology instead of leaving the user in silence.

---

## Cameras: always-on microphones

Everything here exists to avoid listening to garbage.

![the wake gate cascade](docs/images/wake-gates.svg)

- **Transport** — `ffmpeg` pulls `rtsp://127.0.0.1:18554/<room>?audio=copy` from go2rtc inside OpenIPC NVR (since v2.93; Frigate is stopped) → raw L16 @ 16 kHz (no μ-law, which would degrade recognition).
- **Two echo guards** — a hard one (while TTS frames are queued, the mic is not fed at all) and a correlational one, `_is_echo()`, which cross-checks the incoming mic chunk against a ring buffer of recently played audio. The correlator is **bounded by `_ECHO_HORIZON_S`** (8 s after playback ends): the 3–40 s late return that once justified a wide lag sweep belonged to the ONVIF backchannel, which is no longer in the path. Unbounded, it did not just miss echoes — it counted room noise as our own voice and held the wake gate shut for as long as the noise lasted.
- **Wake-gate cascade** (before any wake fires): own-playback guard → appliance hold (sustained background like a vacuum demands a confident score) → quiet-source hold → distant-source veto (a through-wall copy must not beat the real room) → clipping-bang / crest-factor gates → debounce (2 qualifying chunks out of the last 3) → STT-confirm → **cross-camera arbiter** (the first detector becomes the interaction owner; a room ≥5× louder may steal a not-yet-dispatched wake).
- **Whisper only inside a wake window.** Ambient speech from a TV never reaches STT — this is the main defence against false bills and wasted latency.
- **The player does not wait for the upload before the next sentence.** `/play_audio` answers 3–12× late on a weak link, and the player used to sit inside that call for the whole of it, so the gap between sentences was the gap between uploads. The POST runs as a task, bounded by `_MAX_OUTSTANDING_PLAY_POSTS = 2` — a slow link plus unbounded requests is a pile-up of audio the camera is already failing to play — and `_settle_play_posts()` drains them before anything reads `_last_play_ok`, which is what decides whether a failed sentence adds an apology. The **cues keep the waiting behaviour on purpose**: the attention pip is what this class of bug started with.
- **Answer** goes to the camera's `/play_audio` endpoint as raw mono s16le with the rate in the `Content-Type` header (`;rate=48000`). The ONVIF/go2rtc backchannel is a **fallback only** and it is pitch-broken — the camera advertises PCMU/8000 and then plays it at 48 kHz, so replies come out ~6× too fast. Set `CAMERA_WEBRTC[_<NAME>]=false` for a room that has `/play_audio`: the session carries no audio this gateway uses, and every `webrtc/offer` makes go2rtc rebuild the producer, which fills the **camera's** send queue and blocks it.

---

## OpenIPC NVR replaces Frigate (v2.93)

Frigate is stopped; OpenIPC NVR v0.3.0 owns the camera streams and the video archive. The voice path still owns wake word, VAD, STT, routing and TTS — only the microphone source moved.

```
camera → go2rtc in NVR (127.0.0.1:18554/<room>) → ffmpeg → VAD / vosk → Whisper
       → router → TTS → /play_audio directly on the camera
```

- **One RTSP session per camera.** Friendly aliases (`livingroom`, `kitchen`, `entrance1`, `camera-corridor1`, `balcony`) point at NVR's internal UUID streams, so the gateway and a browser share the same producer. Aliases live in `/mnt/media/docker-compose/nvr/config/go2rtc/go2rtc.yaml` and survive restarts; `NVR_EXTRA_STREAMS` stops NVR's monitor from pruning them.
- **Gateway config:** `GO2RTC_HOST=127.0.0.1`, `GO2RTC_PORT=11984` (API), `GO2RTC_RTSP_PORT=18554` (RTSP), and `GO2RTC_SOURCE_URL_<NAME>` pointing at the room's internal UUID stream. A source that points at the alias itself is refused by `_heal_go2rtc_stream()` — it would recreate a self-referential stream and the room would go deaf with `DESCRIBE 404`.
- **Watchdog:** `camera_watchdog.sh` reads `bytes_recv` (go2rtc 1.9.14 no longer emits `recv`) and follows alias → UUID source before declaring a room dead. The old key made every room look dead after the cutover and restarted the shared gateway.
- **Substreams are disabled on the cameras.** NVR's frame publisher reads the main stream and only for cameras with detection enabled, so an idle room does not add a second camera session.
- **NVR interfaces:** API `:8080`, web UI `:3002`, external RTSP `:9784`, go2rtc API `:11984` / RTSP `:18554` / WebRTC `:18555` (loopback only), Postgres `:5434`, NATS `:4222`. There is **no MQTT** — events are REST/SSE/HMAC webhooks. Default UI login is `admin` / `admin123`; change it.
- **Storage:** recordings and snapshots go to `/mnt/video_recordings` (btrfs). The old `/mnt/frigate` data was cleared and the mount renamed in `/etc/fstab`. NVR storage backend is `local`, not MinIO.
- **Detection:** the CUDA detector runs on the free GPU0 (P104-100, 8 GB) — YOLOv8 objects, InsightFace and plate OCR on CUDA, YAMNet audio on CPU. Detection and event recording are enabled on `livingroom` only (`person`, confidence 0.5, 15 s prebuffer), so other rooms keep their current audio behaviour.
- **Browser playback needs H264.** OpenIPC main streams are H265 and desktop Chrome offers only H264/VP8/VP9/AV1 over WebRTC. Add `ffmpeg:<uuid>#video=h264` as an extra source to a room's go2rtc stream to see it in the NVR UI; `entrance1` already has it. This transcodes from the existing stream and adds no camera session.
- **Rollback:** start `frigate`, restore `GO2RTC_HOST=192.168.22.102`, `GO2RTC_PORT=1984`, `GO2RTC_RTSP_PORT=8554` and the verbatim `GO2RTC_SOURCE_URL_*` camera URLs, then clone-recreate the gateway container (a restart does not re-read env).

---

## The kitchen scale: a device with its own MCP server (v2.81)

The ESP32 scale at `192.168.22.123` serves its own stateless JSON-RPC endpoint (`POST /mcp`, firmware v1.4.2) with the tools `get_weight`, `tare` and `set_unit`. Two phrases are answered by L1 with no LLM in the loop:

| Say | What happens | Spoken answer |
|---|---|---|
| «сколько весит?» | `get_weight` | whole grams with noun agreement — «На весах сто граммов.» |
| «обнули весы» | read → guard → `tare` → read again | «Обнулила.» only when the fresh reading has `zero: true` |

The guard refuses to tare when `abs(grams) > 5`, so an ingredient already on the platform is not silently zeroed. An unreachable scale answers «Весы не отвечают.» instead of escalating to L2 — L2 has no scale tools and would invent a reading. Both phrases are intercepted **before** the classifier: otherwise the bare-verb fallback in `easy_action` appends «свет» to «обнули весы». Measured on the live router: **0.08 s** for a reading, **0.43 s** for a verified tare. The weight matcher accepts the filler Whisper actually inserts («Сколько это весит?», field case 22.11.2026); that exact transcript, not a textbook phrasing, is what the live probe uses.

`modules/cascade/jev-router/scale.py` is a plain HTTP client without FastAPI/HA imports, so the worker can reuse it in the next step: recipe-guided cooking with a voice prompt per ingredient and auto-tare at the target weight. `SCALE_MCP_URL` overrides the device address; `set_unit` stays unexposed for now.

---

## The brain: three backends, three levels

`LLM_BACKEND` picks a `BaseLLMBackend` implementation. All three honour the same contract (`backends.py`):

```python
async def generate_response(text, session_id, stream_name, response_queue)
# pushes already speakable sentences, terminates with EXACTLY one None,
# never raises
```

Why this contract: the player blocks on `queue.get()`, so a lost `None` hangs the voice turn, and a raised exception means silence instead of an apology. **A backend failure must yield a short reply, never a frozen mic.**

Production runs **Cascade**:

| Level | Service | Does | Why |
|---|---|---|---|
| **L1** | `jev-router` :8091 | Classifies on local Ollama embeddings (5 routes), resolves slots offline, calls Home Assistant directly, builds weather, proxies chat/expert | "Turn off the light" reaches Home Assistant in ~0.1 s with no LLM in the loop |
| **L2** | `smolagents-worker` :8092 | `CodeAgent` over `ha_action` / `ha_read` / `qdrant_search` / `hermes_expert` / `weather_forecast`, 120 s cap with heartbeats | Multi-step tasks that need tools |
| **L3** | Hermes | Expert answers | The expensive brain, called rarely |

Two valves keep L2 honest: the **honesty veto** (a reply claiming success after failed tool calls is replaced by the recorded truth, plus exactly one bounded retry carrying the raw errors) and the **near-miss hint** (`«кашеварку» → «кофеварка»`, difflib over the device dictionary) so escalation arrives with context instead of guessing. The satellite's last 4 finished turns ride along as well, so a pronoun has an antecedent.

Two shapes of question used to fall off this ladder entirely. A **knowledge
question** («что такое корень из трех») has no tool to call, and it used to cost
L2 161–343 s and end in silence; it is now routed to a Hermes chat persona before
escalation (`resolver.knowledge_question()`, a narrow whitelist guarded so a
device sentence never becomes a chat question), and progress heartbeats no longer
suppress the apology when a turn produced no content. And «сколько времени» is
answered offline from the resolver with numerals that agree with their nouns
(«десять часов тридцать минут»), so TTS never receives a digit to mangle. The
answer is scoped to what was asked: a clock question gets only the hours and
minutes in 24-hour form («Сейчас двадцать один час сорок две минуты.»), a date
question gets only the day, month and year
(«Двадцать шестое ноября две тысячи двадцать шестого года.»), a weekday
question gets only that («Сегодня четверг.» — the weekday is already a field
of the HA clock payload), and a question asking for more than one of these
still gets the combined phrase.

The routing rule behind this is simple: whatever the lower levels cannot answer
goes UP. A question that L1 cannot commit to (low confidence, low margin or an
ambiguous verdict) goes straight to the Hermes expert path instead of being
spent in a tool agent that may return nothing. A question-shaped turn that still
reaches L2 and ends without a spoken sentence falls back to Hermes as a safety
net. Actions are unaffected. A teaching rule can be sent back down only in the
narrow word-rewrite form, not as an arbitrary answer.

---

## Speech: three TTS engines, switchable at runtime

    GET  /api/tts/backends            # active backend + the presets
    POST /api/tts/backends/silero     # switch every live session, no restart

| Backend | Voice | Endpoint | Notes |
|---|---|---|---|
| **edge** | `ru-RU-SvetlanaNeural` | :5050 | the original OpenAI-compatible relay; reads digits itself |
| **coqui** | XTTS v2 · `Zofija Kendrick` | :5051–5052 | the only one with a **streaming** endpoint (`/v1/audio/speech/stream`, s16le @ 22.05 kHz, the rate in `X-Sample-Rate`); the relay leads playback by 5.5 s so the speaker never drains between sentences |
| **silero** | v5_6_ru · `baya` | :5053–5054 | one per GPU, auto-stress, homographs and question intonation; synthesised once *before* the port opens, RTF 0.03 |

`TTS_BACKEND=<name>` in compose picks the boot preset; **empty means the legacy
`TTS_URL`/`TTS_VOICE` envs win exactly as before** — the zero-regression default.
`POST /api/tts/backends/{name}` (optionally with `{"voice": …}`) rebinds the
URL/voice/stream globals and updates the **live sessions** in place, so every
room follows the switch without a restart; an unknown name is refused with the
valid ones listed. Whatever the backend, three things ride along:

- **Sentence uploads are scheduled at the previous clip's audio end**, not fired the moment the next sentence is synthesised. Two `/play_audio` bodies arriving 60–75 ms apart on a slow link made the camera play one over another; waiting for the HTTP response instead would bring back exactly the gap the overlap was introduced to remove.
- **ё-restore lives server-side** (`yo_restore.py`), at the single TTS choke
  point shared by cameras, ESP32 and Telegram — no backend can drop it.
- **`num2ru.py` converts digits to words before synthesis** — silero is silent
  on bare digits («1» produced nothing), and edge-tts, which reads digits
  itself, is unharmed by already-spelled words.
- **`[emotion]` tags travel as data** — the router captures the leading
  `[happy]…[angry]` tag, strips it from the text and forwards it as a structured
  field; sad/angry drop the speech rate to 0.9, the only pairing asked for.

---

## Proactive speech and arrivals (v2.77)

Two ways to speak without somebody saying the wake word. Both go through the
same playback code, so the echo ring, the arbiter and the honest per-room
verdict apply to both.

**Hermes → MCP.** `voice_mcp.py` serves `speak(text, room)` and `rooms()` over
SSE on **:18793**, authenticated with `MCP_TOKEN` (separate from admin Basic and
from the face-greeting token). Guards are in the server, not in the skill
prompt: quiet hours **23:00–08:00 MSK**, 120 s per room, 240 chars truncated at
a word boundary. `room=all` is a **strict chorus** — one synthesis, the very
same PCM bytes handed to every session under `asyncio.gather`, so all rooms
start together; if any room is inside its gap the whole call is refused rather
than producing a partial chorus. The verdict is read from `_last_play_ok` and
names who actually played: `_speak_pcm` returns `is_question`, a property of
the text, which is not an outcome.

**A person at the door → `face_events.py`.** The gateway watches the
face-captures `captures/` directory itself; the InsightFace API, capture daemon
and retrainer still live in that project. Each frame is judged only after the
daemon publishes its quality verdict, a greeting fires as soon as **2 frames**
agree (with an ambiguity margin of 0.08 against family members who cross-score
at 0.365), Telegram gets the photo, and high-confidence frames go to `pending/`.
The greeting is spoken only in `entrance1` and **a real arrival is not
proactive speech** — it bypasses quiet hours with `bypass_quiet=True`, while
the 120 s room gap stays. The old `face-greeting-handler` is stopped and behind
a `legacy` compose profile; starting it alongside the gateway would produce two
Telegram messages and two voices for one arrival.

**Phrases come from an LLM, but never at the doorway.** Measured: a live Hermes
generation takes 17.2 s against 6–20 s from door to spoken greeting. Phrases are
therefore generated in the background and cached by `(name, time-of-day bucket)`;
selection uses only the **current** bucket, and a phrase carrying another
bucket's time marker («Доброе утро» at night) is rejected on both write and
read. Fallbacks are time-neutral. The HTTP entry point `POST /api/face/greeting`
uses its own narrow Bearer token, so a leak cannot speak as admin.

**Accuracy and resilience work from similar projects (all opt-in):** Frigate's
face-recognition rules (a decision over many attempts, weighted by face area, a
Train tab, no negative training) gave us `FACE_WEIGHTED_VOTE`, the Telegram
inline review buttons (`FACE_REVIEW_ENABLED`) and Frigate `person` snapshots
injected into a burst whose HA trigger fired too early (`FRIGATE_EVENTS_ENABLED`).
Rhasspy/Double Take's replaceable providers gave us `providers.py`: setting
`WHISPER_FALLBACK_URL` or `TTS_FALLBACK_URL` serves a turn from the backup and
logs the downgrade by name, with a circuit breaker so a dead endpoint is not
retried on every turn. Streaming STT (`CAMERA_STREAMING_STT[_<NAME>]`, the LocalAgreement-2 policy of
ufal/whisper_streaming) commits only a prefix two overlapping windows agree on
and skips the full-buffer Whisper call — enabled in the two rooms without a
pause endpoint (`balcony`, `entrance1`), where it replaces the 7 s cap with a
measured ~3.9 s utterance end.

---

## Design rules worth remembering

1. **Queue of sentences, not tokens** — TTS is sentence-granular; token-by-token synthesis produces audible gaps.
2. **TTS prefetch hides latency** — the first played audio (usually the ack) cancels the 90 s watchdog, which is what makes 48–120 s L2 turns possible.
3. **`engine.last_score` must be written by `check_wakeword()`** — camera sessions read it after every call; a missing write silently kills all wake detection (this bug has shipped once).
4. **Echo is the main enemy, and a correlation without a playback horizon is worse than no correlator** — suppression is derived from correlation against recent playback, and every correlation is only believed within `_ECHO_HORIZON_S` of playback actually ending. A wide sweep over a ring buffer that is never cleared will eventually claim room noise as our own voice, and then the block it opens can be extended indefinitely. (Shipped, measured, fixed — 07.10.2026.)
5. **`network_mode: host` is mandatory** — ESP32 satellites cannot reach an unpublished bridge container (this misconfiguration already caused a total satellite outage).
6. **Every gate threshold is room-calibrated** — wake scores, hold levels and background medians were tuned against specific rooms; a new room needs recalibration or it will get false fires or deafness.
7. **Arbitrate on level relative to the room's own noise floor, never on raw level** — the four microphones differ by ~4× in sensitivity, so a raw comparison is mostly a measurement of which mic is loudest. A room whose floor cannot be established scores 0 and stands down: another room answers, never the wrong one carrying the command. (Fixed 13.10.2026.)
8. **Bound a cascade instead of trying to detect it perfectly** — after `_FOLLOWUP_CHAIN_MAX = 2` consecutive turns answered from a window opened by our own reply, the next reply opens no window and the wake word is required again. It is one-directional on purpose: it can only cost a wake word, never a wrong action. (Shipped 13.10.2026.)
9. **A verdict needs an instrument behind it, and "I don't know" is a third outcome** — an on/off device is proven by its own power sensor; where none exists the turn is `unproven`, spoken as silence after «Включаю», never as a claim in either direction. (Shipped 16.10.2026.)
10. **Confirm the stimulus reached the sensor before calling the sensor broken** — a "dead microphone" conclusion is invalid until the stimulus is visible in the log at the same timestamp. Four separate false diagnoses of a mute room came from recordings made in an empty one.
11. **A cached greeting belongs to the time of day it was written for** — generation is too slow for a doorway, so phrases are pre-made; a morning phrase must never be selected at 03:00. The cache is keyed by bucket and validated on both write and read, because the alternative is a sentence nobody asked for. (Shipped 18.11.2026.)

---

## Repository layout

```
voice_gateway/
├── main.py                 # FastAPI app: ESP32 WS, REST, OTA, camera startup
├── camera_client.py        # per-camera session (RTSP in, WebRTC out)
├── engine.py               # Silero VAD + openWakeWord
├── backends.py             # Nanobot / Hermes / Cascade backends
├── telegram_client.py      # Telegram source: long polling, allowlist, /room
├── audio_utils.py          # pack_ogg(), is_valid_text()
├── vosk_wake.py            # wake word by DECODING (per-room model, free decoder)
├── voice_mcp.py             # MCP :18793: speak/rooms, guards, strict chorus
├── face_greeting.py         # LLM phrases cached by (name, time-of-day bucket)
├── face_events.py           # arrival watcher: vote, Telegram, pending, one voice
├── streaming_stt.py         # LocalAgreement-2 stable-prefix STT (opt-in per room)
├── face_review.py           # Telegram inline review -> pending/_review/<name>/
├── frigate_events.py        # Frigate person snapshots into an active burst
├── providers.py             # provider chain + circuit breaker (TTS/Whisper)
├── nvr_events.py            # wake word -> NVR audio event (NATS, fire-and-forget)
├── config/                 # devices.json, wake-word ONNX heads
├── modules/
│   └── cascade/            # cascade module: jev-router (L1) + smolagents-worker (L2), own compose
├── scripts/                # verify_endpoint, camera watchdog, doc gates
├── tests/                  # 1201 tests / 49 files
└── docs/
    └── REFERENCE.md        # full config tables, REST API, known issues, changelog
```

- **Configuration, REST API, environment variables, known issues and the full changelog:** [`docs/REFERENCE.md`](docs/REFERENCE.md)
- **Tests:** 1201 tests across 49 files covering engine scoring and wake gates, the camera audio track and its echo guards, the ESP32 protocol, cascade streaming, honesty vetoes, HA entity matching, router resolution, dialogue memory, the streaming speech relay, the TTS engine switching, the Telegram source (allowlist, ack vs final text, turn timeout, voice turns, `/room`), the chorus verdict, the time-of-day greeting cache, the one-voice arrival watcher and the wake-to-NVR event publisher. Run them inside the container — see [`docs/REFERENCE.md`](docs/REFERENCE.md#tests), the host Python usually lacks `opuslib` / `onnxruntime`. CI (`.github/workflows/tests.yml`) runs the same recipe on every push and PR.

---

## License

Dual-licensed — pick one:

| | License | Price | Applies when |
|---|---|---|---|
| **A** | **[GNU AGPL v3 or later](LICENSE)** | free | you accept copyleft: derivative works and network services must stay open source |
| **B** | **[Commercial License](COMMERCIAL-LICENSE.md)** | **paid** | you want it in a **commercial product** — bundled with hardware, shipped closed-source, offered as SaaS, or licensed away from the AGPL |

```python
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing: alexander.zavaruev@gmail.com
```

Third-party components (openWakeWord model files, Silero VAD, Vosk models)
keep their own licenses — see [`NOTICE`](NOTICE).

