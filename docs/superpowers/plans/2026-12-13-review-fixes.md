# Review fixes — waves 0–4 (13.12.2026)

Source: fresh-eyes review of the whole project (this session, three parallel
passes + personal verification). User instruction: implement everything in
decreasing order of importance. Work inline on main in the live tree
(bind mounts point here; a worktree would break deployment mounts).
No push. TDD per task: failing test first, then minimal code, then suite.

## Wave 0 — reproducibility
- W0.1 `git add` the 10 untracked live files (nvr_events, nvr_voice_config,
  jev-router nvr.py + vacuum_zones.py, 6 test files); `identity/` into the
  parent ai-prod repo (excluding data/runtime secrets).
- W0.2 `.gitignore`/`.dockerignore`: .superpowers/, .worktrees/,
  .nvl-face-work/, .nvr-face-work/, suite_*.txt, testwrite,
  vg_cleanup_ids.txt, .env.*, utterance_samples/, logs/.
  Archive root junk to /tmp (reversible), `setup_gateway.sh` and
  `scripts/ship_endpoint.sh` to docs/archive/*.example.

## Wave 1 — speech honesty
- W1.1 Unify on/off verdict: shared semantics in onoff_verify.py
  (both services byte-identical copies kept in sync by test):
  sensorless entity is never `reached` on state alone; one read schedule
  (0.8/1.5/2.5) in both services.
- W1.2 Worker `media_control`: empty post-call snapshot = failure, never ok.
- W1.3 Light-automation tie/restore: check `call_service` result ok before
  recording/popping override.
- W1.4 Worker serialisation: per-/invoke lock (threading) so honesty buffers
  and same-block guard are single-turn; tool deadline refused after
  WORKER_TIMEOUT; honesty retry cannot exceed the deadline.
- W1.5 Classifier `no_tool` returns complex_logic (not an easy route).
- W1.6 `pantry` in STREAM_DEFAULT_AREA/_PREP_PHRASE (verify HA area name);
  Telegram camera list built from live sessions, not env at boot.
- W1.7 Blind-path honesty: claim stems for light-set wording; lesson
  emitter decision (implement deterministic emitter on verified outcomes
  or remove router plumbing) + lessons scroll status filter.
- W1.8 Download path: one deadline across MCP handshake+call; spoken
  confirmation from the added torrent; transport failure ≠ «не нашла релиза».

## Wave 2 — loop thread & timeouts
- W2.1 MP3 decode via asyncio.to_thread in stream_tts_pcm and _tts_fetch.
- W2.2 Hermes/Nanobot ClientTimeouts (total + sock_read); chat budget is
  per-turn not per-target; wait_for around generate_response at call sites.
- W2.3 ProviderChain built once (rebuilt on backend switch); empty STT
  result is not a breaker failure.
- W2.4 Bounded VAD processing (pending-task bound or single consumer queue
  with drop counter); ffmpeg stderr drain task per cycle.
- W2.5 verify_auth limits failures only; ESP32 frames duration cap;
  save_db snapshot + atomic replace; _env_int/_env_float helpers;
  player sentence failure continues (exc_info) instead of break.
- W2.6 Stall watchdog thread: timestamped dumps, skip self-frames
  (replace faulthandler fuse if tests allow).
- W2.7 Utterance dump size cap with oldest-first prune; Telegram voice
  download byte cap + decode subprocess timeout.

## Wave 3 — CI honesty
- W3.1 Workflow: stage config/*.onnx + silero_vad.onnx; `pytest -rs` with
  pinned skip allowlist; build router+worker images; worker ack test
  inside worker image.
- W3.2 pyproject.toml (asyncio_mode, ruff F rules), conftest.py restoring
  ort.InferenceSession for ring tests; ring float assertion → approx
  after measuring delta; fix all ruff F findings.
- W3.3 Doc gates + watchdog --self-test + bash -n in CI; fix
  check_doc_numbers SUITE regex (hard fail on no match);
  check_env_wiring compose fixture inside repo.
- W3.4 Dependency pins frozen from built image (3 services +
  speexdsp-ns into requirements); gateway Dockerfile `COPY *.py`;
  drop EXPOSE 8080.

## Wave 4 — structure
- W4.1 `_build_camera_config` table-driven env overlay (behaviour identical).
- W4.2 `_handle` split per route (helpers extracted, orchestration kept).
- W4.3 `_vad_process` split into phase helpers.
- W4.4 Shared tables: AREAS/HINTS values sync-tested; one facet predicate
  in onoff_verify; one sentence-splitter implementation used by gateway,
  router, worker (byte-sync tested).
- W4.5 Dead code removal: engine legacy chain, unreachable blocks,
  unused imports/functions (only where grep proves no caller).
- W4.6 Direct arbiter tests (fake clock); convert worst getsource tests
  to behavioural captures.

## Deploy
- Rebuild jev-router + smolagents-worker + voice_gateway images via
  docker.sock; health-gated recreate; verify /health, sessions, safe
  /route probes (time query). No camera TTS probes, no camera state
  changes. Tag v2.94 locally, README badge bump. No push.
