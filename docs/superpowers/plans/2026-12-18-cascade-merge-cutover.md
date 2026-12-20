# Cascade Module Branch — Merge & Cutover Checklist

> **DONE 2026-12-20**: steps 1–4 and the later cascade cutover were executed
> (parent compose now builds from `modules/cascade/...`, the `services`
> symlink is removed). Kept as the record of the order and the rollback.

Prepared 2026-12-18. Branch `feat/cascade-module-extraction`, base `main`
(e6e5a04). Merge is a fast-forward (main has not moved). Full suite verified
on the branch tree: 1357 passed, 6 skipped.

## Why the order below is mandatory

Production `voice_gateway` bind-mounts individual files from the main
checkout (`main.py`, `backends.py`, `camera_client.py`, …), so merging this
branch changes the code the *next* container start will run — including a
watchdog-triggered auto-restart, whose timing we do not control. The new
`main.py` builds TTS presets from env and refuses a boot preset without a
URL. Production runs `TTS_BACKEND=silero`, so the silero URL env var must
be present in the container's environment *before* the first start on new
code. Environment in a compose-created container is fixed at creation
time; a plain restart does not re-read it. Therefore: merge + recreate must
happen back-to-back, and every heavy command runs sequentially (host stack
was stall-marked once already; do not stack builds).

## Checklist

1. **Edit parent compose first** (`/mnt/media/docker-compose/ai-prod/docker-compose.yml`,
   `voice_gateway.environment`, next to `TTS_BACKEND=silero`):
   `- TTS_SILERO_URL=http://192.168.22.102:5053/v1/audio/speech`
   Optional, only if runtime switching to them is wanted later:
   `TTS_COQUI_URL=http://192.168.22.102:5051/v1/audio/speech`,
   `TTS_COQUI_STREAM_URL=http://192.168.22.102:5051/v1/audio/speech/stream`,
   `TTS_EDGE_URL=http://edge_tts:5050/v1/audio/speech`. Without them those
   switches answer 400 — safe, just unavailable.
   Do not change the `jev-router`/`smolagents-worker` build contexts in
   this step: `voice_gateway/services` is a symlink to `modules/cascade`
   until the later cascade cutover.
2. **Merge** in the main checkout:
   `git merge --ff-only feat/cascade-module-extraction`
3. **Immediately recreate only the gateway** (same sitting, no plain restart
   before this):
   `cd /mnt/media/docker-compose/ai-prod && docker compose up -d --force-recreate voice_gateway`
   Never `docker compose up` for the whole project here — scope every
   command to the `voice_gateway` service.
4. **Verify** (logs are UTC; add 3 h for MSK):
   - `docker logs voice_gateway | grep "TTS backend -> silero"` — URL must be
     the new env value, no ValueError/crash loop (`docker ps` shows the
     container staying Up, RestartCount not climbing).
   - `docker logs voice_gateway | grep "LLM backend: Cascade"`.
   - `curl -fsS http://127.0.0.1:18792/health`
   - Voice checks: wake word + a simple light command in one room (L1 fast
     path), then one L2-type question. Confirm rooms hear replies via
     `/play_audio` as before.
5. **Cascade containers: no action at this merge.** Their images are baked;
   old build contexts resolve through the symlink. Their rebuild + context
   switch to `modules/cascade/...` and symlink removal are a later,
   separate cutover.

## Rollback

- Code: `git reset --hard e6e5a04` on local main (merge was fast-forward and
  unpushed at cutover time) or `git revert` of the merge commit.
- Then recreate `voice_gateway` once more. The added `TTS_SILERO_URL`
  compose line is harmless to the old code — leave or remove at leisure.

## After cutover (later, separate branch)

- Switch parent compose jev-router/smolagents-worker build contexts to
  `./voice_gateway/modules/cascade/...`, rebuild those two images
  sequentially, recreate them, re-run the voice matrix.
- Remove the `services` symlink and the legacy-path test.
