# Cascade Module Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract `services/jev-router` (L1) and `services/smolagents-worker` (L2) into a separately deployable module at `modules/cascade/` with its own compose, env example, README and wire CONTRACT — with zero behavior change and zero impact on the locally running production containers.

**Architecture:** Physical move of both services under `modules/cascade/`, a temporary compatibility symlink `services -> modules/cascade` for the parent `ai-prod` compose build contexts, and updates to all in-repo references (CI staging, test `sys.path` inserts, ruff paths, INSTALL snippet, README table). The module is deployable on its own via `modules/cascade/compose.yml`; the gateway still reaches it only through `CascadeBackend` → SSE `POST /route` (contract v1, unchanged).

**Tech Stack:** Python 3.12, FastAPI/uvicorn (both services, unchanged), Docker Compose, pytest (inside built images, per existing CI pattern).

**Spec:** `docs/superpowers/specs/2026-12-17-voice-gateway-independence-design.md`

## Global Constraints

- Production safety: never build, tag, restart or recreate any running container. Test images use unique tags (`vg-cascade-test:*`, `cascade-module-test:*`); never `ai-prod-*` tags (Watchtower runs on this host).
- Do not edit `/mnt/media/docker-compose/ai-prod/docker-compose.yml` in this increment.
- No secrets in any new file: env examples use placeholders only. (The parent compose contains live tokens — copy variable *names*, never values.)
- No behavior change in L1/L2/gateway code: this increment moves files and updates paths only. Any code edit beyond path strings is out of scope.
- Prose in docs/comments is English; Cyrillic strings are data (repo `check_lang.py` gate).
- Existing untracked user files in the main checkout (`docs/superpowers/specs/2026-11-29-*`, `2026-11-30-*`, `2026-12-07-*`, `2026-12-08-*` and matching plans) are not ours to touch.

## Review Focus

- Parent compose builds `voice_gateway/services/jev-router` — after the move this must still resolve (symlink) or the next manual redeploy breaks. A broken symlink here is the single most likely production incident from this change.
- CI staging copies `services/` into test images; if the copy follows the symlink wrongly, router tests silently test stale code or skip.
- Test files inserting `services/jev-router` into `sys.path` must run the *moved* code, not an old copy.
- Docker build context through a symlinked directory component must actually contain the Dockerfile and sources.
- Module compose must not inject production env values or override the parent deployment's variables when both composes exist on the same host (namespaces: module compose is standalone-only until cutover).

---

### Task 1: Module layout contract test (RED)

**Files:**
- Test: `tests/test_cascade_module_layout.py` (new)

**Interfaces:**
- Consumes: nothing.
- Produces: the layout contract later tasks must satisfy — canonical paths `modules/cascade/jev-router/app.py`, `modules/cascade/smolagents-worker/app.py`, `modules/cascade/compose.yml`, `modules/cascade/.env.example`, `modules/cascade/README.md`, `modules/cascade/CONTRACT.md`; compat path `services/jev-router/app.py` resolvable; compose builds from `./jev-router` and `./smolagents-worker`; `.env.example` names the module's external variables; CONTRACT.md documents `/route`, `/invoke`, `/health` and SSE events `route`, `sentence`, `progress`, `error`, `done`.

- [ ] **Step 1: Write the failing test**

```python
"""Module layout contract: the cascade is a separately deployable module.

Canonical location is modules/cascade/. The legacy services/ path must keep
resolving (symlink) until the parent ai-prod compose is updated at cutover,
because production builds ./voice_gateway/services/jev-router from there.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = os.path.join(ROOT, "modules", "cascade")


def _read(rel):
    with open(os.path.join(MODULE, rel), encoding="utf-8") as fh:
        return fh.read()


def test_module_contains_both_services():
    for rel in ("jev-router/app.py", "jev-router/Dockerfile",
                "smolagents-worker/app.py", "smolagents-worker/Dockerfile",
                "compose.yml", ".env.example", "README.md", "CONTRACT.md"):
        assert os.path.isfile(os.path.join(MODULE, rel)), rel


def test_legacy_services_path_still_resolves():
    # Parent ai-prod compose builds from voice_gateway/services/... until
    # cutover; the moved code must remain reachable through that path.
    assert os.path.isfile(os.path.join(ROOT, "services", "jev-router", "app.py"))
    assert os.path.isfile(os.path.join(ROOT, "services", "smolagents-worker", "app.py"))


def test_module_compose_builds_from_module_contexts():
    compose = _read("compose.yml")
    assert "jev-router:" in compose and "./jev-router" in compose
    assert "smolagents-worker:" in compose and "./smolagents-worker" in compose
    assert "network_mode: host" in compose


def test_env_example_names_external_dependencies_without_secrets():
    env = _read(".env.example")
    for var in ("OLLAMA_URL", "QDRANT_URL", "HA_URL", "HA_TOKEN",
                "HERMES_URL", "HERMES_API_KEY", "OMNIROUTE_URL",
                "SCALE_MCP_URL", "TORRENT_UPDATER_MCP_URL", "VALETUDO_URL",
                "NVR_MCP_URL", "KODI_HOSTS"):
        assert var in env, var
    lowered = env.lower()
    assert "eyj" not in lowered  # no JWT literals


def test_contract_documents_wire_endpoints_and_events():
    contract = _read("CONTRACT.md")
    for token in ("/route", "/invoke", "/health",
                  "route", "sentence", "progress", "error", "done"):
        assert token in contract, token
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_cascade_module_layout.py -q` inside a test-built gateway image (host has no python3; use the CI staging pattern with a unique tag).
Expected: FAIL — `modules/cascade` does not exist.

- [ ] **Step 3: Commit**

```bash
git add tests/test_cascade_module_layout.py
git commit -m "test: pin the cascade module layout contract before extraction"
```

### Task 2: Move services into modules/cascade + module packaging files

**Files:**
- Move: `services/jev-router/` → `modules/cascade/jev-router/`
- Move: `services/smolagents-worker/` → `modules/cascade/smolagents-worker/`
- Create: `modules/cascade/compose.yml`
- Create: `modules/cascade/.env.example`
- Create: `modules/cascade/README.md`
- Create: `modules/cascade/CONTRACT.md`
- Create: symlink `services -> modules/cascade`

**Interfaces:**
- Consumes: layout contract from Task 1.
- Produces: canonical module tree; `compose.yml` services `jev-router` (8091) and `smolagents-worker` (8092), `network_mode: host`, env passed through from the shell/.env with empty defaults, router state volume `./router_state:/app/data` on L1; CONTRACT.md sections: endpoints, SSE event shapes, ack semantics owned by gateway `CascadeBackend`, timeouts (WORKER_TIMEOUT=120), version `contract v1`.

- [ ] **Step 1: Move the directories**

```bash
mkdir -p modules/cascade
git mv services/jev-router modules/cascade/jev-router
git mv services/smolagents-worker modules/cascade/smolagents-worker
ln -s modules/cascade services
```

- [ ] **Step 2: Write `modules/cascade/compose.yml`**

Services mirror the parent compose *names and wiring* (env var names, `network_mode: host`, L1 volume) but every value comes from the environment; no literals, no secrets, no `container_name` collisions with production (`cascade-module-*` names instead). Env lists are copied from the parent compose/ configs (`services/jev-router/config.py`, `services/smolagents-worker/config.py` after the move) as names only.

- [ ] **Step 3: Write `.env.example`, `README.md`, `CONTRACT.md`**

`.env.example`: every variable named in Task 1 plus `EMBED_MODEL`, `OMNIROUTE_COMBO`, `HERMES_MODEL`, `WORKER_URL`, timeouts — placeholder values (`http://localhost:11434`, `<token>`), with comments stating which features degrade when a variable is empty. README: what the module is, how to run standalone (`docker compose --env-file .env up -d --build`), relationship to the gateway (`LLM_BACKEND=cascade`), and the cutover note for the parent compose (build contexts change `voice_gateway/services/...` → `voice_gateway/modules/cascade/...`, then the symlink is removed). CONTRACT.md: the v1 wire contract exactly as `backends.CascadeBackend` and `jev-router/app.py` implement it today.

- [ ] **Step 4: Run the layout test**

Expected: PASS (all five tests).

- [ ] **Step 5: Commit**

```bash
git add -A modules services
git commit -m "refactor: extract jev-router and smolagents-worker into modules/cascade"
```

### Task 3: Update in-repo references to canonical paths

**Files:**
- Modify: `.github/workflows/tests.yml` (build contexts `services/jev-router` → `modules/cascade/jev-router`, worker context, `docker cp services` staging → `docker cp modules` staging to `modules/cascade`, ruff path list)
- Modify: `tests/test_hint_sync.py` (`sys.path.insert` → `modules/cascade/...`)
- Modify: `tests/test_router_resolution.py` docstring/path logic if it builds the services path
- Modify: `README.md` component table row (`services/jev-router/` → `modules/cascade/`)
- Modify: `docs/INSTALL.md` Path B compose snippet build contexts (`./services/jev-router` → `./modules/cascade/jev-router`, same for worker) and the services table source column
- Modify: `AGENTS.md` only where it names the services' location as current fact

**Interfaces:**
- Consumes: canonical paths from Task 2.
- Produces: zero operational references to `services/jev-router` / `services/smolagents-worker` outside (a) git history, (b) the compat symlink itself, (c) clearly historical notes.

- [ ] **Step 1: Find every operational reference**

Run: `grep -rn "services/jev-router\|services/smolagents-worker\|services/jev\|cp services" --include="*.py" --include="*.yml" --include="*.md" .` (exclude `.worktrees/`, `docs/superpowers/plans|specs` history, `logs/`).
Expected: a finite list; each hit is classified canonical-now or historical.

- [ ] **Step 2: Update CI workflow**

Contexts and staging copies use `modules/cascade/...`. The skip-budget allowlist and job structure stay identical.

- [ ] **Step 3: Update tests and docs**

`sys.path` inserts point at `modules/cascade/...`; README/INSTALL/AGENTS reflect the new location. Do not rewrite historical changelog entries.

- [ ] **Step 4: Re-run the grep**

Expected: no remaining operational `services/...` references.

- [ ] **Step 5: Commit**

```bash
git add .github tests README.md docs/INSTALL.md AGENTS.md
git commit -m "refactor: point CI, tests and docs at modules/cascade canonical paths"
```

### Task 4: Verify in test-built images (no production contact)

**Files:**
- Test: `tests/test_cascade_module_layout.py`, `tests/test_hint_sync.py`, `tests/test_router_resolution.py`, `tests/test_cascade_backend.py`, worker tests (`tests/test_honesty.py` etc. per CI worker job list)

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: evidence in unique-tagged images.

- [ ] **Step 1: Build test images with unique tags**

```bash
docker build -t vg-cascade-test:local .
docker build -t cascade-module-test:l1 modules/cascade/jev-router
docker build -t cascade-module-test:l2 modules/cascade/smolagents-worker
```

Expected: all three build. (This also proves the module Dockerfiles work from their new contexts.)

- [ ] **Step 2: Run gateway-side subset in the gateway test image**

Stage sources the CI way (`docker cp` of `./*.py`, `modules`, `templates`, `tests`, `config/*.onnx`, `silero_vad.onnx`), install pytest deps inside the throwaway container, run `test_cascade_module_layout.py test_hint_sync.py test_router_resolution.py test_cascade_backend.py`.
Expected: PASS.

- [ ] **Step 3: Run worker-side subset in the L2 test image**

Stage `tests` + `modules` per the CI worker job; run `test_worker_ack_wiring.py test_worker_deadline.py test_worker_media_control.py test_honesty.py`.
Expected: PASS.

- [ ] **Step 4: Run doc gates touched by this change**

Inside a test container or via the image: `python3 scripts/check_doc_numbers.py --self-test`, `check_lang.py` on edited docs if runnable.
Expected: PASS (or record pre-existing failures with evidence they predate this branch).

- [ ] **Step 5: Verify production untouched**

Run: `docker ps` and confirm `voice_gateway`, `jev-router`, `smolagents-worker` start times are unchanged from branch start.
Expected: identical uptimes; no new containers with production names.

- [ ] **Step 6: Commit** (only if verification required fixes)

```bash
git commit -m "test: verify cascade module extraction in test-built images"
```

---

## Out of scope (later increments, separate plans)

- Core de-hardcoding of LAN defaults / TTS presets; generic `openai` backend.
- OpenCode adapter.
- Standalone go2rtc profile in root compose; optional-core plugins default OFF.
- Parent `ai-prod` compose cutover (build context switch + symlink removal) — explicit production step with the user present.
