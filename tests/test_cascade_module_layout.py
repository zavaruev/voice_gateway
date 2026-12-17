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
