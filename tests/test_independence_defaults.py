"""Independence gates: no home-LAN defaults in the core, root packaging exists.

The core may depend only on four external ports (STT, TTS, go2rtc, an
agent). Any hardcoded home address (192.168.*, edge_tts, nanobot service
name) as a `os.getenv` default silently makes a fresh deployment talk to
somebody else's house instead of failing honestly. Root packaging must
provide a standalone compose with profiles and an env example.
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Runtime core modules (top-level .py). The cascade module is deployed
# separately and has its own env example; scripts/tests are not runtime.
_URL_DEFAULT = re.compile(
    r'os\.getenv\(\s*"[A-Z_0-9]+"\s*,\s*"[^"]*(?:192\.168\.|edge_tts|ws://nanobot)'
)


def _core_py_files():
    for name in sorted(os.listdir(ROOT)):
        if name.endswith(".py") and os.path.isfile(os.path.join(ROOT, name)):
            yield name


def test_no_home_lan_url_defaults_in_core():
    # Whole-file scan, not line by line: `os.getenv(` and its default URL are
    # often split across lines, and a per-line scan cannot see those (the
    # WHISPER_URL default survived a green gate exactly that way).
    offenders = []
    for name in _core_py_files():
        with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
            text = fh.read()
        for m in _URL_DEFAULT.finditer(text):
            lineno = text.count("\n", 0, m.start()) + 1
            offenders.append(f"{name}:{lineno}: {m.group(0)[:120]!r}")
    assert not offenders, (
        "home-LAN service literals must not be defaults in the core; "
        "require the env var instead:\n" + "\n".join(offenders)
    )


def test_camera_config_has_no_home_defaults():
    with open(os.path.join(ROOT, "camera_client.py"), encoding="utf-8") as fh:
        src = fh.read()
    for field in ("go2rtc_host", "whisper_url", "tts_url", "nanobot_url",
                  "speaker_id_url"):
        m = re.search(rf"{field}:\s*str\s*=\s*\"([^\"]*)\"", src)
        assert m, f"{field} default not found"
        assert m.group(1) == "", f"{field} must default to '' (got {m.group(1)!r})"


def test_no_home_telegram_people_seeds_in_core():
    # Personal chat ids are deployment data, not code: they live in the
    # gitignored config/telegram_people.json (or an identity service). A
    # literal seed map shipped the family's chat ids to every clone.
    with open(os.path.join(ROOT, "main.py"), encoding="utf-8") as fh:
        text = fh.read()
    m = re.search(r"TG_PERSON_DEFAULTS\s*=\s*(\{[^}]*\})", text)
    assert m, "TG_PERSON_DEFAULTS not found in main.py"
    assert m.group(1).strip() == "{}", (
        "home chat-id seeds must be empty; put them in the gitignored "
        f"telegram_people.json instead (got {m.group(1)[:120]!r})"
    )


def test_root_compose_has_profiles_and_go2rtc_example():
    compose_path = os.path.join(ROOT, "docker-compose.yml")
    assert os.path.isfile(compose_path), "root docker-compose.yml missing"
    with open(compose_path, encoding="utf-8") as fh:
        compose = fh.read()
    assert "voice_gateway:" in compose
    assert "profiles:" in compose and "cameras" in compose
    assert "go2rtc" in compose
    assert os.path.isfile(os.path.join(ROOT, "deploy", "examples", "go2rtc.yaml"))
    assert os.path.isfile(os.path.join(ROOT, ".env.example"))
