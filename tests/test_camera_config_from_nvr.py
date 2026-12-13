"""The NVR-driven CameraConfig: env is the base, NVR values win.

Each override is checked in both directions: an NVR value must beat env, and
an absent one must leave env exactly as it was - the second half is what keeps
the five working rooms unchanged while they migrate one by one.
"""
import main
import nvr_voice_config as nvc

CAM_ID = "e21e0a29-be66-4f2b-b245-e6383bbec74d"


def _voice(**kw):
    base = dict(name="livingroom", camera_id=CAM_ID)
    base.update(kw)
    return nvc.VoiceCamera(**base)


def test_nvr_values_override_env(monkeypatch):
    monkeypatch.setenv("GO2RTC_SOURCE_URL_LIVINGROOM", "rtsp://env/stream")
    monkeypatch.setenv("CAMERA_PLAY_AUDIO_URL_LIVINGROOM", "http://env/play_audio")
    v = _voice(
        source_url="rtsp://nvr/alias",
        play_audio_url="http://cam/play_audio",
        play_audio_user="root",
        play_audio_password="pw",
        settings={"wake_word": "домовой", "pause_endpoint": True},
    )
    cfg = main._build_camera_config("livingroom", None, v)
    assert cfg.go2rtc_source_url == "rtsp://nvr/alias"
    assert cfg.play_audio_url == "http://cam/play_audio"
    assert cfg.play_audio_user == "root"
    assert cfg.play_audio_password == "pw"
    assert cfg.wake_keyword == "домовой"
    assert cfg.pause_endpoint is True


def test_env_fills_what_nvr_does_not_carry(monkeypatch):
    monkeypatch.setenv("GO2RTC_SOURCE_URL_LIVINGROOM", "rtsp://env/stream")
    cfg = main._build_camera_config("livingroom", None, _voice(settings={}))
    assert cfg.go2rtc_source_url == "rtsp://env/stream"
    assert cfg.wake_keyword == "компьютер"


def test_voice_none_is_the_old_path(monkeypatch):
    monkeypatch.setenv("GO2RTC_SOURCE_URL_LIVINGROOM", "rtsp://env/stream")
    a = main._build_camera_config("livingroom", None, None)
    b = main._build_camera_config("livingroom", None)
    # vad holds an engine instance: comparing by identity is meaningless.
    va = {k: v for k, v in vars(a).items() if k != "vad"}
    vb = {k: v for k, v in vars(b).items() if k != "vad"}
    assert va == vb


def test_a_room_with_play_audio_skips_webrtc_unless_asked(monkeypatch):
    assert main._build_camera_config(
        "livingroom", None, _voice(play_audio_url="http://cam/play_audio")
    ).webrtc is False
    asked = _voice(
        play_audio_url="http://cam/play_audio", settings={"webrtc": True}
    )
    assert main._build_camera_config("livingroom", None, asked).webrtc is True


def test_an_explicit_false_setting_wins_over_env(monkeypatch):
    # Key presence decides, not truthiness: False is a deliberate
    # "off", and `if settings.get(...)` would lose it.
    monkeypatch.setenv("CAMERA_ATTENTION_PIP_LIVINGROOM", "true")
    v = _voice(settings={"attention_pip": False})
    assert main._build_camera_config("livingroom", None, v).attention_pip is False


# --- Characterization of the env layer (wave 4.1 table-driven refactor) ------
# These pin the CURRENT semantics of every pattern the refactor must
# preserve: or-chain strings, getenv-default bools (empty room value
# WINS over the global), numeric or-chains with 0 = unset.

_CLEAN_KEYS = [
    "WAKE_WORD", "WAKE_WORD_KITCHEN", "CAMERA_WEBRTC", "CAMERA_WEBRTC_KITCHEN",
    "CAMERA_PAUSE_RATIO", "CAMERA_PAUSE_RATIO_KITCHEN", "CAMERA_FOLLOWUP",
    "CAMERA_FOLLOWUP_KITCHEN", "CAMERA_PAUSE_ENDPOINT",
]


def _clean(monkeypatch):
    for k in _CLEAN_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_env_defaults(monkeypatch):
    _clean(monkeypatch)
    cfg = main._build_camera_config("kitchen", None)
    assert cfg.wake_keyword == "компьютер"
    assert cfg.webrtc is True
    assert cfg.pause_endpoint is False
    assert cfg.followup_window == "question"
    assert cfg.pause_ratio == 0.0
    assert cfg.streaming_stt is False


def test_env_room_bool_empty_string_wins_over_global(monkeypatch):
    _clean(monkeypatch)
    monkeypatch.setenv("CAMERA_WEBRTC", "true")
    monkeypatch.setenv("CAMERA_WEBRTC_KITCHEN", "")
    assert main._build_camera_config("kitchen", None).webrtc is False
    assert main._build_camera_config("livingroom", None).webrtc is True


def test_env_numeric_room_or_global_chain(monkeypatch):
    _clean(monkeypatch)
    monkeypatch.setenv("CAMERA_PAUSE_RATIO", "0.4")
    assert main._build_camera_config("livingroom", None).pause_ratio == 0.4
    monkeypatch.setenv("CAMERA_PAUSE_RATIO_KITCHEN", "0.7")
    assert main._build_camera_config("kitchen", None).pause_ratio == 0.7
    monkeypatch.setenv("CAMERA_PAUSE_RATIO_KITCHEN", "0")
    assert main._build_camera_config("kitchen", None).pause_ratio == 0.0


def test_env_wake_word_room_override(monkeypatch):
    _clean(monkeypatch)
    monkeypatch.setenv("WAKE_WORD_KITCHEN", "домовой")
    assert main._build_camera_config("kitchen", None).wake_keyword == "домовой"
    assert main._build_camera_config("livingroom", None).wake_keyword == "компьютер"


def test_env_invalid_numeric_falls_back_instead_of_crashing(monkeypatch):
    """Wave 4.1 expectation (fixtured by the refactor): a typo in a numeric
    room override previously raised ValueError out of _build_camera_config,
    killing the session start. It must fall back to 0 (= unset) + log."""
    _clean(monkeypatch)
    monkeypatch.setenv("CAMERA_PAUSE_RATIO_KITCHEN", "abc")
    assert main._build_camera_config("kitchen", None).pause_ratio == 0.0
