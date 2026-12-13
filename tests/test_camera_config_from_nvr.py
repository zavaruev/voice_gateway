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
    # vad держит экземпляр движка: сравнивать по идентичности бессмысленно.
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
    # Наличие ключа решает, а не его истинность: False - это осознанное
    # «выключить», и `if settings.get(...)` потерял бы его.
    monkeypatch.setenv("CAMERA_ATTENTION_PIP_LIVINGROOM", "true")
    v = _voice(settings={"attention_pip": False})
    assert main._build_camera_config("livingroom", None, v).attention_pip is False
