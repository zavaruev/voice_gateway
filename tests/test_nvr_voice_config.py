"""Contract of the NVR voice-room config pull.

The module sits next to the live audio path, so its contract is: never raise,
and keep "unreachable" (None) distinguishable from "reachable and empty" ([]).
"""
import asyncio

import nvr_voice_config as nvc


def payload(*cameras):
    return {"cameras": list(cameras)}


def camera(name="livingroom", **kw):
    base = {
        "name": name,
        "camera_id": "e21e0a29-be66-4f2b-b245-e6383bbec74d",
        "stream": name,
        "source_url": f"rtsp://127.0.0.1:18554/{name}",
        "play_audio_url": "http://192.168.22.241/play_audio",
        "play_audio_user": "root",
        "play_audio_password": "2441",
        "nats_url": "nats://127.0.0.1:4222",
        "settings": {},
    }
    base.update(kw)
    return base


def test_the_cameras_payload_is_parsed():
    cams = nvc.parse_cameras(payload(camera()))
    assert len(cams) == 1
    c = cams[0]
    assert c.name == "livingroom"
    assert c.camera_id.startswith("e21e0a29")
    assert c.source_url.endswith("/livingroom")
    assert c.play_audio_url.endswith("/play_audio")
    assert c.play_audio_user == "root"
    assert c.play_audio_password == "2441"
    assert c.nats_url == "nats://127.0.0.1:4222"


def test_an_empty_list_is_not_a_failure():
    # An empty list from a reachable NVR is authoritative: all rooms unticked.
    # It must NOT look like unreachability, or unticking everything becomes impossible.
    assert nvc.parse_cameras(payload()) == []


def test_a_duplicate_is_skipped_not_fatal():
    cams = nvc.parse_cameras(payload(camera(), camera()))
    assert [c.name for c in cams] == ["livingroom"]


def test_a_bad_room_name_is_skipped():
    cams = nvc.parse_cameras(payload(camera(name="Living Room!"), camera(name="kitchen")))
    assert [c.name for c in cams] == ["kitchen"]


def test_a_hyphenated_room_is_accepted():
    # camera-corridor1 exists: the hyphen is legal, and forbidding it would
    # silently drop the room.
    cams = nvc.parse_cameras(payload(camera(name="camera-corridor1")))
    assert cams[0].name == "camera-corridor1"


def test_unknown_settings_are_dropped_not_fatal():
    cams = nvc.parse_cameras(payload(camera(settings={"teleport": True, "pause_endpoint": True})))
    assert cams[0].settings == {"pause_endpoint": True}


def test_a_wrong_setting_type_falls_back():
    cams = nvc.parse_cameras(payload(camera(settings={"pause_endpoint": "yes", "wake_word": "домовой"})))
    assert cams[0].settings == {"wake_word": "домовой"}


def test_a_bool_is_not_a_number():
    # bool is a subclass of int in Python: without a separate check True would
    # pass into a numeric setting and become a 1.0 threshold.
    cams = nvc.parse_cameras(payload(camera(settings={"wake_threshold": True})))
    assert cams[0].settings == {}


def test_an_out_of_range_number_is_dropped():
    cams = nvc.parse_cameras(payload(camera(settings={"wake_threshold": 7})))
    assert cams[0].settings == {}


def test_a_bad_payload_shape_is_an_error():
    import pytest

    with pytest.raises(nvc.ConfigError):
        nvc.parse_cameras({"nope": 1})


class _Resp:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        import json

        return json.loads(self._body)


class _Session:
    def __init__(self, resp=None, exc=None):
        self.resp = resp
        self.exc = exc

    def get(self, url, **kw):
        if self.exc:
            raise self.exc
        return self.resp


# Async checks run through asyncio.run, as everywhere in the suite:
# the project has no pytest-asyncio markers or asyncio_mode config.
def test_a_good_reply_is_returned():
    sess = _Session(_Resp(body=b'{"cameras": []}'))
    # [] not None: "reachable and empty" differs from "unreachable".
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) == []


def test_a_bad_payload_shape_returns_none():
    sess = _Session(_Resp(body=b'{"nope": 1}'))
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) is None


def test_bad_json_returns_none():
    sess = _Session(_Resp(body=b"not json"))
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) is None


def test_fetch_failure_returns_none():
    sess = _Session(exc=RuntimeError("connect refused"))
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) is None


def test_fetch_http_error_returns_none():
    sess = _Session(_Resp(status=401, body=b"{}"))
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) is None


def test_a_payload_with_no_usable_entries_returns_none():
    # Every entry is broken: for the gateway this is indistinguishable from
    # "all rooms unticked", and a contract drift must not take the whole
    # house down. Only a genuinely empty array is authoritative.
    sess = _Session(_Resp(body=b'{"cameras": [{"name": "Bad Name!"}, {}]}'))
    assert asyncio.run(nvc.fetch_cameras(sess, "http://nvr/x", "t")) is None
