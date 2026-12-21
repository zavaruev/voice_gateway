"""Camera snapshot -> satellite screen: host the JPEG, send its URL.

The ESP firmware's preview tool only fetches a URL, so the gateway stores
the image it got from the cascade and sends the device a link to it.
"""

import base64

import pytest

import backends
import main as m


class _WS:
    def __init__(self):
        self.sent = []

    async def send_json(self, msg):
        self.sent.append(msg)


@pytest.mark.asyncio
async def test_show_preview_hosts_the_jpeg_and_sends_the_url(monkeypatch, tmp_path):
    sent = []

    async def fake_send(ws, sid, tool, args=None, req_id=None):
        sent.append((tool, args))

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "http://10.0.0.2:18792")
    item = backends.PreviewImage(data=base64.b64encode(b"ABC").decode())

    await m.show_preview(_WS(), {"sid": "s1"}, item)

    files = list(tmp_path.glob("preview-*.jpg"))
    assert len(files) == 1 and files[0].read_bytes() == b"ABC"
    tool, args = sent[-1]
    assert tool == "self.screen.preview_image"
    assert args["url"].startswith("http://10.0.0.2:18792/preview/")
    assert args["url"].endswith(".jpg")


@pytest.mark.asyncio
async def test_show_preview_keeps_only_the_last_images(monkeypatch, tmp_path):
    for i in range(m.PREVIEW_KEEP + 2):
        (tmp_path / f"preview-{i:013d}.jpg").write_bytes(b"old")

    async def fake_send(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "http://10.0.0.2:18792")
    item = backends.PreviewImage(data=base64.b64encode(b"new").decode())

    await m.show_preview(_WS(), {"sid": "s1"}, item)

    assert len(list(tmp_path.glob("preview-*.jpg"))) == m.PREVIEW_KEEP


@pytest.mark.asyncio
async def test_show_preview_is_skipped_without_a_reachable_address(
    monkeypatch, tmp_path
):
    sent = []

    async def fake_send(ws, sid, tool, args=None, req_id=None):
        sent.append(tool)

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "")

    await m.show_preview(_WS(), {"sid": "s1"},
                         backends.PreviewImage(data=base64.b64encode(b"x").decode()))

    assert sent == []


@pytest.mark.asyncio
async def test_showing_a_preview_marks_the_turn(monkeypatch, tmp_path):
    async def fake_send(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "http://10.0.0.2:18792")
    state = {"sid": "s1"}

    await m.show_preview(_WS(), state,
                         backends.PreviewImage(data=base64.b64encode(b"x").decode()))

    assert state["preview_shown"] is True
