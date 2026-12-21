"""Camera snapshot -> satellite screen: host the image, send its URL.

The ESP firmware's preview tool only fetches a URL and its LVGL build only
decodes PNG, so the gateway converts the NVR JPEG and hosts the result.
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


@pytest.fixture
def sent(monkeypatch):
    calls = []

    async def fake_send(ws, sid, tool, args=None, req_id=None):
        calls.append((tool, args))

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    return calls


@pytest.fixture
def preview_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "http://10.0.0.2:18792")
    # The real converter shells out to ffmpeg; its own live behaviour is
    # checked in production, the wiring here.
    monkeypatch.setattr(m, "_jpeg_to_png", lambda raw: b"PNGDATA")
    return tmp_path


@pytest.mark.asyncio
async def test_show_preview_hosts_the_png_and_sends_the_url(sent, preview_dir):
    item = backends.PreviewImage(data=base64.b64encode(b"JPEG").decode())

    await m.show_preview(_WS(), {"sid": "s1"}, item)

    files = list(preview_dir.glob("preview-*.png"))
    assert len(files) == 1 and files[0].read_bytes() == b"PNGDATA"
    tool, args = sent[-1]
    assert tool == "self.screen.preview_image"
    assert args["url"].startswith("http://10.0.0.2:18792/preview/")
    assert args["url"].endswith(".png")


@pytest.mark.asyncio
async def test_show_preview_keeps_only_the_last_images(sent, preview_dir):
    for i in range(m.PREVIEW_KEEP + 2):
        (preview_dir / f"preview-{i:013d}.png").write_bytes(b"old")

    await m.show_preview(
        _WS(), {"sid": "s1"},
        backends.PreviewImage(data=base64.b64encode(b"new").decode()),
    )

    assert len(list(preview_dir.glob("preview-*.png"))) == m.PREVIEW_KEEP


@pytest.mark.asyncio
async def test_show_preview_is_skipped_without_a_reachable_address(
    sent, monkeypatch, tmp_path
):
    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "")
    monkeypatch.setattr(m, "_jpeg_to_png", lambda raw: b"PNGDATA")

    await m.show_preview(
        _WS(), {"sid": "s1"},
        backends.PreviewImage(data=base64.b64encode(b"x").decode()),
    )

    assert sent == []


@pytest.mark.asyncio
async def test_show_preview_gives_up_when_the_conversion_fails(
    sent, monkeypatch, tmp_path
):
    def boom(raw):
        raise RuntimeError("ffmpeg missing")

    monkeypatch.setattr(m, "PREVIEW_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_preview_base_url", lambda ws: "http://10.0.0.2:18792")
    monkeypatch.setattr(m, "_jpeg_to_png", boom)

    await m.show_preview(
        _WS(), {"sid": "s1"},
        backends.PreviewImage(data=base64.b64encode(b"x").decode()),
    )

    assert sent == []


@pytest.mark.asyncio
async def test_showing_a_preview_marks_the_turn(sent, preview_dir):
    state = {"sid": "s1"}

    await m.show_preview(
        _WS(), state, backends.PreviewImage(data=base64.b64encode(b"x").decode())
    )

    assert state["preview_shown"] is True
