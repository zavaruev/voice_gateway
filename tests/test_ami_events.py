"""AMI listener: live SIP events for house announcements.

Why AMI: the NVR's SIP journal is written when a call ends, so announcing
from it is always late; DialBegin streams the moment a camera or the panel
starts calling. Pure parsing is tested offline, the session against a fake
AMI server on localhost.
"""

import asyncio

import pytest

import ami_events


def test_parse_block_reads_event_and_fields():
    ev = ami_events.parse_block(
        "Event: DialBegin\nChannel: PJSIP/198-000000ab\nCallerIDNum: 198\n"
        "DestChannel: PJSIP/301-000000cd"
    )
    assert ev.event == "DialBegin"
    assert ev.fields["Channel"] == "PJSIP/198-000000ab"
    assert ev.fields["CallerIDNum"] == "198"


def test_parse_block_without_an_event_is_none():
    assert ami_events.parse_block("Response: Success\nMessage: Authentication accepted") is None


ACCOUNTS = {
    "198": {"display_name": "entrance1", "kind": "camera"},
    "100": {"display_name": "balcony", "kind": "camera"},
    "301": {"display_name": "admin", "kind": "app"},
}


def test_dial_begin_from_a_camera_names_the_room():
    ev = ami_events.AmiEvent("DialBegin", {
        "Channel": "PJSIP/198-000000ab", "CallerIDNum": "198"})
    assert ami_events.room_of_event(ev, ACCOUNTS) == "entrance1"


def test_the_extension_falls_back_to_the_channel_name():
    ev = ami_events.AmiEvent("DialBegin", {
        "Channel": "PJSIP/100-000000ab", "CallerIDNum": ""})
    assert ami_events.room_of_event(ev, ACCOUNTS) == "balcony"


def test_a_dialed_camera_line_is_found_on_the_dest_side():
    """Captured live (23.12.2026): when the camera line is the DIALED side,
    the caller fields are DestCallerIDNum/DestChannel -- the old parser read
    only the caller side and announced an empty name."""
    ev = ami_events.AmiEvent("DialBegin", {
        "DestChannel": "PJSIP/100-00000001", "DestCallerIDNum": "100",
        "DestCallerIDName": "balcony", "DialString": "100"})
    assert ami_events.room_of_event(ev, ACCOUNTS) == "balcony"
    assert "100" in ami_events.extensions_of(ev)


def test_calls_between_apps_or_unknown_numbers_are_not_announced():
    app = ami_events.AmiEvent("DialBegin", {
        "Channel": "PJSIP/301-1", "CallerIDNum": "301"})
    assert ami_events.room_of_event(app, ACCOUNTS) is None
    unknown = ami_events.AmiEvent("DialBegin", {
        "Channel": "PJSIP/999-1", "CallerIDNum": "999"})
    assert ami_events.room_of_event(unknown, ACCOUNTS) is None
    hangup = ami_events.AmiEvent("Hangup", {"Channel": "PJSIP/198-1"})
    assert ami_events.room_of_event(hangup, ACCOUNTS) is None


@pytest.mark.asyncio
async def test_listener_logs_in_and_delivers_events():
    received = []
    logins = []

    async def handle(reader, writer):
        buffer = b""
        while b"\r\n\r\n" not in buffer:
            buffer += await reader.read(1024)
        logins.append(buffer.decode())
        writer.write(
            b"Response: Success\r\nMessage: Authentication accepted\r\n\r\n"
            b"Event: DialBegin\r\nChannel: PJSIP/198-1\r\nCallerIDNum: 198\r\n\r\n"
        )
        await writer.drain()
        await asyncio.sleep(0.2)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    async def on_event(ev):
        received.append(ev)
        listener.stop()

    listener = ami_events.AmiListener(
        f"127.0.0.1:{port}", "user", "secret", on_event, reconnect=0.05
    )
    task = asyncio.create_task(listener.run())
    try:
        await asyncio.wait_for(task, timeout=5)
    finally:
        server.close()
        await server.wait_closed()

    assert any("Action: Login" in login for login in logins)
    assert any("Username: user" in login for login in logins)
    assert received and received[0].event == "DialBegin"
