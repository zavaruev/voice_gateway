"""Voice-triggered SIP call: originate both lines, bridge them, hang up.

ARI control only -- the two cameras talk to each other inside Asterisk, the
gateway does not touch the media (proven live 23.12.2026).
"""

import asyncio
import time

import pytest

import backends
import main as m


class _FakeAri:
    def __init__(self):
        self.calls = []

    async def originate(self, endpoint):
        self.calls.append(("originate", endpoint))
        return "ch-" + endpoint.split("/")[-1]

    async def create_bridge(self):
        self.calls.append(("bridge",))
        return "b1"

    async def add_to_bridge(self, bridge_id, channel_id):
        self.calls.append(("add", bridge_id, channel_id))

    async def delete_channel(self, channel_id):
        self.calls.append(("del", channel_id))


@pytest.mark.asyncio
async def test_place_sip_call_bridges_both_lines_then_hangs_up(monkeypatch):
    fake = _FakeAri()
    monkeypatch.setattr(m, "_ari_client", fake)
    item = backends.CallRequest(
        from_ext="102", to_ext="100", from_room="kitchen",
        to_room="balcony", duration_s=0,
    )

    await m.place_sip_call(item)

    kinds = [c[0] for c in fake.calls]
    assert kinds == ["originate", "originate", "bridge", "add", "add", "del", "del"]
    assert fake.calls[0][1] == "PJSIP/102"
    assert fake.calls[1][1] == "PJSIP/100"
    # One channel per add request (the live lesson).
    assert [c[2] for c in fake.calls if c[0] == "add"] == ["ch-102", "ch-100"]


@pytest.mark.asyncio
async def test_place_sip_call_without_ari_only_logs(monkeypatch):
    monkeypatch.setattr(m, "_ari_client", None)
    await m.place_sip_call(backends.CallRequest(from_ext="102", to_ext="100"))


@pytest.mark.asyncio
async def test_our_own_call_is_not_announced_as_incoming(monkeypatch):
    """Placing a call from voice must not also ring out «Звонок: …» in the
    rooms -- the AMI DialBegin of our own legs is not a visitor."""
    import ami_events

    announced = []

    async def fake_announce(name):
        announced.append(name)

    class FakeAri:
        async def originate(self, endpoint):
            return "ch"

        async def create_bridge(self):
            return "b1"

        async def add_to_bridge(self, bridge_id, channel_id):
            pass

        async def delete_channel(self, channel_id):
            pass

    monkeypatch.setattr(m, "_ari_client", FakeAri())
    monkeypatch.setattr(m, "announce_sip_call", fake_announce)
    monkeypatch.setattr(m, "_self_call_exts", {})

    await m.place_sip_call(
        backends.CallRequest(from_ext="102", to_ext="100", duration_s=0))

    ev = ami_events.AmiEvent(
        "DialBegin", {"DestCallerIDNum": "100", "DestCallerIDName": "balcony"})
    await m.on_ami_event(ev)
    assert announced == []

    # After the window the same event is a real incoming call again.
    m._self_call_exts["100"] = 0
    await m.on_ami_event(ev)
    assert announced == ["balcony"]


class _AnswerAri:
    def __init__(self):
        self.channels = [
            {"id": "ring-1", "name": "PJSIP/102-0001", "state": "Ring"},
            {"id": "up-1", "name": "PJSIP/102-0002", "state": "Up"},
            {"id": "ring-other", "name": "PJSIP/100-0003", "state": "Ring"},
        ]
        self.answered = []

    async def list_channels(self):
        return self.channels

    async def answer(self, channel_id):
        self.answered.append(channel_id)


@pytest.mark.asyncio
async def test_answer_picks_only_the_rooms_ringing_line(monkeypatch):
    fake = _AnswerAri()
    monkeypatch.setattr(m, "_ari_client", fake)

    await m.answer_call(backends.CallAction(action="answer", ext="102",
                                            room="kitchen"))

    assert fake.answered == ["ring-1"]


def test_rtp_frames_are_20ms_and_sequential():
    """640 bytes per 20 ms at 16 kHz s16le, seq and timestamp advancing,
    the last frame zero-padded (Asterisk expects whole frames)."""
    frames = list(m.call_rtp_frames(b"\x01\x02" * 480, seq=5, ts=100, ssrc=7))
    assert len(frames) == 2
    assert int.from_bytes(frames[0][2:4], "big") == 5
    assert int.from_bytes(frames[1][2:4], "big") == 6
    assert int.from_bytes(frames[0][4:8], "big") == 100
    assert int.from_bytes(frames[1][4:8], "big") == 420
    assert len(frames[0]) == 12 + 640
    assert len(frames[1]) == 12 + 640


@pytest.mark.asyncio
async def test_our_own_leg_is_not_answered_as_dobby(monkeypatch):
    started = []

    async def fake_call(channel_id, name):
        started.append(name)

    monkeypatch.setattr(m, "handle_dobby_call", fake_call)
    monkeypatch.setattr(m, "_self_call_exts", {"102": time.time() + 60})

    await m.on_ari_event({"type": "StasisStart",
                          "channel": {"id": "c1", "name": "PJSIP/102-0001"}})
    await m.on_ari_event({"type": "StasisStart",
                          "channel": {"id": "c2", "name": "PJSIP/198-0002"}})
    await asyncio.sleep(0)

    assert started == ["PJSIP/198-0002"]
