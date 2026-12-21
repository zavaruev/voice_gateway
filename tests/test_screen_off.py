"""The ESP screen goes OFF after a spoken reply (user request 21.12.2026).

New firmware exposes self.screen.set_power_save, which switches the LCD panel
and its backlight off. Older firmware only has set_brightness, where 0 means
off and 100 on. Both paths are covered here: a question keeps the screen lit
(dialogue mode), a statement turns it off instead of leaving it on until the
monitor dims it.
"""

import pytest

import main as m


class _Vad:
    def reset(self):
        pass


class _WS:
    async def send_json(self, msg):
        pass


def _state(**extra):
    state = {
        "sid": "s1", "status": "SPEAKING", "frames": [], "silence": 0,
        "has_speech": False, "tts_cooldown_until": 0.0,
        "_wake_audio_received": True, "last_ai_had_question": False,
        "last_activity": 0.0, "watchdog": None, "vad": _Vad(),
        # Baseline: the old firmware catalogue (brightness only). Power-save
        # and "catalogue not received yet" (None) are explicit in the tests.
        "available_tools": [{"name": "self.screen.set_brightness"}],
    }
    state.update(extra)
    return state


def _with_power_save(**extra):
    return _state(
        available_tools=[{"name": "self.screen.set_power_save"}], **extra
    )


@pytest.fixture
def sent(monkeypatch):
    calls = []

    async def fake_send(ws, sid, tool, args=None, req_id=None):
        calls.append((tool, args))

    monkeypatch.setattr(m, "send_mcp_cmd", fake_send)
    return calls


@pytest.mark.asyncio
async def test_statement_reply_turns_the_screen_off(sent):
    await m._finalize_turn_followup(_WS(), _state(), "Сейчас двенадцать часов.")
    assert ("self.screen.set_brightness", {"brightness": 0}) in sent


@pytest.mark.asyncio
async def test_statement_reply_prefers_power_save(sent):
    await m._finalize_turn_followup(
        _WS(), _with_power_save(), "Сейчас двенадцать часов."
    )
    assert ("self.screen.set_power_save", {"on": True}) in sent
    assert all(tool != "self.screen.set_brightness" for tool, _ in sent)


@pytest.mark.asyncio
async def test_question_reply_keeps_the_screen_on(sent):
    await m._finalize_turn_followup(_WS(), _state(), "Как вас зовут?")
    assert ("self.screen.set_brightness", {"brightness": 100}) in sent
    assert all((args or {}).get("brightness") != 0 for _, args in sent)


@pytest.mark.asyncio
async def test_question_reply_lifts_power_save(sent):
    await m._finalize_turn_followup(_WS(), _with_power_save(), "Как вас зовут?")
    assert ("self.screen.set_power_save", {"on": False}) in sent
    assert ("self.screen.set_brightness", {"brightness": 100}) in sent


@pytest.mark.asyncio
async def test_standby_turns_the_screen_off(sent):
    await m.reset_to_standby(_WS(), _state(status="LISTENING"))
    assert ("self.screen.set_brightness", {"brightness": 0}) in sent


@pytest.mark.asyncio
async def test_standby_uses_power_save_when_supported(sent):
    await m.reset_to_standby(_WS(), _with_power_save(status="LISTENING"))
    assert ("self.screen.set_power_save", {"on": True}) in sent


@pytest.mark.asyncio
async def test_wake_lifts_power_save(sent):
    ctx = m.WSContext(
        d={"type": "listen", "state": "start"},
        state=_with_power_save(status="IDLE", tts_cooldown_until=0.0),
        device_ws=_WS(),
        session_id="s1",
        dec=None,
        nano_session=None,
        nano_listener_task=None,
    )
    await m.handle_ws_text_message(ctx)
    assert ("self.screen.set_power_save", {"on": False}) in sent


@pytest.mark.asyncio
async def test_set_screen_power_falls_back_on_old_firmware(sent):
    state = _state(available_tools=[{"name": "self.screen.set_brightness"}])
    await m.set_screen_power(_WS(), state, False)
    assert ("self.screen.set_brightness", {"brightness": 0}) in sent
    assert all(tool != "self.screen.set_power_save" for tool, _ in sent)


@pytest.mark.asyncio
async def test_unknown_tool_list_still_attempts_power_save(sent):
    """tools/list lands asynchronously after hello; the first wake can beat
    it. Sending only brightness left the panel off (21.12.2026: the cat
    appeared only after a manual power_save false)."""
    await m.set_screen_power(_WS(), _state(available_tools=None), True)
    assert ("self.screen.set_power_save", {"on": False}) in sent
    assert ("self.screen.set_brightness", {"brightness": 100}) in sent


@pytest.mark.asyncio
async def test_standby_tells_the_device_to_stop_listening():
    """Realtime firmware keeps the mic open after a turn; the server-side
    listen stop is what returns it to Idle (21.12.2026)."""
    sent = []

    class WS:
        async def send_json(self, msg):
            sent.append(msg)

    await m.reset_to_standby(WS(), _state(status="LISTENING"))

    assert {"session_id": "s1", "type": "listen", "state": "stop"} in sent


@pytest.mark.asyncio
async def test_a_shown_picture_keeps_the_screen_on(sent):
    """The image is the answer: the statement path would turn the screen off
    right after showing it (21.12.2026: black screen instead of the snapshot)."""
    state = _with_power_save(preview_shown=True)

    await m._finalize_turn_followup(_WS(), state, "Снимок с камеры кухня.")

    assert ("self.screen.set_power_save", {"on": False}) in sent
    assert all(
        args.get("on") is not True
        for tool, args in sent
        if tool == "self.screen.set_power_save"
    )
    assert "preview_shown" not in state
