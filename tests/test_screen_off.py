"""The ESP screen goes OFF after a spoken reply (user request 21.12.2026).

Brightness is the only screen control the firmware exposes, so "off" is
brightness 0. A question keeps the screen lit (dialogue mode), a statement
turns it off instead of leaving it on until the monitor dims it.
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
    }
    state.update(extra)
    return state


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
async def test_question_reply_keeps_the_screen_on(sent):
    await m._finalize_turn_followup(_WS(), _state(), "Как вас зовут?")
    assert ("self.screen.set_brightness", {"brightness": 100}) in sent
    assert all((args or {}).get("brightness") != 0 for _, args in sent)


@pytest.mark.asyncio
async def test_standby_turns_the_screen_off(sent):
    await m.reset_to_standby(_WS(), _state(status="LISTENING"))
    assert ("self.screen.set_brightness", {"brightness": 0}) in sent
