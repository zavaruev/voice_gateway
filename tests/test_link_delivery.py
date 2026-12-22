"""Clip links go to the speaker's Telegram chat: the ESP cannot play video."""

import pytest

import backends
import main as m


class _Api:
    def __init__(self, sent):
        self.sent = sent

    async def send_message(self, chat_id, text, reply_to=None):
        self.sent.append((chat_id, text))
        return 1


class _Bot:
    def __init__(self, sent):
        self.api = _Api(sent)


@pytest.mark.asyncio
async def test_deliver_link_sends_to_the_speakers_chat(monkeypatch):
    sent = []
    monkeypatch.setattr(m, "_telegram_bot", _Bot(sent))
    monkeypatch.setattr(m, "TG_PERSON", {"111": "alexander"})
    item = backends.LinkItem(url="http://nvr/file.mp4?jwt=x", title="Запись с кухни")

    await m.deliver_link({"last_uid": "Alexander"}, item)

    assert sent and sent[0][0] == "111"
    assert "http://nvr/file.mp4?jwt=x" in sent[0][1]
    assert "Запись с кухни" in sent[0][1]


@pytest.mark.asyncio
async def test_deliver_link_without_a_chat_is_a_noop(monkeypatch):
    sent = []
    monkeypatch.setattr(m, "_telegram_bot", _Bot(sent))
    monkeypatch.setattr(m, "TG_PERSON", {})

    await m.deliver_link({"last_uid": "nobody"}, backends.LinkItem(url="http://x"))

    assert sent == []
