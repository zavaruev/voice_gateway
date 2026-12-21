"""NVR MCP client and deterministic spoken verdicts for L1.

The NVR at 192.168.22.102 serves a stateless Streamable-HTTP MCP endpoint at
POST /api/v1/mcp: plain JSON-RPC 2.0, authenticated with an NVR access key
(Bearer). This module is deliberately free of FastAPI imports so it can be
unit-tested offline against a stub `post`.

It answers two kinds of request:
  * where/when a known person was seen - face_appearances;
  * set, list and cancel watch tasks - watch_task_*.

Every failure becomes an honest Russian sentence: nothing here ever invents
an appearance or claims a watch it did not create.
"""

import logging
from datetime import datetime, timedelta
from functools import partial
from zoneinfo import ZoneInfo

import aiohttp

from config import NVR_API_KEY, NVR_MCP_URL

logger = logging.getLogger("nvr")

_TIMEOUT_S = 3.0
# archive_search runs a vector scan over the whole archive (measured ~6 s);
# the person/watch tools answer in well under a second.
_ARCHIVE_TIMEOUT_S = 15.0
_RPC_ID = 1
# face_appearances scans limit*20 stored face events and returns at most
# `limit` matches. 200 (the maximum) is the budget that actually reaches a
# person's older frames: with limit=6 the server reported zero appearances
# for Marina while limit=200 found eleven over the same period.
_SCAN_LIMIT = 200
_DAYS = 30

MSK = ZoneInfo("Europe/Moscow")

_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)

# NVR face names are Latin; the house speaks Russian.
_PERSON_RU = {"Alexander": "Саша", "Marina": "Марина", "Vladislava": "Влада"}
_CATALOG_RU = "Саша, Марина, Влада"

_CAMERA_RU = {
    "livingroom": "гостиная",
    "kitchen": "кухня",
    "entrance1": "прихожая",
    "entrance2": "вторая прихожая",
    "camera-corridor1": "коридор",
    "balcony": "балкон",
    "pantry": "кладовка",
}


class NvrToolError(Exception):
    """The tool answered with isError and a human-readable text."""


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {NVR_API_KEY}",
        "Accept": "application/json, text/event-stream",
    }


async def _default_post(url: str, payload: dict, timeout: float = _TIMEOUT_S) -> dict:
    """POST one JSON-RPC message and return the parsed JSON body."""
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        async with session.post(url, json=payload, headers=_headers()) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)


async def _rpc(method: str, params: dict, *, url=None, post=None,
               timeout: float = _TIMEOUT_S) -> dict:
    """One JSON-RPC call; raises on transport or protocol error."""
    payload = {"jsonrpc": "2.0", "id": _RPC_ID, "method": method, "params": params}
    sender = post or partial(_default_post, timeout=timeout)
    data = await sender(url or NVR_MCP_URL, payload)
    if not isinstance(data, dict):
        raise ValueError("NVR returned a non-object reply")
    if "error" in data:
        raise ValueError(str(data["error"]))
    result = data.get("result")
    if not isinstance(result, dict):
        raise ValueError("NVR returned no result")
    return result


def _text(result: dict) -> str:
    content = result.get("content")
    if content and isinstance(content, list):
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            return first["text"]
    return ""


async def _tool(name: str, arguments: dict, *, post=None,
                timeout: float = _TIMEOUT_S) -> dict:
    """Call one MCP tool; raises NvrToolError on an isError answer."""
    result = await _rpc("tools/call", {"name": name, "arguments": arguments},
                        post=post, timeout=timeout)
    if result.get("isError"):
        raise NvrToolError(_text(result) or "инструмент NVR вернул ошибку")
    return result.get("structuredContent") or {}


# --- tools -----------------------------------------------------------------

async def appearances(person: str, days: int = _DAYS, limit: int = _SCAN_LIMIT,
                      *, post=None) -> dict:
    return await _tool(
        "face_appearances",
        {"person": person, "days": days, "limit": limit},
        post=post,
    )


async def watch_create(person: str, title: str, source_text: str, *, post=None) -> dict:
    # Face criterion only: the user chose precision over coverage ("тишина без
    # ложных"). A `person` class task would notify about everyone.
    return await _tool(
        "watch_task_create",
        {"title": title, "source_text": source_text,
         "person_names": [person], "send_snapshot": True},
        post=post,
    )


async def watch_tasks(*, post=None) -> list[dict]:
    data = await _tool("watch_tasks_list", {}, post=post)
    tasks = data.get("tasks")
    return tasks if isinstance(tasks, list) else []


async def watch_delete(task_id: str, *, post=None) -> bool:
    await _tool("watch_task_delete", {"id": task_id}, post=post)
    return True


async def archive(query: str, limit: int = 5, *, post=None) -> dict:
    """Free-text search over the NVR archive (words and meaning)."""
    return await _tool(
        "archive_search", {"query": query, "limit": limit}, post=post,
        timeout=_ARCHIVE_TIMEOUT_S,
    )


# --- spoken pieces ---------------------------------------------------------

def _msk(ts) -> datetime | None:
    """Parse an RFC3339 stamp and convert it to MSK; None when unparseable."""
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return datetime.fromisoformat(ts).astimezone(MSK)
    except ValueError:
        return None


def time_phrase(ts, now: datetime) -> str:
    """«сегодня в 00:30», «вчера в 23:50», «30 ноября в 18:05» - always MSK."""
    t = _msk(ts)
    if t is None:
        return ""
    today = now.astimezone(MSK).date()
    clock = f"в {t:%H:%M}"
    if t.date() == today:
        return f"сегодня {clock}"
    if t.date() == today - timedelta(days=1):
        return f"вчера {clock}"
    return f"{t.day} {_MONTHS[t.month - 1]} {clock}"


def camera_ru(name) -> str:
    key = str(name or "").strip()
    return _CAMERA_RU.get(key, key or "неизвестная камера")


def person_ru(name) -> str:
    key = str(name or "").strip()
    return _PERSON_RU.get(key, key or "человек")


def visits(items: list[dict], gap_min: int = 20) -> list[list[dict]]:
    """Group appearances into visits, newest visit first.

    Items arrive newest-first from the tool. Inside each visit they are
    returned oldest-first, so the first element is when the visit began.
    """
    groups: list[list[dict]] = []
    prev: datetime | None = None
    for item in items:
        t = _msk(item.get("timestamp"))
        if t is None:
            continue
        if prev is not None and (prev - t) <= timedelta(minutes=gap_min):
            groups[-1].append(item)
        else:
            groups.append([item])
        prev = t
    for group in groups:
        group.reverse()
    return groups


def appearance_sentence(data: dict, now: datetime, person: str = "") -> str:
    """One answer to «где и когда был <человек>», newest visit only."""
    face = data.get("face") if isinstance(data.get("face"), dict) else {}
    name = person_ru(face.get("name") or person)
    items = data.get("items") or []
    groups = visits(items)
    # Items whose timestamps all fail to parse are a data problem, not a dead
    # NVR: say "not seen", never "NVR does not answer".
    if not groups:
        return f"{name}: в последние дни не видела."
    group = groups[0]
    last = group[-1]
    sentence = (
        f"{name}. Последнее появление: {time_phrase(last.get('timestamp'), now)}, "
        f"камера {camera_ru(last.get('camera_name'))}."
    )
    first = group[0]
    t_first, t_last = _msk(first.get("timestamp")), _msk(last.get("timestamp"))
    # A start clause only when it says something the last line did not: two
    # frames of one arrival are seconds apart and print the same minute.
    if (len(group) > 1 and t_first is not None and t_last is not None
            and (t_last - t_first).total_seconds() >= 60):
        sentence += (
            f" Визит начался {time_phrase(first.get('timestamp'), now)}, "
            f"камера {camera_ru(first.get('camera_name'))}."
        )
    return sentence


def _match_count(n: int) -> str:
    """Russian plural for the archive hit count."""
    if n % 10 == 1 and n % 100 != 11:
        word = "похожее событие"
    elif n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        word = "похожих события"
    else:
        word = "похожих событий"
    return f"{n} {word}"


def archive_sentence(data: dict, now: datetime, query: str = "") -> str:
    """One answer to «найди в архиве …»: the newest hit or an honest nothing.

    The NVR parser falls back to dictionary matching when its language model
    is down; it says so in diagnostics. Repeating that limit is the difference
    between "no such footage" and "I could not search by meaning now".
    """
    items = data.get("results") or []
    total = int(data.get("total") or len(items))
    phrase = query or str(data.get("query") or "")
    if not items:
        sentence = f"В архиве по запросу «{phrase}» ничего не нашла."
        reasons = (data.get("diagnostics") or {}).get("reasons") or []
        if "lang.model_down" in reasons:
            sentence += " Поиск по смыслу сейчас недоступен, искала по словам."
        return sentence
    first = items[0]
    where = camera_ru(first.get("camera_name"))
    when = time_phrase(first.get("timestamp"), now)
    count = _match_count(total)
    return (
        f"В архиве {count}. Самое свежее: {when}, камера {where}."
        if when else f"В архиве {count}. Самое свежее на камере {where}."
    )


def tasks_sentence(tasks: list[dict]) -> str:
    if not tasks:
        return "Наблюдений нет."
    parts = []
    for task in tasks[:4]:
        title = str(task.get("title") or "без названия")
        state = "активно" if task.get("active") else "выключено"
        count = int(task.get("triggered_count") or 0)
        parts.append(f"«{title}» ({state}, срабатывало {count})")
    return "Наблюдения: " + "; ".join(parts) + "."


def _watch_sentence(person: str, not_alone: bool) -> str:
    sentence = (
        f"Наблюдение поставлено: {person_ru(person)}. Смотрю все камеры; "
        "уведомление придёт, только если камера узнает лицо."
    )
    if not_alone:
        sentence += (
            " Отличить «не одна» я не могу: уведомление придёт о любом "
            "распознанном появлении."
        )
    return sentence


# --- entry point -----------------------------------------------------------

async def handle(call, *, post=None) -> str:
    """Entry point used by app._handle - always returns speakable text."""
    kind = getattr(call, "kind", "")
    person = getattr(call, "person", "") or ""
    try:
        if kind == "person":
            data = await appearances(person, post=post)
            return appearance_sentence(data, datetime.now(MSK), person=person)
        if kind == "watch":
            await watch_create(
                person,
                f"{person_ru(person)}: появление",
                f"предупреди меня, если появится {person_ru(person)}",
                post=post,
            )
            return _watch_sentence(person, bool(getattr(call, "not_alone", False)))
        if kind == "watch_list":
            return tasks_sentence(await watch_tasks(post=post))
        if kind == "archive":
            query = str(getattr(call, "query", "") or "")
            return archive_sentence(await archive(query, post=post),
                                    datetime.now(MSK), query=query)
        if kind == "watch_cancel":
            tasks = [t for t in await watch_tasks(post=post)
                     if person in (t.get("person_names") or [])]
            if not tasks:
                return f"Наблюдения нет: {person_ru(person)}."
            for task in tasks:
                await watch_delete(str(task.get("id")), post=post)
            return f"Наблюдение убрано: {person_ru(person)}."
    except NvrToolError as e:
        if "справочник" in str(e).lower():
            return f"Такого имени NVR не знает. В справочнике: {_CATALOG_RU}."
        logger.warning("nvr tool error: %s", e)
        return "NVR не отвечает."
    except Exception as e:  # transport, protocol or bad payload
        logger.warning("nvr call failed: %r", e)
        return "NVR не отвечает."
    logger.warning("nvr: unknown kind %r", kind)
    return "NVR не отвечает."
