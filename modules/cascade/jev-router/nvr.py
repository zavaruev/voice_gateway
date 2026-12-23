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

import base64
import logging
from datetime import datetime, timedelta
from functools import partial
from urllib.parse import urlsplit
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
_PERSON_RU_LOWER = {k.lower(): v for k, v in _PERSON_RU.items()}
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
_CAMERA_PREP_RU = {
    "livingroom": "в гостиной",
    "kitchen": "на кухне",
    "entrance1": "в прихожей",
    "entrance2": "во второй прихожей",
    "camera-corridor1": "в коридоре",
    "balcony": "на балконе",
    "pantry": "в кладовке",
}
_CLASS_RU = {
    "person": "человек", "face": "лицо", "car": "машина",
    "dog": "собака", "cat": "кошка",
}
# Direction form for "Звоню ...": the room name in the accusative.
_CAMERA_TO_RU = {
    "livingroom": "в гостиную",
    "kitchen": "на кухню",
    "entrance1": "в прихожую",
    "entrance2": "во вторую прихожую",
    "camera-corridor1": "в коридор",
    "balcony": "на балкон",
    "pantry": "в кладовку",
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
    result = await _tool_result(name, arguments, post=post, timeout=timeout)
    return result.get("structuredContent") or {}


async def _tool_result(name: str, arguments: dict, *, post=None,
                       timeout: float = _TIMEOUT_S) -> dict:
    """Like _tool but the whole MCP result, image content included."""
    result = await _rpc("tools/call", {"name": name, "arguments": arguments},
                        post=post, timeout=timeout)
    if result.get("isError"):
        raise NvrToolError(_text(result) or "инструмент NVR вернул ошибку")
    return result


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


async def events(camera: str = "", day: str = "today", *, object_class: str = "",
                 now=None, post=None) -> dict:
    """Detection events for one room and day (events_list)."""
    now = now or datetime.now(MSK)
    day_date = now.date() - (
        timedelta(days=1) if day == "yesterday" else timedelta()
    )
    # from == to: the NVR reads a bare date as the WHOLE day inclusive, so a
    # "yesterday" range ending today would include today's events.
    arguments = {"page_size": 100, "from": day_date.isoformat(),
                 "to": day_date.isoformat()}
    if camera:
        arguments["camera"] = camera
    if object_class:
        arguments["object_class"] = object_class
    return await _tool("events_list", arguments, post=post,
                       timeout=_ARCHIVE_TIMEOUT_S)


async def who(camera: str = "", day: str = "today", *, post=None) -> dict:
    """Recognised faces of one day: who the NVR saw."""
    return await events(camera, day, object_class="face", post=post)


async def snapshot(camera: str, *, post=None) -> tuple[str, str, str]:
    """Latest camera frame as (base64 jpeg, mime, caption)."""
    result = await _tool_result(
        "camera_snapshot", {"camera": camera}, post=post,
        timeout=_ARCHIVE_TIMEOUT_S,
    )
    image, mime = "", "image/jpeg"
    for item in result.get("content") or []:
        if item.get("type") == "image" and item.get("data"):
            image = str(item["data"])
            mime = str(item.get("mimeType") or mime)
            break
    return image, mime, _text(result)


def _nvr_origin() -> str:
    """scheme://host:port of the NVR backend (snapshot URLs arrive as paths)."""
    parts = urlsplit(NVR_MCP_URL)
    return f"{parts.scheme}://{parts.netloc}" if parts.netloc else ""


async def _default_fetch(url: str) -> tuple[bytes, str]:
    """GET one NVR resource (a snapshot URL) with the NVR key."""
    timeout = aiohttp.ClientTimeout(total=_ARCHIVE_TIMEOUT_S)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url, headers=_headers()) as resp:
            resp.raise_for_status()
            return await resp.read(), resp.headers.get(
                "Content-Type", "image/jpeg")


async def _rest_get(path: str):
    """GET one NVR REST resource (the SIP lines are not MCP tools)."""
    timeout = aiohttp.ClientTimeout(total=_TIMEOUT_S)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(_nvr_origin() + path, headers=_headers()) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)


async def accounts(*, get=None) -> list[dict]:
    """The SIP lines: number <-> display_name <-> kind."""
    data = await (get or _rest_get)("/api/v1/sip/accounts")
    return data if isinstance(data, list) else []


async def person_snapshot(person: str, *, post=None, fetch=None) -> dict:
    """Newest face frame of a person, base64-encoded, with its appearance data."""
    data = await appearances(person, post=post)
    items = data.get("items") or []
    empty = {"image": "", "mime": "", "data": data}
    if not items:
        return empty
    newest = max(items, key=lambda item: str(item.get("timestamp") or ""))
    url = str(newest.get("snapshot_url") or "")
    if url.startswith("/"):
        url = _nvr_origin() + url
    if not url:
        return empty
    try:
        image, mime = await (fetch or _default_fetch)(url)
    except Exception as e:
        # A failed frame fetch must not hide a real appearance. Only the
        # error class and status are logged: aiohttp's message carries the
        # request headers, Authorization included.
        logger.warning(
            "nvr snapshot fetch failed: %s %s",
            type(e).__name__, getattr(e, "status", ""),
        )
        return empty
    return {"image": base64.b64encode(image).decode(), "mime": mime, "data": data}


async def clip(camera: str, *, post=None) -> dict:
    """Last recording of a camera: metadata plus a signed mp4 link."""
    return await _tool("camera_clip", {"camera": camera}, post=post,
                       timeout=_ARCHIVE_TIMEOUT_S)


def clip_sentence(data: dict, now: datetime) -> str:
    camera = str(data.get("camera") or "")
    start = time_phrase(data.get("start"), now)
    trigger = str(data.get("trigger") or "")
    seconds = int(data.get("duration_s") or 0)
    length = ""
    if 0 < seconds < 3600:
        length = f", {max(1, seconds // 60)} мин"
    when = f": {start}" if start else ""
    trig_name = _CLASS_RU.get(trigger, trigger)
    trig = f", событие {trig_name}" if trigger else ""
    return f"Последняя запись с камеры {camera_ru(camera)}{length}{when}{trig}."


async def handle_image(call, *, post=None, fetch=None, rest_get=None,
                       from_room: str = "") -> dict:
    """Rich NVR answer for the screen: {"sentence", "image", "mime"}.

    Every other kind keeps the plain handle() sentence and no image, so the
    caller has one shape to branch on.
    """
    kind = getattr(call, "kind", "")
    if kind == "person_show":
        person = str(getattr(call, "person", "") or "")
        try:
            shot = await person_snapshot(person, post=post, fetch=fetch)
        except NvrToolError as e:
            logger.warning("nvr person snapshot tool error: %s", e)
            return {"sentence": "NVR не отвечает.", "image": "", "mime": ""}
        except Exception as e:
            logger.warning("nvr person snapshot failed: %r", e)
            return {"sentence": "NVR не отвечает.", "image": "", "mime": ""}
        return {
            "sentence": appearance_sentence(
                shot["data"], datetime.now(MSK), person=person),
            "image": shot["image"],
            "mime": shot["mime"],
        }
    if kind == "clip":
        camera = str(getattr(call, "camera", "") or "")
        try:
            data = await clip(camera, post=post)
        except Exception as e:
            logger.warning("nvr clip failed: %s", type(e).__name__)
            return {"sentence": "NVR не отвечает.", "image": "", "mime": ""}
        return {
            "sentence": clip_sentence(data, datetime.now(MSK)),
            "image": "",
            "mime": "",
            "link": str(data.get("url") or ""),
            "link_title": f"Запись с камеры {camera_ru(camera)}",
        }
    if kind == "answer":
        room = str(from_room or "")
        try:
            lines = await accounts(get=rest_get)
        except Exception as e:
            logger.warning("nvr sip accounts failed: %s", type(e).__name__)
            return {"sentence": "NVR не отвечает.", "image": "", "mime": "",
                    "call_action": {}}
        number = {
            str(a.get("display_name") or "").lower(): str(a.get("number") or "")
            for a in lines
            if str(a.get("kind") or "") == "camera"
        }.get(room.lower(), "")
        if not number:
            return {
                "sentence": f"Не нашла SIP-линию для комнаты {room or 'этой'}.",
                "image": "", "mime": "", "call_action": {},
            }
        return {
            "sentence": "Беру трубку.",
            "image": "", "mime": "",
            "call_action": {"action": "answer", "ext": number, "room": room},
        }
    if kind == "call":
        target = str(getattr(call, "camera", "") or "")
        where = _CAMERA_TO_RU.get(target) or f"на {camera_ru(target)}"
        try:
            lines = await accounts(get=rest_get)
        except Exception as e:
            logger.warning("nvr sip accounts failed: %s", type(e).__name__)
            return {"sentence": "NVR не отвечает.", "image": "", "mime": "",
                    "call": {}}
        by_name = {
            str(a.get("display_name") or "").lower(): str(a.get("number") or "")
            for a in lines
            if str(a.get("kind") or "") != "softphone"
        }
        from_ext = by_name.get(str(from_room).lower(), "")
        to_ext = by_name.get(target.lower(), "")
        if not from_ext or not to_ext:
            return {
                "sentence": (
                    f"Не нашла SIP-линию для звонка: {where} или комната на "
                    "другом конце не подключена."
                ),
                "image": "", "mime": "", "call": {},
            }
        return {
            "sentence": f"Звоню {where}.",
            "image": "", "mime": "",
            "call": {"from_ext": from_ext, "to_ext": to_ext,
                     "from_room": from_room, "to_room": target},
        }
    if kind == "archive":
        query = str(getattr(call, "query", "") or "")
        data = await archive(query, post=post)
        sentence = archive_sentence(data, datetime.now(MSK), query=query)
        image, mime = "", ""
        items = data.get("results") or []
        event_id = str((items[0] or {}).get("event_id") or "") if items else ""
        if event_id:
            url = f"{_nvr_origin()}/api/v1/events/{event_id}/snapshot"
            try:
                raw, mime = await (fetch or _default_fetch)(url)
                image = base64.b64encode(raw).decode()
            except Exception as e:
                logger.warning(
                    "nvr archive snapshot failed: %s %s",
                    type(e).__name__, getattr(e, "status", ""),
                )
        return {"sentence": sentence, "image": image, "mime": mime}
    if kind != "snapshot":
        return {"sentence": await handle(call, post=post), "image": "", "mime": ""}
    camera = str(getattr(call, "camera", "") or "")
    try:
        image, mime, caption = await snapshot(camera, post=post)
    except NvrToolError as e:
        logger.warning("nvr snapshot tool error: %s", e)
        return {"sentence": "NVR не отвечает.", "image": "", "mime": ""}
    except Exception as e:
        logger.warning("nvr snapshot failed: %r", e)
        return {"sentence": "NVR не отвечает.", "image": "", "mime": ""}
    if not image:
        return {"sentence": "NVR не отдал кадр.", "image": "", "mime": ""}
    return {
        "sentence": f"Снимок с камеры {camera_ru(camera)}.",
        "image": image,
        "mime": mime,
    }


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
    return (
        _PERSON_RU.get(key)
        or _PERSON_RU_LOWER.get(key.lower())
        or key
        or "человек"
    )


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


def _plural(n: int, one: str, few: str, many: str) -> str:
    """Russian plural form for a count."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def _match_count(n: int) -> str:
    """Russian plural for the archive hit count."""
    return f"{n} {_plural(n, 'похожее событие', 'похожих события', 'похожих событий')}"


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


def events_sentence(data: dict, now: datetime, camera: str = "",
                    day: str = "today") -> str:
    """One answer to «что было в <комнате> [вчера]»: count, mix, last event."""
    where = (
        _CAMERA_PREP_RU.get(camera)
        or (f"на камере {camera_ru(camera)}" if camera else "дома")
    )
    when = "вчера" if day == "yesterday" else "сегодня"
    total = int(data.get("total") or 0)
    items = data.get("events") or []
    if not total:
        return f"{where.capitalize()} {when} событий не было."
    classes: dict[str, int] = {}
    for item in items:
        name = _CLASS_RU.get(str(item.get("object_class") or ""),
                             str(item.get("object_class") or ""))
        if name:
            classes[name] = classes.get(name, 0) + 1
    top = sorted(classes.items(), key=lambda kv: -kv[1])[:2]
    sentence = (
        f"{where.capitalize()} {when} {total} "
        f"{_plural(total, 'событие', 'события', 'событий')}."
    )
    if top:
        sentence += " Чаще всего: " + ", ".join(f"{k} {v}" for k, v in top) + "."
    last = None
    for item in items:
        stamp = _msk(item.get("timestamp"))
        if stamp is not None and (last is None or stamp > last[0]):
            last = (stamp, item)
    if last is not None:
        item = last[1]
        kind = _CLASS_RU.get(str(item.get("object_class") or ""),
                             str(item.get("object_class") or "объект"))
        name = str(item.get("matched_name") or "").strip()
        sentence += (
            f" Последнее: {time_phrase(item.get('timestamp'), now)}, "
            f"{kind} {name}.".replace(" .", ".")
        )
    return sentence


def who_sentence(data: dict, now: datetime, camera: str = "",
                 day: str = "today") -> str:
    """One answer to «кто был дома»: recognised faces, newest day."""
    counts: dict[str, int] = {}
    for item in data.get("events") or []:
        name = str(item.get("matched_name") or "").strip()
        if name:
            counts[name] = counts.get(name, 0) + 1
    when = "Вчера" if day == "yesterday" else "Сегодня"
    if not counts:
        return f"{when} никого знакомого не видела."
    parts = []
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        ru = person_ru(name)
        parts.append(ru if n == 1 else f"{ru} {n} {_plural(n, 'раз', 'раза', 'раз')}")
    return f"{when} видела: " + ", ".join(parts) + "."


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
        if kind == "events":
            camera = str(getattr(call, "camera", "") or "")
            day = str(getattr(call, "day", "today") or "today")
            return events_sentence(await events(camera, day, post=post),
                                   datetime.now(MSK), camera=camera, day=day)
        if kind == "who":
            camera = str(getattr(call, "camera", "") or "")
            day = str(getattr(call, "day", "today") or "today")
            return who_sentence(await who(camera, day, post=post),
                                datetime.now(MSK), camera=camera, day=day)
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
