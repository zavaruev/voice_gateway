"""NVR MCP (http://192.168.22.102:8080/api/v1/mcp) - deterministic L1 answers.

Pure tests: a stub `post` stands in for the MCP endpoint, so no NVR and no
network are needed. The router's service dir is put on sys.path exactly like
test_scale.py does.
"""

import asyncio
import importlib.util
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo


_ROUTER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "jev-router")
)
sys.path.insert(0, _ROUTER)

import nvr  # noqa: E402

MSK = ZoneInfo("Europe/Moscow")


class _StubPost:
    """Queue of JSON-RPC replies; records every (url, payload) pair."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, url, payload):
        self.calls.append((url, payload))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _structured(obj, is_error=False, text="ok"):
    return {"jsonrpc": "2.0", "id": 1, "result": {
        "content": [{"type": "text", "text": text}],
        "structuredContent": obj, "isError": is_error}}


def _now():
    return datetime(2026, 12, 8, 10, 0, tzinfo=MSK)


def _call(kind, person="", not_alone=False, query="", camera="", day="today"):
    # NvrCall belongs to the resolver (Task 3); a plain namespace keeps this
    # module's tests independent of it - handle() only reads the fields.
    return SimpleNamespace(kind=kind, person=person, not_alone=not_alone,
                           query=query, camera=camera, day=day)


# --- MCP client ------------------------------------------------------------

def test_requests_carry_the_nvr_key(monkeypatch):
    monkeypatch.setattr(nvr, "NVR_API_KEY", "nvr_test")
    assert nvr._headers()["Authorization"] == "Bearer nvr_test"


def test_appearances_uses_the_maximum_scan_limit():
    # The server scans limit*20 face events: a small limit silently reports
    # "never seen" for a person who is right there in the newest few hundred.
    stub = _StubPost(_structured({"items": [], "total": 0}))
    asyncio.run(nvr.appearances("Marina", post=stub))
    args = stub.calls[0][1]["params"]["arguments"]
    assert stub.calls[0][1]["method"] == "tools/call"
    assert stub.calls[0][1]["params"]["name"] == "face_appearances"
    assert args["person"] == "Marina" and args["limit"] == 200


def test_unreachable_nvr_speaks_a_refusal():
    stub = _StubPost(OSError("connection refused"))
    assert asyncio.run(nvr.handle(_call("person", "Marina"), post=stub)) == (
        "NVR не отвечает."
    )


def test_a_tool_error_is_spoken_not_swallowed():
    stub = _StubPost(_structured({}, is_error=True,
                                 text="человека «Марина» нет в справочнике лиц"))
    assert asyncio.run(nvr.handle(_call("person", "Marina"), post=stub)) == (
        "Такого имени NVR не знает. В справочнике: Саша, Марина, Влада."
    )


# --- visits and spoken time ------------------------------------------------

def test_visits_group_by_twenty_minute_gap():
    items = [{"timestamp": "2026-12-08T10:00:00+03:00"},
             {"timestamp": "2026-12-08T09:50:00+03:00"},
             {"timestamp": "2026-12-08T09:00:00+03:00"}]  # sorted desc, as the tool returns
    visits = nvr.visits(items)
    assert len(visits) == 2
    assert len(visits[0]) == 2


def test_time_phrase_is_msk_and_crosses_midnight():
    now = _now()
    assert nvr.time_phrase("2026-12-08T00:30:00+03:00", now) == "сегодня в 00:30"
    assert nvr.time_phrase("2026-12-07T23:50:00+03:00", now) == "вчера в 23:50"
    assert nvr.time_phrase("2026-11-30T18:05:00+03:00", now) == "30 ноября в 18:05"


def test_a_utc_stamp_is_shown_in_msk():
    # The NVR runs in Europe/Moscow, but the router container runs UTC: the
    # conversion must not rely on the process timezone.
    assert nvr.time_phrase("2026-12-07T21:30:00+00:00", _now()) == (
        "сегодня в 00:30"
    )


# --- spoken sentences -----------------------------------------------------

def test_camera_names_are_russian():
    assert nvr.camera_ru("livingroom") == "гостиная"
    assert nvr.camera_ru("entrance1") == "прихожая"
    assert nvr.camera_ru("unknown-cam") == "unknown-cam"


def test_appearance_sentence_reports_where_and_when():
    data = {"items": [
        {"timestamp": "2026-12-07T22:06:55+03:00", "camera_name": "livingroom"},
        {"timestamp": "2026-12-07T21:01:12+03:00", "camera_name": "kitchen"},
    ], "total": 2}
    s = nvr.appearance_sentence(data, _now())
    # The newest appearance is the answer; the older visit does not fit.
    assert "вчера в 22:06" in s and "гостиная" in s and "21:01" not in s


def test_a_multi_frame_visit_names_its_start():
    data = {"items": [
        {"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "entrance1"},
        {"timestamp": "2026-12-08T09:30:00+03:00", "camera_name": "kitchen"},
    ], "total": 2}
    s = nvr.appearance_sentence(data, _now())
    assert "сегодня в 09:40" in s and "прихожая" in s
    assert "начался сегодня в 09:30" in s


def test_a_visit_shorter_than_a_minute_adds_no_start_clause():
    # Two frames of one arrival, seconds apart: the start sentence would
    # repeat the same minute and camera and say nothing.
    data = {"items": [
        {"timestamp": "2026-12-08T09:40:30+03:00", "camera_name": "entrance1"},
        {"timestamp": "2026-12-08T09:40:12+03:00", "camera_name": "entrance1"},
    ], "total": 2}
    s = nvr.appearance_sentence(data, _now())
    assert "начался" not in s


def test_no_appearances_is_said_honestly():
    # The scan budget covers a finite window; claiming a whole month when it
    # may not have been scanned would be an invented fact.
    s = nvr.appearance_sentence({"face": {"name": "Marina"}, "items": [], "total": 0}, _now())
    assert "месяц" not in s
    assert "не видела" in s


def test_unparseable_timestamps_are_not_an_outage():
    # Items exist but no stamp parses: that is a data problem, not a dead NVR.
    data = {"face": {"name": "Marina"},
            "items": [{"timestamp": "garbage", "camera_name": "kitchen"}],
            "total": 1}
    assert nvr.appearance_sentence(data, _now()) == "Марина: в последние дни не видела."


def test_the_person_is_named_even_without_a_face_envelope():
    data = {"items": [{"timestamp": "2026-12-08T09:40:00+03:00",
                       "camera_name": "entrance1"}]}
    s = nvr.appearance_sentence(data, _now(), person="Marina")
    assert s.startswith("Марина.")


# --- watch tasks ----------------------------------------------------------

def test_watch_body_is_face_only_with_snapshot():
    # "тишина без ложных": the face criterion alone. Adding object_classes
    # ["person"] would AND with it and stay face-only anyway, but a person-only
    # task would notify on everyone - the user chose precision.
    stub = _StubPost(_structured({"id": "t1", "title": "Марина пришла"}))
    asyncio.run(nvr.watch_create(
        "Marina", "Марина пришла", "предупреди если марина пришла", post=stub))
    args = stub.calls[0][1]["params"]["arguments"]
    assert args["person_names"] == ["Marina"]
    assert "object_classes" not in args
    assert args["send_snapshot"] is True
    assert args["title"] == "Марина пришла"


def test_watch_reply_does_not_claim_not_alone_detection():
    sentence = asyncio.run(nvr.handle(
        _call("watch", "Marina", not_alone=True),
        post=_StubPost(_structured({"id": "t1"}))))
    assert "не одна" in sentence.lower()


def test_watch_reply_names_the_face_only_and_all_cameras_limits():
    # The watch matches a RECOGNISED face on every camera: an unrecognised
    # arrival is silent, and the user must hear that before trusting it.
    sentence = asyncio.run(nvr.handle(
        _call("watch", "Marina"), post=_StubPost(_structured({"id": "t1"}))))
    assert "все камеры" in sentence
    assert "лицо" in sentence


def test_failed_watch_create_is_not_reported_as_created():
    stub = _StubPost(OSError("connection refused"))
    assert asyncio.run(nvr.handle(_call("watch", "Marina"), post=stub)) == (
        "NVR не отвечает."
    )


def test_tasks_sentence_lists_watches():
    tasks = [
        {"title": "Марина пришла", "active": True, "triggered_count": 3},
        {"title": "Саша дома", "active": False, "triggered_count": 0},
    ]
    s = nvr.tasks_sentence(tasks)
    assert "Марина пришла" in s and "3" in s and "Саша дома" in s
    assert nvr.tasks_sentence([]) == "Наблюдений нет."


def test_cancel_without_a_matching_watch_is_honest():
    stub = _StubPost(_structured({"tasks": []}))
    assert asyncio.run(nvr.handle(_call("watch_cancel", "Marina"), post=stub)) == (
        "Наблюдения нет: Марина."
    )


# --- resolver intents ------------------------------------------------------

import resolver  # noqa: E402


def test_person_questions_resolve():
    assert resolver.resolve_nvr("где Саша").kind == "person"
    assert resolver.resolve_nvr("где саша и во сколько он пришел").person == "Alexander"
    assert resolver.resolve_nvr("когда приходила Марина?").person == "Marina"
    assert resolver.resolve_nvr("во сколько пришла Влада").person == "Vladislava"


def test_russian_names_map_to_the_latin_catalog():
    # The NVR catalog is Latin: «Марина» reaches the tool as Marina.
    assert resolver.resolve_nvr("где Марина").person == "Marina"
    assert resolver.resolve_nvr("где Влада").person == "Vladislava"
    assert resolver.resolve_nvr("где Александр").person == "Alexander"


def test_device_questions_are_not_person_questions():
    assert resolver.resolve_nvr("где свет в гостиной") is None
    assert resolver.resolve_nvr("сколько весит") is None
    assert resolver.resolve_nvr("включи свет") is None


def test_watch_phrases_resolve_before_person_questions():
    c = resolver.resolve_nvr("предупреди меня если марина пришла не одна")
    assert c.kind == "watch" and c.person == "Marina" and c.not_alone
    assert resolver.resolve_nvr("сообщи когда саша придёт").kind == "watch"
    assert resolver.resolve_nvr("поставь наблюдение за владой").kind == "watch"


def test_watch_list_and_cancel():
    assert resolver.resolve_nvr("какие наблюдения стоят").kind == "watch_list"
    assert resolver.resolve_nvr("убери наблюдение за мариной").kind == "watch_cancel"


def test_a_past_tense_ask_is_a_question_not_a_watch():
    # «скажи когда марина пришла» asks about the past - it must answer, not
    # silently create a durable subscription.
    c = resolver.resolve_nvr("скажи когда марина пришла")
    assert c is not None and c.kind == "person"
    assert resolver.resolve_nvr("сообщи мне когда придет марина").kind == "watch"


def test_watch_without_a_known_person_is_not_captured():
    assert resolver.resolve_nvr("предупреди меня если кто-то пришёл") is None


# --- routing integration ---------------------------------------------------

def _router_app():
    # Own module name: test_scale.py already loads app.py as
    # jev_router_scale_app, and a second instance under the same name
    # would replace their module object.
    spec = importlib.util.spec_from_file_location(
        "jev_router_nvr_app", os.path.join(_ROUTER, "app.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_nvr_phrases_are_intercepted_before_the_classifier(monkeypatch):
    app = _router_app()

    def _must_not_run(*args, **kwargs):
        raise AssertionError("classifier must not run for an NVR phrase")

    monkeypatch.setattr(app.classifier, "classify", _must_not_run)

    async def _handle_stub(call, **kwargs):
        return {"sentence": "Саша. Последнее появление: сегодня в 00:30, камера прихожая.",
                "image": "", "mime": ""}

    monkeypatch.setattr(app.nvr, "handle_image", _handle_stub)

    async def _drive():
        gen = app._handle(app.RouteRequest(
            text="где саша", session_id="probe", stream_name="kitchen"
        ))
        first = await gen.__anext__()
        second = await gen.__anext__()
        await gen.aclose()
        return json.loads(first.removeprefix("data: ")), json.loads(
            second.removeprefix("data: ")
        )

    route, sentence = asyncio.run(_drive())
    assert route["type"] == "route"
    assert route["route"] == "nvr"
    assert route["reason"] == "nvr_person"
    assert route["confidence"] == 1.0
    assert sentence["type"] == "sentence"
    assert sentence["text"].startswith("Саша.")


# --- archive search --------------------------------------------------------

def test_archive_phrases_resolve_with_the_free_text_query():
    c = resolver.resolve_nvr("найди в архиве чёрную машину у калитки")
    assert c is not None and c.kind == "archive"
    assert c.query == "чёрную машину у калитки"
    assert resolver.resolve_nvr("поищи в архиве марину").kind == "archive"


def test_archive_without_a_query_is_not_captured():
    # «в архиве» alone carries nothing to search for: leave it to L2.
    assert resolver.resolve_nvr("найди в архиве") is None


def test_archive_search_sends_the_query_and_a_small_limit():
    stub = _StubPost(_structured({"results": [], "total": 0}))
    asyncio.run(nvr.handle(_call("archive", query="машина"), post=stub))
    method = stub.calls[0][1]
    assert method["params"]["name"] == "archive_search"
    assert method["params"]["arguments"]["query"] == "машина"
    assert method["params"]["arguments"]["limit"] <= 10


def test_archive_sentence_names_the_newest_hit():
    data = {"total": 232, "results": [
        {"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "entrance1",
         "object_class": "person"},
        {"timestamp": "2026-12-08T08:00:00+03:00", "camera_name": "kitchen",
         "object_class": "person"},
    ]}
    s = nvr.archive_sentence(data, _now(), query="человек")
    assert "232" in s and "сегодня в 09:40" in s and "прихожая" in s


def test_archive_empty_is_honest_about_a_down_language_model():
    data = {"total": 0, "results": [],
            "diagnostics": {"reasons": ["lang.model_down"]}}
    s = nvr.archive_sentence(data, _now(), query="машина")
    assert "ничего не нашла" in s
    assert "по смыслу" in s and "по словам" in s


def test_archive_empty_without_a_model_problem_stays_short():
    data = {"total": 0, "results": [], "diagnostics": {"reasons": []}}
    s = nvr.archive_sentence(data, _now(), query="единорог")
    assert "ничего не нашла" in s
    assert "недоступен" not in s


def test_archive_phrases_route_with_their_own_reason(monkeypatch):
    app = _router_app()

    async def _handle_stub(call, **kwargs):
        return {"sentence": "В архиве одно совпадение.", "image": "", "mime": ""}

    monkeypatch.setattr(app.nvr, "handle_image", _handle_stub)

    async def _drive():
        gen = app._handle(app.RouteRequest(
            text="найди в архиве кота", session_id="probe", stream_name="kitchen"
        ))
        first = await gen.__anext__()
        await gen.aclose()
        return json.loads(first.removeprefix("data: "))

    route = asyncio.run(_drive())
    assert route["route"] == "nvr"
    assert route["reason"] == "nvr_archive"


def test_archive_count_is_pluralised():
    base = {"results": [{"timestamp": "2026-12-08T09:40:00+03:00",
                         "camera_name": "kitchen"}]}
    assert "2 похожих события" in nvr.archive_sentence({**base, "total": 2}, _now())
    assert "5 похожих событий" in nvr.archive_sentence({**base, "total": 5}, _now())
    assert "21 похожее событие" in nvr.archive_sentence({**base, "total": 21}, _now())
    assert "11 похожих событий" in nvr.archive_sentence({**base, "total": 11}, _now())


# --- events summary --------------------------------------------------------

def test_events_phrases_resolve_with_room_and_day():
    c = resolver.resolve_nvr("что было на кухне")
    assert c is not None and c.kind == "events" and c.camera == "kitchen" and c.day == "today"
    c = resolver.resolve_nvr("что происходило в гостиной вчера")
    assert c.camera == "livingroom" and c.day == "yesterday"
    assert resolver.resolve_nvr("какие события на балконе").camera == "balcony"


def test_events_without_a_room_is_not_captured():
    # «что было» alone is ordinary speech: only a named room makes it ours.
    assert resolver.resolve_nvr("что было дальше") is None


def test_events_tool_gets_the_room_and_the_date_range():
    stub = _StubPost(_structured({"events": [], "total": 0}))
    asyncio.run(nvr.handle(_call("events", camera="kitchen", day="yesterday"),
                           post=stub))
    args = stub.calls[0][1]["params"]["arguments"]
    assert stub.calls[0][1]["params"]["name"] == "events_list"
    assert args["camera"] == "kitchen" and args["from"] == args["to"]


def test_events_range_is_exactly_one_day():
    stub = _StubPost(_structured({"events": [], "total": 0}),
                     _structured({"events": [], "total": 0}))
    asyncio.run(nvr.events("kitchen", "yesterday", now=_now(), post=stub))
    args = stub.calls[0][1]["params"]["arguments"]
    assert args["from"] == args["to"] == "2026-12-07"
    asyncio.run(nvr.events("kitchen", "today", now=_now(), post=stub))
    args = stub.calls[1][1]["params"]["arguments"]
    assert args["from"] == args["to"] == "2026-12-08"


def test_events_sentence_summarises_and_names_the_last_one():
    data = {"total": 42, "events": [
        {"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "kitchen",
         "object_class": "person", "matched_name": ""},
        {"timestamp": "2026-12-08T09:00:00+03:00", "camera_name": "kitchen",
         "object_class": "person"},
        {"timestamp": "2026-12-08T08:00:00+03:00", "camera_name": "kitchen",
         "object_class": "car"},
    ]}
    s = nvr.events_sentence(data, _now(), camera="kitchen", day="today")
    assert "42" in s and "кухне" in s
    assert "человек" in s
    assert "09:40" in s


def test_events_empty_day_is_said_plainly():
    s = nvr.events_sentence({"events": [], "total": 0}, _now(),
                            camera="pantry", day="yesterday")
    assert "кладовке" in s and "вчера" in s and "не было" in s


# --- who was home ----------------------------------------------------------

def test_who_phrases_resolve_room_optional():
    c = resolver.resolve_nvr("кто был дома")
    assert c is not None and c.kind == "who" and c.day == "today"
    assert resolver.resolve_nvr("кто приходил вчера").day == "yesterday"
    assert resolver.resolve_nvr("кто был на кухне").camera == "kitchen"
    assert resolver.resolve_nvr("кто умеет готовить") is None


def test_who_asks_for_face_events_of_one_day():
    stub = _StubPost(_structured({"events": [], "total": 0}))
    asyncio.run(nvr.handle(_call("who"), post=stub))
    args = stub.calls[0][1]["params"]["arguments"]
    assert stub.calls[0][1]["params"]["name"] == "events_list"
    assert args["object_class"] == "face"
    assert args["from"] == args["to"]


def test_who_sentence_lists_known_people():
    data = {"events": [
        {"matched_name": "Vladislava", "timestamp": "2026-12-08T09:40:00+03:00"},
        {"matched_name": "Vladislava", "timestamp": "2026-12-08T09:00:00+03:00"},
        {"matched_name": "Marina", "timestamp": "2026-12-08T08:00:00+03:00"},
    ], "total": 3}
    s = nvr.who_sentence(data, _now())
    assert "Влада" in s and "Марина" in s and "2" in s


def test_who_sentence_is_honest_when_nobody_was_recognised():
    s = nvr.who_sentence({"events": [], "total": 0}, _now())
    assert "никого" in s


def test_person_names_are_case_insensitive():
    # The NVR returns the same face as "Marina" and "marina" depending on the
    # event source; the spoken name must not flip to Latin on the second form.
    assert nvr.person_ru("Marina") == nvr.person_ru("marina") == "Марина"
    assert nvr.person_ru("Unknown") == "Unknown"
    assert nvr.person_ru("") == "человек"


# --- camera snapshot to the screen -----------------------------------------

def test_show_phrases_resolve_to_a_snapshot():
    c = resolver.resolve_nvr("покажи кухню")
    assert c is not None and c.kind == "snapshot" and c.camera == "kitchen"
    assert resolver.resolve_nvr("покажи гостиную").camera == "livingroom"
    # Without a room «покажи» is not ours.
    assert resolver.resolve_nvr("покажи что-нибудь") is None


def test_snapshot_extracts_the_jpeg_and_the_caption():
    result = {"content": [
        {"type": "text", "text": "Камера «kitchen», снимок события"},
        {"type": "image", "mimeType": "image/jpeg", "data": "QUJD"},
    ], "isError": False}
    stub = _StubPost({"jsonrpc": "2.0", "id": 1, "result": result})
    rich = asyncio.run(nvr.handle_image(_call("snapshot", camera="kitchen"), post=stub))
    assert rich["image"] == "QUJD" and rich["mime"] == "image/jpeg"
    assert "кухн" in rich["sentence"] or "kitchen" in rich["sentence"]


def test_snapshot_without_an_image_still_speaks():
    result = {"content": [{"type": "text", "text": "нет кадра"}], "isError": False}
    stub = _StubPost({"jsonrpc": "2.0", "id": 1, "result": result})
    rich = asyncio.run(nvr.handle_image(_call("snapshot", camera="pantry"), post=stub))
    assert rich["image"] == ""
    assert rich["sentence"]


# --- person snapshot -------------------------------------------------------

def test_show_person_resolves_before_the_person_question():
    c = resolver.resolve_nvr("покажи сашу")
    assert c is not None and c.kind == "person_show" and c.person == "Alexander"
    # A room still wins: «покажи кухню» is the camera frame.
    assert resolver.resolve_nvr("покажи кухню").kind == "snapshot"


def test_person_snapshot_fetches_the_newest_frame():
    items = [
        {"timestamp": "2026-12-08T08:00:00+03:00", "camera_name": "kitchen",
         "snapshot_url": "http://nvr/old.jpg"},
        {"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "entrance1",
         "snapshot_url": "http://nvr/new.jpg"},
    ]
    stub = _StubPost(_structured({"face": {"name": "Alexander"}, "items": items}))
    fetched = []

    async def fake_fetch(url):
        fetched.append(url)
        return b"JPEGBYTES", "image/jpeg"

    rich = asyncio.run(nvr.handle_image(
        _call("person_show", "Alexander"), post=stub, fetch=fake_fetch))
    assert fetched == ["http://nvr/new.jpg"]
    assert rich["image"] == "SlBFR0JZVEVT"
    assert rich["mime"] == "image/jpeg"
    assert "Саша" in rich["sentence"]


def test_person_snapshot_without_frames_still_answers():
    stub = _StubPost(_structured({"face": {"name": "Marina"}, "items": []}))
    rich = asyncio.run(nvr.handle_image(
        _call("person_show", "Marina"), post=stub,
        fetch=lambda url: (_ for _ in ()).throw(AssertionError("must not fetch"))))
    assert rich["image"] == ""
    assert "Марина" in rich["sentence"]


def test_person_snapshot_fetch_failure_still_speaks_the_appearance():
    """The event snapshot route needs a JWT the router does not have; a failed
    fetch must not turn a real appearance into «NVR не отвечает»."""
    items = [{"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "entrance1",
              "snapshot_url": "http://nvr/x.jpg"}]
    stub = _StubPost(_structured({"face": {"name": "Alexander"}, "items": items}))

    async def broken_fetch(url):
        raise OSError("connection refused")

    rich = asyncio.run(nvr.handle_image(
        _call("person_show", "Alexander"), post=stub, fetch=broken_fetch))
    assert rich["image"] == ""
    assert "Саша" in rich["sentence"] and "прихожая" in rich["sentence"]


def test_a_relative_snapshot_url_gets_the_nvr_origin(monkeypatch):
    """face_appearances returns snapshot_url as a path; the fetcher needs an
    absolute URL (the origin is the MCP host)."""
    monkeypatch.setattr(nvr, "NVR_MCP_URL", "http://nvr-host:8080/api/v1/mcp")
    items = [{"timestamp": "2026-12-08T09:40:00+03:00", "camera_name": "kitchen",
              "snapshot_url": "/api/v1/events/abc/snapshot"}]
    stub = _StubPost(_structured({"face": {"name": "Marina"}, "items": items}))
    fetched = []

    async def fake_fetch(url):
        fetched.append(url)
        return b"J", "image/jpeg"

    asyncio.run(nvr.handle_image(
        _call("person_show", "Marina"), post=stub, fetch=fake_fetch))
    assert fetched == ["http://nvr-host:8080/api/v1/events/abc/snapshot"]


def test_archive_answer_also_shows_the_best_frame(monkeypatch):
    monkeypatch.setattr(nvr, "NVR_MCP_URL", "http://nvr-host:8080/api/v1/mcp")
    stub = _StubPost(_structured({"total": 1, "results": [
        {"event_id": "ev-1", "timestamp": "2026-12-08T09:40:00+03:00",
         "camera_name": "kitchen"}]}))
    fetched = []

    async def fake_fetch(url):
        fetched.append(url)
        return b"J", "image/jpeg"

    rich = asyncio.run(nvr.handle_image(
        _call("archive", query="машина"), post=stub, fetch=fake_fetch))
    assert fetched == ["http://nvr-host:8080/api/v1/events/ev-1/snapshot"]
    assert rich["image"] and "В архиве" in rich["sentence"]


def test_archive_without_hits_fetches_nothing():
    stub = _StubPost(_structured({"total": 0, "results": []}))
    rich = asyncio.run(nvr.handle_image(
        _call("archive", query="единорог"), post=stub,
        fetch=lambda url: (_ for _ in ()).throw(AssertionError("must not fetch"))))
    assert rich["image"] == ""
    assert "ничего не нашла" in rich["sentence"]


# --- last recording clip ---------------------------------------------------

def test_clip_phrase_wins_over_the_plain_snapshot():
    c = resolver.resolve_nvr("покажи последнюю запись с кухни")
    assert c is not None and c.kind == "clip" and c.camera == "kitchen"
    assert resolver.resolve_nvr("покажи кухню").kind == "snapshot"


def test_clip_answer_carries_the_signed_link():
    stub = _StubPost(_structured({
        "camera": "kitchen", "start": "2026-12-08T09:40:00+03:00",
        "duration_s": 120, "trigger": "person",
        "url": "http://nvr/file.mp4?jwt=abc"}))
    rich = asyncio.run(nvr.handle_image(_call("clip", camera="kitchen"), post=stub))
    assert rich["link"] == "http://nvr/file.mp4?jwt=abc"
    assert "кухня" in rich["sentence"] and "09:40" in rich["sentence"]


# --- ambiguity is answered by L1, not L2 -----------------------------------

def test_an_ambiguous_device_asks_the_room_instead_of_calling_l2(monkeypatch):
    """Five lamps named «свет» in other rooms: the answer is one question,
    not a 120 s expert turn (measured 23.12.2026)."""
    app = _router_app()
    from types import SimpleNamespace

    async def _classify_stub(text):
        return SimpleNamespace(route="easy_action", confidence=1.0, reason="")

    async def _execute_stub(call, text, stream_name):
        return None, {
            "ok": False,
            "error": "device_elsewhere:свет: 5 шт. в ['corridor'], нужна комната",
            "clarify": "«Свет» есть в нескольких комнатах: коридор. В какой комнате?",
        }

    async def _must_not_run(*args, **kwargs):
        raise AssertionError("L2 must not be called for a clarification")

    monkeypatch.setattr(app.classifier, "classify", _classify_stub)
    monkeypatch.setattr(app, "_execute_action", _execute_stub)
    monkeypatch.setattr(app, "_serve_complex", _must_not_run)

    async def _drive():
        gen = app._handle(app.RouteRequest(
            text="включи свет на кухне", session_id="probe", stream_name="kitchen"
        ))
        events = []
        async for ev in gen:
            events.append(json.loads(ev.removeprefix("data: ")))
        await gen.aclose()
        return events

    events = asyncio.run(_drive())
    texts = [e.get("text") for e in events if e.get("type") == "sentence"]
    assert any("комнат" in str(t) for t in texts)
    assert not any(
        e.get("type") == "route" and e.get("route") == "complex_logic"
        for e in events
    )


# --- voice-triggered call ---------------------------------------------------

def test_call_phrases_resolve_with_the_target_room():
    c = resolver.resolve_nvr("позвони на балкон")
    assert c is not None and c.kind == "call" and c.camera == "balcony"
    assert resolver.resolve_nvr("набери кухню").camera == "kitchen"


def test_call_event_carries_both_extensions():
    async def fake_get(path):
        assert path == "/api/v1/sip/accounts"
        return [
            {"number": "102", "display_name": "kitchen", "kind": "camera"},
            {"number": "100", "display_name": "balcony", "kind": "camera"},
            {"number": "301", "display_name": "admin", "kind": "softphone"},
        ]

    rich = asyncio.run(nvr.handle_image(
        _call("call", camera="balcony"), from_room="kitchen", rest_get=fake_get))

    assert rich["call"]["from_ext"] == "102"
    assert rich["call"]["to_ext"] == "100"
    assert "балкон" in rich["sentence"]


def test_call_without_a_known_line_is_refused_honestly():
    async def fake_get(path):
        return [{"number": "100", "display_name": "balcony", "kind": "camera"}]

    rich = asyncio.run(nvr.handle_image(
        _call("call", camera="balcony"), from_room="garage", rest_get=fake_get))
    assert rich["call"] == {}
    assert "не нашла" in rich["sentence"].lower()


# --- voice answer ----------------------------------------------------------

def test_answer_phrase_resolves():
    c = resolver.resolve_nvr("компьютер, возьми трубку")
    assert c is not None and c.kind == "answer"
    assert resolver.resolve_nvr("ответь на звонок").kind == "answer"


def test_answer_event_names_the_room_line():
    async def fake_get(path):
        return [{"number": "102", "display_name": "kitchen", "kind": "camera"}]

    rich = asyncio.run(nvr.handle_image(
        _call("answer"), from_room="kitchen", rest_get=fake_get))
    assert rich["call_action"] == {"action": "answer", "ext": "102",
                                   "room": "kitchen"}
    assert rich["sentence"]


def test_answer_without_a_line_is_refused_honestly():
    async def fake_get(path):
        return []

    rich = asyncio.run(nvr.handle_image(
        _call("answer"), from_room="garage", rest_get=fake_get))
    assert rich["call_action"] == {}
    assert "не нашла" in rich["sentence"].lower()


def test_a_past_tense_mangle_still_places_the_call():
    """Whisper wrote «позвонил на балкон» for a command (23.12.2026)."""
    c = resolver.resolve_nvr("позвонил на балкон")
    assert c is not None and c.kind == "call" and c.camera == "balcony"
    # A real question about a past call keeps its question route.
    assert resolver.resolve_nvr("кто позвонил на балкон") is None
