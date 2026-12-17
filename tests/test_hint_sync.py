"""The RU -> latin hint table exists twice on purpose (jev-router and
smolagents-worker are two images, each shipping its own copy), and the
copies silently drifted apart: THING resolved «робот» to domain vacuum,
but the router's _HINT_LAT had no «робот» entry, so find_entity got the RU
word as a hint, found nothing latin to match it against and answered
«Не нашла такого устройства» for a vacuum that was right there in the
registry (field case 29.09.2026, 14:17).

Both dicts are read out of the SOURCE with ast: importing the two modules
in one pytest process collides on the `config` module name (each service
has its own).
"""

import ast
import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_WORKER_HINTS = os.path.join(_ROOT, "modules", "cascade", "smolagents-worker", "ha_match.py")
_ROUTER_HINTS = os.path.join(_ROOT, "modules", "cascade", "jev-router", "ha_client.py")


def _literal(path: str, name: str):
    """Module-level `NAME = <literal>` from the SOURCE (any literal type)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        targets = (
            [node.target] if isinstance(node, ast.AnnAssign)
            else list(node.targets) if isinstance(node, ast.Assign)
            else []
        )
        if any(getattr(t, "id", "") == name for t in targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name!r} not found in {path}")


_dict_literal = _literal  # historical name, the tables are dicts


def test_every_worker_hint_is_known_to_the_router():
    worker = _dict_literal(_WORKER_HINTS, "HINTS")
    router = _dict_literal(_ROUTER_HINTS, "_HINT_LAT")
    missing = sorted(set(worker) - set(router))
    assert not missing, (
        "jev-router/ha_client._HINT_LAT has no expansion for "
        f"{missing} — find_entity() will return None («не нашла») for "
        "exactly the devices the resolver resolves to those stems."
    )


def test_shared_keys_resolve_to_the_same_latin_family():
    """Where both tables know the stem they must agree on the family — a
    key present on one side with an unrelated value on the other means one
    of the two services answers about the wrong entity."""
    worker = _dict_literal(_WORKER_HINTS, "HINTS")
    router = _dict_literal(_ROUTER_HINTS, "_HINT_LAT")
    shared = set(worker) & set(router)
    assert shared, "the tables do not share a single stem — sync check is broken"
    families = {
        "пылесос": {"vacuum", "roborock", "robot"},
        "робот": {"vacuum", "roborock", "robot"},
        "свет": {"light"},
        "ламп": {"light"},
        "чайник": {"kettle", "boiler"},
    }
    for stem, expected in families.items():
        if stem in worker and stem in router:
            assert set(worker[stem]) & expected, (stem, worker[stem])
            assert set(router[stem]) & expected, (stem, router[stem])


def test_hint_values_are_identical_in_both_services():
    """Wave 4.4 (13.12.2026): keys were synced, VALUES were not — «пылесос»
    had valetudo only in the worker, «штор» blind only in the router,
    «музык» receiver only in the router, and «градус»/«давлен» existed
    only in the router. Same stem, different device family per level."""
    worker = _dict_literal(_WORKER_HINTS, "HINTS")
    router = _dict_literal(_ROUTER_HINTS, "_HINT_LAT")
    diffs = {
        k: (router[k], worker[k])
        for k in sorted(set(router) & set(worker))
        if router[k] != worker[k]
    }
    assert not diffs, (
        f"HINTS values drifted (router, worker): {diffs} — union them in "
        "BOTH tables"
    )
    assert set(worker) == set(router), (
        f"HINTS keys differ: router-only={sorted(set(router)-set(worker))} "
        f"worker-only={sorted(set(worker)-set(router))}"
    )


def test_area_tables_are_identical_in_both_services():
    """Wave 4.4: _AREA_LAT vs AREAS had drifted the same way («сорridor»
    typo alias only in the worker, «вход» only in the worker, «outdoor»
    only in the router…). One canonical table, copied in both images."""
    router = _dict_literal(_ROUTER_HINTS, "_AREA_LAT")
    worker = _dict_literal(_WORKER_HINTS, "AREAS")
    diffs = {
        k: (router[k], worker[k])
        for k in sorted(set(router) & set(worker))
        if router[k] != worker[k]
    }
    assert not diffs, (
        f"AREA tables drifted (router, worker): {diffs} — union them in "
        "BOTH tables"
    )
    assert set(router) == set(worker), (
        f"AREA keys differ: router-only={sorted(set(router)-set(worker))} "
        f"worker-only={sorted(set(worker)-set(router))}"
    )


# --- The ordinal table is the same third copy of knowledge -------------------
# «в первом коридоре» has to select `corridor1_..._relay` in BOTH services:
# the router resolves it in `resolve_action` -> `find_action_targets`, the
# worker in `resolve_onoff_targets`/`match_states`. One service learning
# «второй» while the other does not would mean «первый» and «второй» behave
# differently depending on which level answered — exactly the drift this file
# exists to catch.


def test_sentence_split_module_is_byte_identical_in_all_three_images():
    """Wave 4.4: the sentence-boundary rules lived in THREE hand copies
    (backends.py, jev-router/chat_proxy.py, smolagents-worker/app.py) —
    'verbatim' by comment, divergent in fact. One module, three copies,
    byte-identical like onoff_verify."""
    paths = [
        os.path.join(_ROOT, "sentence_split.py"),
        os.path.join(_ROOT, "modules", "cascade", "jev-router", "sentence_split.py"),
        os.path.join(_ROOT, "modules", "cascade", "smolagents-worker", "sentence_split.py"),
    ]
    blobs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            blobs.append(fh.read())
    assert blobs[0] == blobs[1] == blobs[2], (
        "sentence_split.py copies diverged: "
        + ", ".join(p for p in paths)
    )


def test_sentence_split_behaviour_is_pinned():
    """Abbreviations must not tear across TTS chunks in ANY copy — the
    bug the boundary rule exists for (v2.25 stutter)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sentence_split_under_test",
        os.path.join(_ROOT, "sentence_split.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.sentence_boundary("т.д. и дальше") == -1
    assert mod.sentence_boundary("16.09") == -1
    assert mod.sentence_boundary("Первое. Второе") == 7
    assert mod.sentence_boundary("конец") == -1
    assert mod.sentence_boundary("Вопрос? Ответ") == 7
    # sentence_boundary returns the LAST valid boundary, so the first two
    # sentences arrive as one chunk and the tail separately — the worker's
    # long-standing behaviour, pinned here rather than silently changed.
    assert mod.split_sentences("Первая фраза. Вторая, тоже часть. Хвост") == [
        "Первая фраза. Вторая, тоже часть.", "Хвост",
    ]
    assert mod.speakable("[thinking]скрыто[/thinking] **жир** $x$ слово") == "скрыто жир слово"


def test_ordinal_stems_are_identical_in_both_services():
    assert _literal(_WORKER_HINTS, "ORDINAL_STEMS") == _literal(
        _ROUTER_HINTS, "ORDINAL_STEMS"
    )


def test_ordinal_endings_are_identical_in_both_services():
    """The endings are the false-friend guard («вторник» must not be digit 2);
    they must drift together with the stems or one service starts accepting
    words the other rejects."""
    assert _literal(_WORKER_HINTS, "ORDINAL_ENDINGS") == _literal(
        _ROUTER_HINTS, "ORDINAL_ENDINGS"
    )


# --- Media services are the fourth shared table (03.10.2026) -----------------
# «поставь его на паузу» answers from the fast path (jev-router resolves
# «media__<service>» and calls the REST service directly) or from L2
# (media_control takes the service as its `action`). One level learning a
# transport verb the other does not know would mean the same command depends
# on which level answered — the same drift this file exists to catch.
_ROUTER_RESOLVER = os.path.join(_ROOT, "modules", "cascade", "jev-router", "resolver.py")


def test_router_media_services_are_known_to_the_worker():
    worker = _literal(_WORKER_HINTS, "MEDIA_SERVICES")
    router = _literal(_ROUTER_RESOLVER, "MEDIA_SERVICES")
    missing = sorted(set(router.values()) - set(worker))
    assert not missing, (
        f"smolagents-worker/ha_match.MEDIA_SERVICES has no {missing} — the "
        "router resolves the command and the worker would refuse the very "
        "service it produced."
    )


def test_both_levels_pick_the_same_player_for_the_same_command():
    """The choice of a target is knowledge too: «поставь ЕГО на паузу» must
    land on the same box whether L1 or L2 answered, on one live-shaped
    registry (four boxes, one of them paused, one playing, an AirPlay
    endpoint that must not count as a player)."""
    import sys

    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "smolagents-worker"))
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "jev-router"))
    import ha_client as router  # noqa: E402
    import ha_match as worker  # noqa: E402

    states = [
        {"entity_id": "media_player.le_vlada", "state": "paused",
         "attributes": {"friendly_name": "LE-vlada"}},
        {"entity_id": "media_player.le_zal_2", "state": "playing",
         "attributes": {"friendly_name": "LE-zal"}},
        {"entity_id": "media_player.le_kitchen", "state": "idle",
         "attributes": {"friendly_name": "LE-Kitchen"}},
        {"entity_id": "media_player.tv_airplay", "state": "off",
         "attributes": {"friendly_name": "TV[AirPlay]"}},
    ]
    areas = {
        "media_player.le_vlada": "Bedroom Vlada",
        "media_player.le_zal_2": "Living Room",
        "media_player.le_kitchen": "Kitchen",
        "media_player.tv_airplay": "Living Room",
    }
    for service, name, area in [
        ("media_pause", "", ""),                    # «поставь его на паузу»
        ("media_pause", "", "гостиной"),            # a named room beats the state
        ("media_play", "", ""),
        ("volume_up", "", ""),
        ("media_next_track", "коди", "владиной комнате"),
        ("media_pause", "телевизор", "коридоре"),  # nothing there -> refuse
    ]:
        prefer = router.MEDIA_PREFER.get(service, ("playing", "buffering"))
        w = [e["entity_id"] for e in worker.resolve_media_targets(
            states, name=name, area=area, area_map=areas, service=service)]
        r = [e["entity_id"] for e in router.find_media_targets(
            states, areas, name, area, prefer)]
        assert w == r, (service, name, area, w, r)
    assert worker.MEDIA_PREFER == router.MEDIA_PREFER, (
        "the state a request is ABOUT (playing vs paused) decides which box a "
        "pronoun means — the two copies must not order it differently"
    )


def test_media_fingerprints_are_identical_in_both_services():
    """Both levels decide «did the box move?» from this tuple, and they read
    it from the same registry — a field added on one side only would make L1
    call a real volume change a failure and L2 call it a success."""
    import sys
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "smolagents-worker"))
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "jev-router"))
    import ha_client as router  # noqa: E402
    import ha_match as worker  # noqa: E402

    samples = [
        {"state": "playing", "attributes": {"volume_level": 0.52,
                                             "media_title": "Jaws",
                                             "media_content_id": {"tvdb": "55730"}}},
        {"state": "idle", "attributes": {"volume_level": None,
                                          "is_volume_muted": None}},
        {"state": "paused", "attributes": {}},
    ]
    for s in samples:
        assert worker.media_fingerprint(s) == router.media_fingerprint(s)


def test_both_levels_agree_on_the_two_bedrooms():
    """This house has THREE bedrooms-as-areas: «Bedroom» (LE-spalnya) and
    «Bedroom Vlada» (le_vlada). «Сделай громче в спальне» must reach the
    first and «во владиной комнате» the second, in BOTH services.

    The failure that forced the rule: `area_matchers("Living Room")` matched
    the latin token «room» as a SUBSTRING of the stems «bedroom» and
    «bathroom», so the area became {living, bedroom, bathroom}, the exact-room
    rule preferred the phantom «Bedroom», and `media_play(area="Living Room")`
    started the show on the BEDROOM box (field check 03.10.2026 19:32).
    """
    import sys
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "smolagents-worker"))
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "jev-router"))
    import ha_client as router  # noqa: E402
    import ha_match as worker  # noqa: E402

    states = [
        {"entity_id": "media_player.le_spalnya", "state": "idle",
         "attributes": {"friendly_name": "LE-spalnya"}},
        {"entity_id": "media_player.le_vlada", "state": "idle",
         "attributes": {"friendly_name": "LE-vlada"}},
        {"entity_id": "media_player.le_zal_2", "state": "idle",
         "attributes": {"friendly_name": "LE-zal"}},
    ]
    areas = {
        "media_player.le_spalnya": "Bedroom",
        "media_player.le_vlada": "Bedroom Vlada",
        "media_player.le_zal_2": "Living Room",
    }
    assert "bedroom" not in worker.area_matchers("Living Room")
    for room, want in [("спальне", ["media_player.le_spalnya"]),
                       ("Living Room", ["media_player.le_zal_2"]),
                       ("гостиной", ["media_player.le_zal_2"]),
                       ("владиной комнате", ["media_player.le_vlada"]),
                       ("Bedroom Vlada", ["media_player.le_vlada"]),
                       ("кухне", []),
                       ("коридоре", [])]:
        w = [e["entity_id"] for e in worker.resolve_media_targets(
            states, name="", area=room, area_map=areas, service="volume_up")]
        r = [e["entity_id"] for e in router.find_media_targets(
            states, areas, "", room, ("playing", "buffering", "paused"))]
        assert w == r == want, (room, w, r)


def test_both_levels_wait_the_same_time_before_calling_a_call_a_failure():
    """A volume change never reaches HA's `changed` list and lands late on an
    idle Kodi (le_spalnya 0.80 -> 0.85 arrived AFTER the 2.1 s transport window,
    field check 04.10.2026 21:08). One level waiting 2 s and the other 6.8 s is
    how the same command turns into «сделала громче» at L1 and «громкость не
    изменилась» at L2 (or the other way round) — the fingerprint is shared, so
    the schedule must be too."""
    import sys
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "smolagents-worker"))
    sys.path.insert(0, os.path.join(_ROOT, "modules", "cascade", "jev-router"))
    import ha_client as router  # noqa: E402
    import ha_match as worker  # noqa: E402

    assert worker.MEDIA_CONFIRM_DELAYS == router.MEDIA_CONFIRM_DELAYS
    assert worker.MEDIA_VOLUME == router.MEDIA_VOLUME
    assert worker.volume_unverifiable({"attributes": {"volume_level": None}})
    assert not worker.volume_unverifiable({"attributes": {"volume_level": 0.0}})
    for service in ("media_pause", "volume_up", "volume_mute"):
        assert worker.confirm_delays(service) == router.confirm_delays(service)
    # Volume gets the long window, transport the short one, in BOTH copies.
    assert sum(router.confirm_delays("volume_up")) > \
        sum(router.confirm_delays("media_pause"))


def test_onoff_verify_module_is_identical_in_both_services():
    """L1 and L2 must use the same instrument, not two drifting copies.

    Field case 27.11.2026 16:09 MSK: L2 declared a working coffee maker off
    while L1 would have proved it by the power sensor. The file is duplicated
    because the services are two separate images; this test is the only thing
    that keeps them one rule.
    """
    a = os.path.join(_ROOT, "modules", "cascade", "jev-router", "onoff_verify.py")
    b = os.path.join(_ROOT, "modules", "cascade", "smolagents-worker", "onoff_verify.py")
    with open(a, encoding="utf-8") as fh:
        left = fh.read()
    with open(b, encoding="utf-8") as fh:
        right = fh.read()
    assert left == right, "the two on/off verification copies drifted apart"
