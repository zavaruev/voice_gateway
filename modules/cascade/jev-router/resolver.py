"""Intent/slot resolver for easy routes.

PURPOSE
  The deterministic brain of the L1 fast path (see app.py): after the
  classifier picked `easy_action`/`easy_query`, this module turns the Russian
  utterance into a concrete Home Assistant MCP call description *without any
  network I/O or LLM* — pure dict lookups and compiled regexes, which is why
  a voice command executes in ~0.1 s and why it is unit-testable offline
  (tests/test_router_resolution.py).

Maps a Russian voice command to an HA MCP tool call. Returns None whenever the
command is ambiguous or has no MCP counterpart — the caller then escalates to
COMPLEX (L2 CodeAgent), never a wrong side-effect.

Contracts / key behaviours
  * `resolve_action` -> ResolvedCall | None
        None  = escalate (missing verb, negation, no device noun, no slots,
                direction-only brightness, ...).
        call  = {tool, args, speak_ok, area_source, hint} — app.py executes
                it against HA and speaks `speak_ok` only after a confirmed
                success.
  * `resolve_query` -> ResolvedQuery | None
        None  = escalate; otherwise one of the kinds "datetime" / "state" /
                "weather", which app.py answers from HA, the registry or the
                open-meteo chain.
  * `unresolved_hint` -> str
        the RU "did you mean X" L2 gets when resolve_action bailed out on an
        unknown device word (STT corruption); "" on every other failure, so
        the hint can never nudge an unrelated escalation.
  * Areas: the dict sends the HA *registry display name* («Kitchen», not
    «кухня») — RU aliases exist only for some areas and «гостиная» used to
    fail with MatchFailedError INVALID_AREA (E2E regression, Sep 2026).
  * Order of the checks matters: broadcast -> timers -> vacuum -> light set
    -> plain on/off, so a sentence matching several families falls to the
    most specific one.
  * Everything here is intentionally conservative: STT typos are handled by
    stem matching («кафеварку»), but any doubt escalates to L2.
"""

import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import calc
import vacuum_zones
from ha_client import ordinal_digit
from query_norm import normalise_download_verb

logger = logging.getLogger("router.resolver")

# --- Room dictionary: RU keyword -> canonical area name. ---
# names[0] is what goes to the HA intent matcher AND to find_entity/_area_phrase.
# Verified live (Sep 2026) against the area registry: the matcher accepts the
# display names below, but RU aliases exist only for some areas — «кухня»
# resolves, «гостиная» -> MatchFailedError INVALID_AREA (E2E regression).
ROOMS: dict[str, list[str]] = {
    "кухн": ["Kitchen", "кухня"],
    "гостин": ["Living Room", "гостиная"],
    "зал": ["Living Room", "гостиная"],
    "спальн": ["Bedroom", "спальня"],
    "коридор": ["Corridor", "коридор"],
    "прихож": ["Entrance", "прихожая"],
    "ванн": ["Bathroom", "ванная"],
    "туалет": ["WC", "туалет"],
    "детск": ["детская", "kids", "children"],
    "кабинет": ["кабинет", "office"],
    "балкон": ["Balcony", "балкон"],
    "улиц": ["улица", "street"],
    "двор": ["двор", "yard"],
    "подвал": ["подвал", "basement"],
    # «во владиной комнате» (field case 03.10.2026): the Kodi's HA area is
    # named «Bedroom Vlada», so without this entry the room word matched
    # nothing, the area never left the function, and the turn was resolved as
    # «no room at all» — with four players in the house that is exactly the
    # ambiguity the fast path refuses to guess through.
    "владин": ["Bedroom Vlada", "спальня Влади"],
}

# Default area when the speaker does not name one (from the device stream name).
# Why: "выключи свет" said in the kitchen satellite must act on the kitchen —
# the physical origin of the voice is the only room information available.
# Keys are lowercased `stream_name` values from the ESP32 satellite config.
#
# **The table has to carry the CURRENT stream names AND the historical ones.**
# It did not, and the failure was silent: `entrance1` and `camera-corridor1`
# were absent, so «включи свет» said in either of the two NEWEST rooms carried
# no Area at all, matched 9 devices across the whole house and escalated
# (measured 14.10.2026 16:50:40, `ambiguous_no_area: 9 targets`) — while the same
# sentence from `livingroom` and `kitchen` worked. A rename is exactly how this
# table rots, and the 11.10.2026 corridor→entrance rename already moved half the
# names, so both spellings stay. `test_every_live_camera_room_has_a_default_area`
# asserts the live four by name, because nothing in this table can notice that a
# new camera was added without it.
#
# Areas are the canonical HA names (measured from the registry: Balcony,
# Bathroom, Bedroom, Bedroom Vlada, Corridor, Entrance, Kitchen, Living Room).
# `corridor1`/`corridor2` map to `Corridor` because BOTH those HA relays are in
# that single Area — the entities were never renamed, only the go2rtc streams.
STREAM_DEFAULT_AREA: dict[str, str] = {
    "kitchen": "Kitchen",
    "livingroom": "Living Room",
    "living_room": "Living Room",
    "corridor": "Corridor",
    "hallway": "Corridor",
    # corridor1/corridor2 were renamed to entrance1/entrance2 in go2rtc on
    # 11.10.2026; the HA relays kept their ids and both sit in Area `Corridor`.
    "corridor1": "Corridor",
    "corridor2": "Corridor",
    # Current camera streams (measured: `CAMERA_STREAMS=…,entrance1,camera-corridor1`).
    "entrance": "Entrance",
    "entrance1": "Entrance",
    "camera-corridor1": "Corridor",
    # `balcony` is served by go2rtc and has its own Area, so it costs one line.
    "balcony": "Balcony",
    # `pantry` joined via the NVR voice sync (09.12.2026). HA has NO area
    # named Pantry today (measured 13.12.2026 over the area registry:
    # Balcony/Bathroom/Bedroom/Bedroom Vlada/big WC/Corridor/Kitchen/
    # Living Room/Entrance/WC), so this maps to a name that matches
    # nothing: a bare «включи свет» from the pantry then refuses
    # deterministically instead of escalating across nine house targets.
    # If a Pantry area is ever created in HA, the mapping starts working
    # as-is. Measured, not assumed — the previous state was "no entry".
    "pantry": "Pantry",
    "bathroom": "Bathroom",
    "bedroom": "Bedroom",
}

# Device/thing keywords -> (domain filter, name passed to HA)
# Keys are word STEMS matched by plain substring (`stem in lowered_text`), so
# every inflected form (лампочку, шторы, пылесосом) hits the same entry and
# STT typos with the stem intact still match. Value semantics:
#   domain  -> forwarded as args["domain"] (None = let the matcher decide);
#   name    -> args["name"], the exact device word for the intent matcher,
#              or None when the stem alone (свет, штор) is enough.
THING: dict[str, tuple[list[str] | None, str | None]] = {
    "свет": (["light"], None),
    "света": (["light"], None),
    "светильник": (["light"], None),
    "светильники": (["light"], None),
    "ламп": (["light"], None),
    "подсветк": (["light"], None),
    "лампочк": (["light"], None),
    "торшер": (["light"], "торшер"),
    "люстра": (["light"], "люстра"),
    "штор": (["cover"], None),
    "шторы": (["cover"], None),
    "жалюзи": (["cover"], None),
    "пылесос": (["vacuum"], None),
    "пылесоса": (["vacuum"], None),
    "робот": (["vacuum"], None),  # «робот/робота» = the same Valetudo vacuum
    "кофеварк": (["switch"], "кофеварка"),
    "кафеварк": (["switch"], "кофеварка"),  # STT hears «кафеварку» (dropped «о»)
    "кофемашин": (["switch"], "кофемашина"),
    "чайник": (["switch"], "чайник"),
    "розетк": (["switch"], None),
    "телевизор": (["media_player"], "телевизор"),
    "музык": (["media_player"], None),
    "плеер": (["media_player"], None),
    # «коди» is the word the user actually uses for the four Kodi boxes
    # (media_player.le_vlada / le_zal_2 / le_spalnya / le_kitchen), and it
    # matched nothing before 03.10.2026 — «пауза коди во владиной комнате»
    # found no device at all and L2 fell back to the robot from the dialogue
    # history. `name` stays None: the HA matcher does not know the word
    # «коди», the registry resolver does (hint -> _HINT_LAT -> «le»).
    "коди": (["media_player"], None),
    "kodi": (["media_player"], None),
    "медиаплеер": (["media_player"], None),
    "колонк": (["media_player"], None),
    "кондиционер": (["climate"], None),
    "климат": (["climate"], None),
    "утюг": (["switch"], "утюг"),
    "обогревател": (["climate"], None),
}

# --- Compiled matchers -------------------------------------------------------
# All are case-insensitive and match STEMS rather than whole words, because
# Russian inflection («включи», «включить», «включён») and STT typos both
# change word endings. RE_ON/RE_OFF deliberately mirror
# classifier.ACTION_VERBS_ON/ACTION_VERBS_OFF: the classifier decides the
# ROUTE from those verbs, this module decides the TOOL — if the two lists
# drifted apart, a command would be routed easy_action and then escalated
# as unresolvable (a silent loss of the fast path).
RE_AREA = re.compile(
    # Longest stem first: Python alternation is ordered, so a shorter stem
    # can never shadow a longer alternative sharing the same start position.
    # The trailing \w* swallows the rest of the word (кухня/кухне/кухонный).
    r"\b(" + "|".join(re.escape(k) for k in sorted(ROOMS, key=len, reverse=True)) + r")\w*",
    re.IGNORECASE,
)
RE_ON = re.compile(r"\b(включи|включить|зажг|зажечь|подними|поднять)\b", re.IGNORECASE)
RE_OFF = re.compile(
    r"\b(выключи|выключить|погаси|погасить|отключи|отключить|сруби|опусти|опустить)\b",
    re.IGNORECASE,
)
# --- STT variants of the on/off verbs -----------------------------------------
#
# Measured 06.10.2026, and the damage is not a mis-heard word, it is a REVERSED
# ACTION. Whisper writes «выключи» as:
#
#     'куча свет'              -> L2, conf 0.75 -> «Включила свет»     (asked to turn OFF)
#     'куча свет в гостиной'   -> L2, conf 0.72 -> «Включила свет в гостиной»
#     'ключи свет'             -> L2, conf 0.74   [RETRACTED 24.11, see below]
#     'выкл юч свет'           -> L2, conf 0.86, resolver_ambiguous
#
# Below the classifier's 0.85 the turn is escalated, and **an LLM handed «куча
# свет» guesses the direction and gets it backwards**, executing the opposite
# action on a real device. `RE_OFF` matches none of those spellings, so the
# deterministic path is skipped entirely.
#
# ONLY the observed spellings are listed. Nothing here is a general fuzzy
# matcher: an unmeasured guess about what Whisper "might" produce is exactly how
# a wrong action reaches a lamp. The ON verb has not been observed mangled — the
# log holds 'включи', 'Включи', 'включи свет' — so there is no ON entry, and
# adding one would be inventing a rule from no measurement.
#
# RETRACTED 24.11.2026: «ключи» used to be listed here, observed 06.10.2026
# from an OFF order. It is the shared tail of BOTH «включи» and «выключи»: on
# 24.11 at 12:32 MSK three fast ON orders arrived as «ключи свет» and were
# turned into «выключи свет», so the room said «уже выключено» to an order to
# switch the light ON — a reversed action on a real relay, and the poisoned
# transcript was then borrowed as the next turn's device hint. One spelling with
# two possible meanings cannot carry a direction. It is now left ALONE (it is
# also an ordinary noun, «ключи от машины»), so the verbless clarification asks
# instead of guessing. The other three fragments are unambiguous and stay.
#
# The gate is a device noun, because «куча» is an ordinary Russian word. With
# no device in the sentence these are ignored, so «куча чая» cannot reach a
# switch. See normalize_stt_verbs().
_STT_OFF_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 'куча свет', 'куча свет в гостиной'
    (re.compile(r"\bкуч[аеуыи]\b", re.IGNORECASE), "выключи"),
    # 'выкл юч свет' — Whisper split the word
    (re.compile(r"\bвыкл\s*юч\b", re.IGNORECASE), "выключи"),
    # 'выкл свет' — the truncated stem, which RE_OFF's \b...\b misses
    (re.compile(r"\bвыкл\b", re.IGNORECASE), "выключи"),
)


# Measured 16.11.2026 05:36 UTC in the living room. The user said «выключи
# свет» and Whisper produced a 1ST-PERSON FUTURE, not an imperative:
# 'Выключу свет в гостиной.' Neither RE_ON nor RE_OFF matches «выключу», so the
# resolver escalated (`verb_missing`), L2 burned its whole 120 s budget on two
# steps of a slow model and the turn ended in an apology with the lamp
# untouched. In this house's voice grammar a future verb is the same order, so
# it is repaired where the transcript enters.
#
# The ON entry («включу» -> «включи») is the same mechanism one verb over. It
# was NOT observed in the log and is here for the reason the ON participle
# above is: a one-sided repair looks finished and is not.
#
# 24.11.2026 12:52 MSK: Whisper wrote the 3rd-person future «выключит» for an
# imperative «выключи свет» (the capture fix now delivers the whole phrase, so
# this mis-inflection became visible). It is one letter from the measured 1st
# person and produced the deterministic clarification instead of acting.
# «включит» is its unmeasured mirror, added with the same reasoning as above.
#
# No question-mark gate, unlike the participle table: «свет выключен» can be
# read as a statement about the world, «выключу свет» cannot — a future with a
# device noun is an order. A bare «он выключит» carries no device noun and so
# never reaches this table.
#
# OFF substitution first, matching _STT_OFF_VARIANTS; the two words do not
# collide («выключу» has «ы» where «включу» needs «в»), so order is a
# convention rather than a load-bearing choice.
_STT_FUTURE_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bвыключу\b", re.IGNORECASE), "выключи"),
    (re.compile(r"\bвыключит\b", re.IGNORECASE), "выключи"),
    (re.compile(r"\bвключу\b", re.IGNORECASE), "включи"),
    (re.compile(r"\bвключит\b", re.IGNORECASE), "включи"),
)

# Measured 24.11.2026 14:57 UTC, living room: an imperative «выключи свет»
# arrived as «Тоби выключите свет.». «выключите» is the polite/plural form of
# the SAME imperative, but RE_OFF's \b...\b misses the ending, so the turn
# became `verb_missing` and the lamp was not switched. The ON mirror is
# unmeasured and is here for the same reason as the ON future above.
_STT_POLITE_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bвыключите\b", re.IGNORECASE), "выключи"),
    (re.compile(r"\bвключите\b", re.IGNORECASE), "включи"),
)


# Measured 13.10.2026 09:49 in the living room. The user said «выключи свет» and
# Whisper produced a STATEMENT, not an order: 'Цвет выключен', which the router
# sent to L2 at conf 0.60 and nothing spoke. Two independent distortions in one
# utterance:
#
#   * «свет» -> «Цвет» (colour) — a homophone, so the sentence named NO device;
#   * «выключи» -> «выключен» — a past participle, which RE_OFF does not list,
#     so no verb was recognised either.
#
# Neither is a typo; both are ordinary grammar Whisper applies to an imperative.
# The first entry is the measured OFF spelling. The ON participle is the same
# mechanism one verb over — it was NOT observed in the log — and it is here
# because «свет включен» would fail for exactly the same reason and one-sided
# repair is the kind of thing that looks finished and is not.
#
# Order matters: \bвключен\b cannot match inside «выключен» (the character before
# «в» is a word character, so there is no boundary there), and the OFF entry runs
# first regardless.
_STT_PARTICIPLE_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bвыключен\b", re.IGNORECASE), "выключи"),
    (re.compile(r"\bвключен\b", re.IGNORECASE), "включи"),
)
# Measured 25.11.2026 10:39 UTC, living room: «Добби, включи свет» arrived as
# 'Добби включил свет' — a past-tense VERB (not a participle), so RE_ON found
# nothing and the router answered «Не расслышала действие» with the lamp off.
# Same mechanism as the future table above, one tense over. The OFF mirror is
# unmeasured and labelled as such; the device-noun and no-question gates are
# the same ones that keep «он включил» an ordinary statement.
_STT_PAST_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bвключил\b", re.IGNORECASE), "включи"),   # measured
    (re.compile(r"\bвыключил\b", re.IGNORECASE), "выключи"),  # mirror, unmeasured
)
# One observed STT split of a DEVICE noun: 21.11.2026, Whisper wrote
# «Выключи кофе варку.» from a clean recording. The split word resolves to
# None, so the command died before HA. Gated on an action verb below, so a
# sentence about coffee brewing is not turned into a device command.
_STT_NOUN_VARIANTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bкофе\s+варк", re.IGNORECASE), "кофеварк"),
)

# «цвет» is an ordinary Russian word, so it is admitted as a device ONLY where
# it is followed by the light-state participle — a construction no sentence about
# paint produces. Lookahead does the gating; the replacement keeps the writer's
# capitalisation so «Цвет выключен» becomes «Свет выключи» and not «свет …».
_RE_COLOUR_AS_LIGHT = re.compile(r"\bцвет\b(?=\s+(?:выключен|включен)\b)", re.IGNORECASE)


def _colour_to_light(m: "re.Match[str]") -> str:
    w = m.group(0)
    return ("С" + w[1:]) if w[:1].isupper() else w


def normalize_stt_verbs(text: str) -> str:
    """Rewrite observed STT spellings of the action verbs into the canonical ones.

    Returns the text unchanged unless it carries a device noun AND one of the
    measured variants. Gating on the device noun is what makes a mapping of two
    common Russian words safe: without it «куча чая» would switch a lamp off.

    The participle mapping is additionally gated on the ABSENCE of a question
    mark. That is the whole reason it is not just another entry above: «свет
    выключен» is a statement in Russian, and executing a statement because
    Whisper turned an order into one would be the opposite error. A question
    («свет выключен?», «свет включён ли») keeps its verb and stays a question.
    """
    t = (text or "").strip()
    if not t:
        return t
    t = _RE_COLOUR_AS_LIGHT.sub(_colour_to_light, t, count=1)
    if RE_ON.search(t) or RE_OFF.search(t):
        for pattern, canonical in _STT_NOUN_VARIANTS:
            t = pattern.sub(canonical, t, count=1)
    if not _DEVICE_NOUN.search(t):
        return t
    if "?" not in t:
        for pattern, canonical in _STT_PARTICIPLE_VARIANTS:
            t = pattern.sub(canonical, t, count=1)
        for pattern, canonical in _STT_PAST_VARIANTS:
            t = pattern.sub(canonical, t, count=1)
    for pattern, canonical in _STT_OFF_VARIANTS:
        t = pattern.sub(canonical, t, count=1)
    for pattern, canonical in _STT_FUTURE_VARIANTS:
        t = pattern.sub(canonical, t, count=1)
    for pattern, canonical in _STT_POLITE_VARIANTS:
        t = pattern.sub(canonical, t, count=1)
    if t.strip() != (text or "").strip():
        logger.info("STT off-verb normalised: %r -> %r", text[:80], t[:80])
    return t


_WAKE_ONLY_WORDS = frozenset({"компьютер", "комп", "домовой", "добби"})


def strip_wake_words(text: str) -> str:
    """The utterance without its wake words (case/punctuation-insensitive).

    Empty means the user said nothing but the wake word: that is a wake, not
    a request, and the router answers it instantly instead of sending it to
    L2/L3 (measured 21.12.2026: a lone «компьютер» spent 87 s in the expert).
    """
    tokens = re.sub(r"[^\w\s]", " ", str(text or "").lower()).split()
    return " ".join(t for t in tokens if t not in _WAKE_ONLY_WORDS)


def action_verb_missing(text: str) -> bool:
    """Does this sentence name a device but carry NO action verb we recognise?

    Measured 06.10.2026 as the shape that reversed a real action: «куча свет»
    (Whisper for «выключи свет») has a device and no verb, confidence falls under
    0.85, and L2 — handed the garbled text with no statement about the verb —
    answered «Включила свет». So the escalation has to SAY that the verb is
    missing, because silence reads as "the direction is yours to pick".

    **It normalises first, so a measured mangle returns False** — after
    `normalize_stt_verbs` the verb is present and the turn never escalates, so
    there is nothing to warn about. This is the net for the mangles nobody has
    observed yet; the measured ones are fixed at source instead of warned about.
    """
    t = normalize_stt_verbs(text)
    if not _DEVICE_NOUN.search(t):
        return False
    for pattern in (RE_ON, RE_OFF, RE_BRIGHTER, RE_DIMMER, RE_VACUUM_CLEAN):
        if pattern.search(t):
            return False
    if RE_TIMERS.search(t):
        return False
    return True


# A question is still a question even when Whisper drops the trailing «?», and
# even when the only "device" in it is a film title or a coffee maker — both are
# in _DEVICE_NOUN, which is why «какой фильм мы смотрели?» looked "verbless" and
# was answered with a clarification instead of being escalated. Bare «да» and
# «ли» are deliberately NOT here: those are ordinary words in this house's
# recorded commands, and «обнулились ли» is a measured tare command.
_RE_QUESTION_START = re.compile(
    r"^\s*(?:а\s+)?(?:что|чего|какой|какая|какое|какие|как|кто|сколько|где|куда|"
    r"откуда|почему|зачем|когда|чей|чья|чьё|чьи)\b",
    re.IGNORECASE,
)


def is_question_shape(text: str) -> bool:
    """Interrogative by punctuation or by its opening question word."""
    t = (text or "").strip()
    if not t:
        return False
    return "?" in t or bool(_RE_QUESTION_START.search(t))


# A download request is an ACTION with a verb and an object, not a garbled
# question. Measured 27.11.2026 13:10 MSK: «скачай восьмой сезон Симпсонов»
# had no smart-home device noun, so `is_unrecognised_utterance` called it
# suspect STT and the room heard an apology while Hermes was downloading.
# The verb list is the observed imperative plus its ordinary infinitives;
# the object list keeps «скачай» alone out of this narrow route.
_RE_DOWNLOAD_VERB = re.compile(
    r"\b(скачай|скачать|скачивать|скачайте|загрузи|загрузить|загружать|"
    r"загрузите|качай|качать)\b",
    re.IGNORECASE,
)
_RE_DOWNLOAD_OBJECT = re.compile(
    r"\b(сезон\w*|сериал\w*|сери[яию]|фильм\w*|эпизод\w*|песн\w*|"
    r"альбом\w*|книг\w*|торрент\w*|кино)\b",
    re.IGNORECASE,
)


def is_download_request(text: str) -> bool:
    """True for «скачай <content>»-shaped requests handed up to Hermes.

    Guarded by BOTH a verb and a content word: a bare verb (or a question
    about downloading) is not this action and keeps its existing path.
    """
    t = normalise_download_verb(normalize_stt_verbs(text or "")).strip()
    if not t or is_question_shape(t):
        return False
    verb = _RE_DOWNLOAD_VERB.search(t)
    if not verb or not _RE_DOWNLOAD_OBJECT.search(t):
        return False
    # A negative immediately before the verb is an order NOT to download.
    # This is deliberately narrow: «не забудь скачать …» is still a request.
    before = t[:verb.start()].split()
    if before and before[-1].lower() in {"не", "нет"}:
        return False
    return True


def is_unrecognised_utterance(text: str) -> bool:
    """True when a fluent transcript carries NO intent we could act on.

    Measured 27.11.2026 10:15 MSK: Whisper wrote «так звали Пушкина» for
    «как звали Пушкина?» — real speech at rms 2813 / peak 26608, so every
    acoustic gate passed — and the classifier answered
    `complex_logic conf=0.0 reason=ambiguous`. No question mark, no leading
    question word, no device and no verb: the tool agent spent 120 s and said
    nothing. That is a SHAPE, not a word to repair: a question whose marker
    survived, a device phrase and any action verb all keep their old path.

    This predicate is deliberately text-only and cheap; the router combines it
    with the classifier verdict before upgrading the turn.
    """
    t = normalize_stt_verbs(text or "").strip()
    if not t or is_question_shape(t) or knowledge_question(t):
        return False
    if is_download_request(t):
        return False
    if _DEVICE_NOUN.search(t):
        return False
    for pat in (RE_ON, RE_OFF, RE_BRIGHTER, RE_DIMMER,
                RE_VACUUM_DOCK, RE_VACUUM_CLEAN, RE_TIMERS):
        if pat.search(t):
            return False
    for pat, _, _ in RE_MEDIA:
        if pat.search(t):
            return False
    return True


RE_BRIGHTER = re.compile(r"\b(ярче|яркость|светлее|прибавь свет)\b", re.IGNORECASE)
RE_DIMMER = re.compile(
    r"\b(тусклее|темнее|приглуши|убавь|уменьши свет|потемнее)\b", re.IGNORECASE
)
# Percent is captured, not just matched: the digit (clamped to 0..100 when
# stored) becomes args["brightness"] — see the light-set branch below.
RE_PCT = re.compile(r"(\d{1,3})\s*%")
# Vacuum "go back to the dock" vocabulary. resolve_action additionally
# requires an explicit vacuum word, so a stray «вернись»/«домой» alone can
# never trigger a device call.
RE_VACUUM_DOCK = re.compile(
    r"\b(на зарядку|в док|домой|подзарядк\w*|вернись)\b", re.IGNORECASE
)
RE_VACUUM_CLEAN = re.compile(
    r"\b(пылесос\w*|уборк\w*|прибери|прибрат\w*|убери пол|"
    r"уберет\w*|убирает\w*|убрат\w*|уберись|поубрат\w*|пыль)\b",
    re.IGNORECASE,
)
# An action verb alone is NOT a vacuum command: «убери робота со стола» is a
# person moving an object. A competing household device word vetoes the guess.
_OTHER_DEVICE_NOUN = re.compile(
    r"чайник|кофеварк|кафеварк|кофемашин|свет|ламп|штор|телевизор|"
    r"музык|плеер|колонк|розетк|утюг|кондиционер|обогревател",
    re.IGNORECASE,
)


def is_vacuum_request(text: str) -> bool:
    """Narrow gate for the L0.5 interception: a real cleaning/docking request.

    Measured 30.11.2026: the bare word «робот» in `_DEVICE_NOUN` made an
    ordinary statement («робот сломался») look like a verbless command and get
    the clarification sentence. This gate requires a vacuum ACTION, never just
    the device word.
    """
    t = normalize_stt_verbs(text or "")
    if is_question_shape(t):
        return False
    if RE_VACUUM_CLEAN.search(t) and not (
        _OTHER_DEVICE_NOUN.search(t)
        and not re.search(r"пылесос|робот", t, re.I)
    ):
        return True
    return bool(
        RE_VACUUM_DOCK.search(t)
        and re.search(r"пылесос|робот", t, re.I)
    )


def vacuum_preflight(text: str, area_hint: str) -> "ResolvedCall | None":
    """Pure L0.5 resolver: a vacuum command without involving the classifier."""
    if not is_vacuum_request(text):
        return None
    return resolve_action(text, area_hint)

# Timer/reminder vocabulary: meaningful only together with RE_OFF — that
# combination is what builds the cancel-all intent («выключи таймеры»).
RE_TIMERS = re.compile(r"\bтаймер\w*|\bнапоминан\w*|\btimer", re.IGNORECASE)
# Anchored at ^: only a LEADING announcement verb + audience is a broadcast.
# resolve_action strips this prefix with sub(count=1) and speaks the rest —
# «скажи всем что обед готов» -> message «что обед готов».
RE_BROADCAST = re.compile(
    r"^\s*(?:скажи|объяви|передай|позови)\s+(?:всем|всему дому|по дому)\b",
    re.IGNORECASE,
)
# Light-modulation matchers (checked BEFORE plain on/off — these commands
# have their own vocabulary and no on/off verb): RE_COLOR captures a hue
# stem (красн -> красный/красная), RE_WARM/RE_COOL cover colour TEMPERATURE
# («теплее/холоднее» -> 300 K / 500 K, i.e. Kelvin for a light, never a hue).
RE_COLOR = re.compile(
    r"\b(красн\w*|син\w*|зелен\w*|жёлт\w*|желт\w*|бел\w*|оранжев\w*|розов\w*|голуб\w*|фиолетов\w*)\b",
    re.IGNORECASE,
)
RE_WARM = re.compile(r"\b(тепл\w*|теплее|тёпл\w*)\b", re.IGNORECASE)
RE_COOL = re.compile(r"\b(холодн\w*|холоднее)\b", re.IGNORECASE)

# Russian colour stem -> HA colour name. Looked up with stem.startswith on
# the word RE_COLOR captured, so «красную»/«красная»/«красный» all -> "red"
# (the captured group is matched case-insensitively and lowered first).
COLOR_MAP = {
    "красн": "red",
    "син": "blue",
    "зелен": "green",
    "жёлт": "yellow",
    "желт": "yellow",
    "бел": "white",
    "оранжев": "orange",
    "розов": "pink",
    "голуб": "lightblue",
    "фиолетов": "purple",
}


@dataclass
class ResolvedCall:
    """One resolved easy_action — the complete input of app._execute_action.

    tool       -> HA MCP tool name (intent__*, light__*, vacuum__*,
                  assist_satellite__*).
    args       -> matcher slots (domain/name/area/brightness/color/
                  temperature); `area` holds the HA registry DISPLAY name
                  («Kitchen»), never the raw RU word.
    speak_ok   -> phrase to speak, but only after HA confirms the call.
    area_source-> "explicit" (named in the utterance) | "default" (taken
                  from the satellite stream) | "none" — lets the caller tell
                  a room the user said from one the router assumed.
    hint       -> spoken device stem ("свет"), used to locate the concrete
                  entity in the live registry when the blind domain+area
                  match fails (latin entity names, see ha_client).
    """

    tool: str
    args: dict = field(default_factory=dict)
    speak_ok: str = "Готово"
    area_source: str = ""  # "explicit" | "default" | "none"
    hint: str = ""  # spoken device word ("свет") — for registry target lookup


def _find_area(text: str, stream_name: str) -> tuple[str | None, str]:
    """(HA area display name or None, source) for the utterance.

    Priority: a room word in the text > the satellite's default room >
    no area at all. Returns the registry display name from ROOMS[names[0]],
    which is what the HA intent matcher accepts (RU aliases are incomplete).
    """
    m = RE_AREA.search(text)
    if m:
        key = m.group(1).lower()
        # RE_AREA may have appended \w* to the stem («кухонный»); startswith
        # maps the match back to the ROOMS key that produced it.
        for stem, names in ROOMS.items():
            if key.startswith(stem):
                return names[0], "explicit"
    default = STREAM_DEFAULT_AREA.get((stream_name or "").lower())
    if default:
        return default, "default"
    return None, "none"


def _find_thing(text: str) -> tuple[list[str] | None, str | None, str, str]:
    """-> (domain, name, lowered text, matched THING stem or "").

    First THING stem contained in the (lowered) text wins — dict order is
    the priority, and callers reuse the returned lowered text for their own
    regex checks instead of re-lowering.
    """
    low = text.lower()
    for stem, (domain, name) in THING.items():
        if stem in low:
            return domain, name, low, stem
    return None, None, low, ""


# Fallback noun list for the plain on/off branch: broader than THING (adds
# «освещение», «люстра», «насос» ...) and used for two things — refusing a
# bare «включи» with no device at all (escalate), and deriving the `hint`
# when THING had no stem to offer.
_DEVICE_NOUN = re.compile(
    r"свет|ламп|подсветк|штор|пылесос|чайник|розетк|телевизор|музык|кофеварк|"
    r"кафеварк|кофемашин|утюг|кондиционер|обогревател|освещени|люстр|жалюзи|насос|"
    r"коди|медиаплеер|плеер|колонк|кино|фильм|сериал|сери[юяи]|эпизод",
    re.IGNORECASE,
)

# --- Media transport -------------------------------------------------------
# HA's MCP server exposes TEN tools and not one of them is a media intent
# (tools/list, read live 03.10.2026), which is why «поставь его на паузу»
# ended in «не удалось»: the model had to invent intent__HassMediaPause.
# The SERVICES do exist (`media_player.media_pause`), so a media command is
# resolved here into a REST call instead: tool = "media__" + service, and
# app._execute_action sends it to /api/services. This is the fast path the
# same command used to lose 7 s and a turn to reach L2 for.
#
# Keys are HA service names — the same names smolagents-worker/ha_match.py
# accepts in media_control(action=…), and tests/test_hint_sync.py fails if
# the two tables drift.
MEDIA_SERVICES: dict[str, str] = {
    "media_pause": "media_pause",
    "media_play": "media_play",
    "media_play_pause": "media_play_pause",
    "media_stop": "media_stop",
    "media_next_track": "media_next_track",
    "media_previous_track": "media_previous_track",
    "volume_up": "volume_up",
    "volume_down": "volume_down",
    "volume_set": "volume_set",
    "volume_mute": "volume_mute",
}

# (regex, service, exclusive) triples, checked in order — the first match
# wins, so the specific phrases precede the loose ones. `exclusive` marks a
# word that can ONLY mean transport («пауза», «громче», «следующий трек»):
# it resolves even with no device noun, because «поставь ЕГО на паузу» names
# its target with a pronoun the registry can answer. Non-exclusive words
# («приглуши», «заглуши») are shared with the light/TV families and need an
# object.
# Media services whose bare form is RELATIVE to a listener rather than about a
# named player — the only ones where a camera's room must not stand in for the
# device. Transport verbs are not here: «пауза» said in a room means that room.
_MEDIA_RELATIVE = frozenset({
    "volume_up", "volume_down", "volume_mute", "volume_set",
})

RE_MEDIA: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    # RESUME FIRST. Measured 06.10.2026 20:10: «сними из паузы» resolved to
    # `media__media_pause` — the router PAUSED when the user asked it to unpause,
    # and then failed with `media_target_ambiguous_or_absent` because the player
    # was already paused and a pause has no target to move. Cause: `\bпауз\w*`
    # sits first, matches the bare stem in «паузы», and the loop breaks on the
    # first hit. Order IS the semantics here — every phrase that means "resume"
    # contains the word «паузы» and must therefore be matched before "pause".
    #
    # «с|из» because the user says both: the log has «сними из паузы» and
    # «сними с паузы гостиной», and the old pattern only allowed «с».
    (re.compile(r"\bпродолж\w*|\bвозобнов\w*|\bдоигр\w*|"
                r"\b(?:сними|убери|снимите)\s+(?:с|из)\s+паузы|"
                r"\b(?:снять|сня)\s+(?:с|из)\s+паузы|\bотмени\s+паузу",
                re.IGNORECASE),
     "media_play", True),
    (re.compile(r"\bпауз\w*|\bприостанов\w*|\bзамороз\w*", re.IGNORECASE),
     "media_pause", True),
    # «трек/песня» only, NOT «серию/эпизод»: those are LIBRARY items, and a
    # transport next_track on the wrong box is a wrong side effect — «включай
    # следующую серию "Темного зеркала" в гостиной» must go to L2's
    # media_search + media_play, with the room from the escalation context.
    (re.compile(r"\bследующ\w*\s+(трек|песн|композиц)|\bдальше\b|"
                r"\bпереключ\w*\s+трек", re.IGNORECASE),
     "media_next_track", True),
    (re.compile(r"\bпредыдущ\w*\s+(трек|песн|композиц)|\bназад\b",
                re.IGNORECASE),
     "media_previous_track", True),
    (re.compile(r"\bгромче\b|\bприбав\w*\s+(громкост|звук)", re.IGNORECASE),
     "volume_up", True),
    (re.compile(r"\bтише\b|\bубав\w*\s+(громкост|звук)|"
                r"\bуменьш\w*\s+(громкост|звук)", re.IGNORECASE),
     "volume_down", True),
    # «приглуши» is split off: on its own it is the HOUSE'S dimming verb
    # (RE_DIMMER handles it for lights), so it only means a player when an
    # object is named — hence exclusive=False.
    (re.compile(r"\bприглуш\w*", re.IGNORECASE), "volume_down", False),
    (re.compile(r"\bзаглуш\w*|\bвыключ\w*\s+звук|\bзвук\s+выключ|"
                r"\bmute", re.IGNORECASE), "volume_mute", False),
    (re.compile(r"\bвключ\w*\s+звук|\bразглуш\w*|\bзвук\s+включ|"
                r"\bunmute", re.IGNORECASE), "volume_mute", False),
    (re.compile(r"\bгромкост\w*|\bгромк\w*|\bvolume", re.IGNORECASE),
     "volume_set", True),
    (re.compile(r"\b(?:останов|стоп)\w*\s+(?:плеер|воспроизвод|музык|фильм|видео)",
                re.IGNORECASE), "media_stop", True),
)

# Any word that says «this sentence is about a player» — enough to keep the
# light/vacuum branches from claiming it and to accept a shared verb. The
# CONTENT words («серию», «эпизод») belong here because that is how the user
# asks for it: «Включай следующую серию "Темного зеркала в гостиной» cost an
# 11 s L2 round trip before anyone noticed the room held a player at all.
RE_MEDIA_NOUN = re.compile(
    r"коди|kodi|медиаплеер|медиа\s+плеер|плеер|колонк|телевизор|музык|"
    r"кино|фильм|сериал|сери[юяи]|эпизод|часть|трек|песн|воспроизвод|"
    r"передач[уаи]|ролик|клип",
    re.IGNORECASE,
)

# Device words that may travel as the registry hint. «трек»/«кино» are left
# out on purpose: they name WHAT is playing, not WHICH box, and a hint that
# matches no entity only narrows the pool wrongly.
RE_MEDIA_HINT = re.compile(
    r"коди|kodi|медиаплеер|медиа\s+плеер|плеер|колонк|телевизор", re.IGNORECASE,
)

# A volume level. Two spellings matter: «громкость 40» (the number sits right
# after the word and carries NO unit, which RE_PCT — the light branch's, «40%»
# only — cannot see) and «40 процентов».
RE_MEDIA_PCT = re.compile(
    r"\b(?:громкост\w*|громк\w*|уровень|volume)\D{0,12}?(\d{1,3})"
    r"|(\d{1,3})\s*(?:%|процент\w*)",
    re.IGNORECASE,
)

# What «включи/выключи <плеер>» means for a media_player. NOT HassTurnOn/Off:
# field check 03.10.2026 18:21, «Ну так найди её и включи» — the intent answered
# MatchFailedReason.INVALID_AREA for the RU room and then
# MatchFailedReason.ASSISTANT for `name='LE-zal'`, because the Kodi entities are
# NOT exposed to the voice assistant and the MCP server has no media intent at
# all. The transport services work regardless of Assist exposure, so «включи
# коди» is media_play and «выключи коди» is media_stop. Powering the BOX off is
# deliberately NOT `homeassistant.turn_off`: the box would sleep and no voice
# command could wake it again.
MEDIA_POWER_ON = "media_play"
MEDIA_POWER_OFF = "media_stop"

# Phrase to speak after a confirmed call. Kept short and TTS-shaped; the
# idempotent cases («уже на паузе») are decided from the live state in
# app._execute_media.
MEDIA_SPEAK: dict[str, str] = {
    "media_pause": "Поставила на паузу",
    "media_play": "Продолжаю",
    "media_play_pause": "Переключила",
    "media_stop": "Остановила",
    "media_next_track": "Следующий трек",
    "media_previous_track": "Предыдущий трек",
    "volume_up": "Сделала громче",
    "volume_down": "Сделала тише",
    "volume_set": "Поставила громкость",
    "volume_mute": "Выключила звук",
}

# Negated imperative ("не включи свет") — a wrong side-effect is the worst
# possible outcome, so escalate instead of guessing intent.
RE_NEGATION = re.compile(
    r"\b(?:не|только не|лишь не)\s+(?:пожалуйста\s+)?"
    r"(?:включи|включить|выключи|выключить|зажг|зажечь|погаси|погасить|"
    r"отключи|отключить|подними|поднять|опусти|опустить|запусти|сруби|сделай)\b",
    re.IGNORECASE,
)


def area_of(text: str, stream_name: str) -> tuple[str | None, str]:
    """Public `_find_area`: (HA area display name or None, source).

    app.py needs it to hand L2 the CANONICAL room name on every escalation:
    «гостиная» is not an HA area (it is `Living Room`), and passing the RU word
    straight to an intent answered MatchFailedReason.INVALID_AREA and cost the
    model a step it then spent guessing device names instead (field case
    03.10.2026 18:21).
    """
    return _find_area(text or "", stream_name)


def _turn_on_by_last_verb(t: str) -> bool:
    """Which on/off family a sentence carrying BOTH verbs asks for: the LAST one.

    Measured 16.11.2026 05:41 UTC in the living room. The utterance buffer keeps
    the wake word's tail in the pre-roll, so Whisper heard «компьютер» as an
    extra «включи свет» in front of the real command and wrote
    'включи свет выключи свет'. The old tie-break — `bool(RE_ON.search(t))`,
    "when both verb families appear, ON wins" — read the FIRST verb and
    answered «В гостиной уже включено.» to a command to switch the lamp OFF.

    Structure, not tuning: the buffer is [pre-roll] + [command], so the command
    is always the verb closest to the end of the transcript. A single-verb
    sentence is unaffected (the other family never matched), and measured STT
    mangles have already been repaired by `normalize_stt_verbs` before this
    runs.
    """
    on = [m.start() for m in RE_ON.finditer(t)]
    off = [m.start() for m in RE_OFF.finditer(t)]
    if not off:
        return True
    if not on:
        return False
    return on[-1] > off[-1]


def resolve_action(text: str, stream_name: str) -> ResolvedCall | None:
    """Map an imperative device command to an MCP intent tool. None = escalate.

    Returns a ResolvedCall only when EVERY required slot is known; returns
    None (caller escalates to L2) for an empty/negated command, a missing
    action verb, an unrecognizable device, an empty args dict, or a
    direction-only brightness request that would need the current value.

    Check order is significant: broadcast -> timers -> vacuum -> light
    modulation -> plain on/off, so a sentence matching several families
    resolves to the most specific intent.
    """
    t = normalize_stt_verbs(text)
    if not t:
        return None
    if RE_NEGATION.search(t):
        logger.info("negated command, escalate: %r", t[:80])
        return None

    area, area_src = _find_area(t, stream_name)

    # --- Broadcast (no area) ---
    if RE_BROADCAST.search(t):
        msg = RE_BROADCAST.sub("", t, count=1).strip(" ,.!:—")
        if msg:
            return ResolvedCall(
                "assist_satellite__HassBroadcast",
                {"message": msg},
                speak_ok="Передала",
                area_source=area_src,
            )
        return None

    # --- Cancel all timers ---
    if RE_TIMERS.search(t) and RE_OFF.search(t):
        args: dict = {}
        if area:
            args["area"] = area
        return ResolvedCall(
            "intent__HassCancelAllTimers", args,
            speak_ok="Выключила все таймеры", area_source=area_src,
        )

    # --- Vacuum ---
    if RE_VACUUM_DOCK.search(t) and re.search(
        r"пылесос|уборк|прибери", t, re.I
    ):
        args = {"domain": ["vacuum"]}
        if area:
            args["area"] = area
        return ResolvedCall(
            "vacuum__HassVacuumReturnToBase", args,
            speak_ok="Пылесос вернулся на зарядку", area_source=area_src,
        )
    if is_vacuum_request(t) and not RE_OFF.search(t):
        # Field regression 25.09.2026 («уберется на кухне»): in HassVacuumStart
        # the area slot filters by the vacuum's LOCATION, and the robot is
        # assigned to no room in HA -> MatchFailedReason.AREA every time.
        # A room NAMED in the utterance is the cleaning target — that is
        # HassVacuumCleanArea, where area is a service parameter and the
        # entity match does not depend on the robot's location. The stream's
        # default area is only a speaker-location hint (not the user's
        # cleaning target), so it keeps the old Start+area behaviour.
        if area and area_src == "explicit":
            # The cached map is the authority for WHICH rooms have a segment.
            # A room without one gets an honest refusal instead of a CleanArea
            # call that HA can never match (and a silent 90 s Hermes detour).
            if not vacuum_zones.has_zone(area):
                message = vacuum_zones.refusal_for(t, area) or (
                    f"У пылесоса нет зоны «{area}»."
                )
                return ResolvedCall(
                    "__refuse__", {"text": message}, speak_ok="", area_source=area_src,
                )
            return ResolvedCall(
                "vacuum__HassVacuumCleanArea", {"area": area},
                speak_ok="Запустила уборку", area_source=area_src,
            )
        args = {"domain": ["vacuum"]}
        if area:
            args["area"] = area
        return ResolvedCall(
            "vacuum__HassVacuumStart", args,
            speak_ok="Запустила уборку", area_source=area_src,
        )

    # --- Light set (color / temperature / brightness) ---------------------
    # Checked BEFORE the on/off verb requirement: modulation commands use
    # their own vocabulary ("сделай ярче", "приглуши", "покрась в красный").
    thing_domain, thing_name, _low, thing_stem = _find_thing(t)
    is_light = thing_domain == ["light"] or (
        thing_domain is None and re.search(r"свет|ламп|подсветк", t, re.I)
    )
    if is_light and (
        RE_BRIGHTER.search(t) or RE_DIMMER.search(t) or RE_COLOR.search(t)
        or RE_WARM.search(t) or RE_COOL.search(t)
    ):
        args = {"domain": ["light"]}
        if area:
            args["area"] = area
        if thing_name:
            args["name"] = thing_name
        pct = RE_PCT.search(t)
        if pct:
            args["brightness"] = max(0, min(100, int(pct.group(1))))
        cm = RE_COLOR.search(t)
        if cm:
            stem = cm.group(1).lower()
            for k, v in COLOR_MAP.items():
                if stem.startswith(k):
                    args["color"] = v
                    break
        elif RE_WARM.search(t):
            args["temperature"] = 300
        elif RE_COOL.search(t):
            args["temperature"] = 500
        # Direction without a concrete value ("сделай ярче") needs the current
        # brightness to compute a step — resolver is offline-safe, so escalate
        # instead of sending a no-op HassLightSet.
        if not any(k in args for k in ("brightness", "color", "temperature")):
            return None
        speak = "Сделала"
        if "brightness" in args:
            speak = f"Яркость {args['brightness']} процентов"
        elif "color" in args:
            speak = "Сменила цвет"
        return ResolvedCall(
            "light__HassLightSet", args, speak_ok=speak, area_source=area_src,
        )

    # --- Media transport (pause / tracks / volume) --------------------------
    # BEFORE the on/off branch on purpose: «выключи звук» matches RE_OFF, and
    # HassTurnOff cannot mute anything — the transport services must win.
    media_noun = bool(RE_MEDIA_NOUN.search(t))
    media_service, media_exclusive = "", False
    for pattern, service, exclusive in RE_MEDIA:
        if pattern.search(t):
            media_service, media_exclusive = service, exclusive
            break
    # «включи/выключи <плеер>» joins them: HassTurnOn/HassTurnOff CANNOT
    # control these entities (no media intent in MCP, and the Kodis are not
    # exposed to Assist — both proven in the field on 03.10.2026 18:21), so
    # it is media_play/media_stop. Only a media NOUN qualifies: a bare
    # «включи» stays with the light/vacuum intents.
    if (
        not media_service
        and media_noun
        and thing_domain == ["media_player"]
        and (RE_ON.search(t) or RE_OFF.search(t))
    ):
        # Direction follows the LAST verb (see _turn_on_by_last_verb): the wake
        # tail can put an «включи …» in front of the real «выключи …» command.
        media_service = MEDIA_POWER_ON if _turn_on_by_last_verb(t) else MEDIA_POWER_OFF
    # A device word from another family wins over any media reading:
    # «включи свет и поставь музыку» is not a media-only command, and half a
    # command is an escalation, never a partial side effect.
    if media_service and thing_domain and thing_domain != ["media_player"]:
        return None
    if media_service and not (media_exclusive or media_noun or thing_stem):
        # A shared verb with no object («приглуши», «заглуши», «стоп») — in
        # this house those are light/TV words; refuse to guess the device.
        if not re.search(r"громкост|звук", t, re.IGNORECASE):
            return None
    if media_service:
        if (
            area_src == "default"
            and not media_noun
            and not thing_stem
            and media_service in _MEDIA_RELATIVE
        ):
            # «громче» said in the kitchen satellite with no device word: the
            # default area is a speaker LOCATION, not a claim about which
            # player the user means.
            #
            # **Transport verbs keep it.** Measured 06.10.2026 20:10: a bare
            # «поставь на паузу» from the living-room camera reached the router as
            # `media__media_pause` with `args={'service_data': {}}` — no area at
            # all — so `_execute_media` guessed among four boxes and picked
            # `media_player.le_vlada`, and the user was asked where to pause. The
            # lights take the default area in the same breath
            # (`{'domain': ['light'], 'area': 'Living Room'}`), so the asymmetry
            # was in this branch alone. "Pause whatever is playing near me" is a
            # claim about exactly one player, which is the case the original
            # reasoning excludes.
            area, area_src = None, "none"
        args: dict = {}
        if area:
            args["area"] = area
        hint = thing_name or thing_stem
        if not hint:
            m = RE_MEDIA_HINT.search(t)
            hint = m.group(0) if m else ""
        service_data: dict = {}
        speak = MEDIA_SPEAK[media_service]
        if media_service == "volume_set":
            pct = RE_MEDIA_PCT.search(t)
            if not pct:
                return None  # «сделай громче»-less «поставь громкость»: escalate
            level = int(pct.group(1) or pct.group(2))
            service_data["volume_level"] = round(min(100, level) / 100.0, 2)
            speak = f"Громкость {level} процентов"
        elif media_service == "volume_mute":
            # RE_MEDIA maps the sound-on case to volume_mute as well; the flag
            # is what separates them, and «выключи звук» must not unmute.
            service_data["is_volume_muted"] = not bool(
                re.search(r"включ\w*\s+звук|разглуш|unmute", t, re.IGNORECASE))
            speak = ("Выключила звук" if service_data["is_volume_muted"]
                     else "Включила звук")
        args["service_data"] = service_data
        return ResolvedCall(
            f"media__{media_service}", args,
            speak_ok=speak, area_source=area_src, hint=hint,
        )

    # --- Need an action verb for plain on/off ---
    if not (RE_ON.search(t) or RE_OFF.search(t)):
        return None

    # --- Plain on/off ---
    # Tie-break: the LAST verb wins — see _turn_on_by_last_verb(). The old
    # "ON wins" read the wake word's tail that Whisper renders as an extra
    # «включи …» in front of the real command (measured 16.11.2026 05:41 UTC).
    turn_on = _turn_on_by_last_verb(t)
    if thing_domain is None and not _DEVICE_NOUN.search(t):
        # No recognizable device noun ("включи" alone) -> ambiguous -> escalate
        return None

    tool = "intent__HassTurnOn" if turn_on else "intent__HassTurnOff"
    args = {}
    if thing_domain:
        args["domain"] = thing_domain
    if thing_name:
        args["name"] = thing_name
    if area:
        args["area"] = area
    if not args:
        # No slot at all (device known only from _DEVICE_NOUN, no room, no
        # default area): a filterless call would toggle an arbitrary entity.
        return None
    # Spoken device word: used to locate the concrete entity in the live
    # registry when the blind domain+area match fails (latin entity names).
    hint = thing_name or thing_stem
    if not hint:
        dm = _DEVICE_NOUN.search(t)
        hint = dm.group(0) if dm else ""
    # «в первом коридоре»: the ordinal travels INSIDE the hint, because the
    # slots are HA matcher slots and a digit is not one of them. Dropped
    # before 02.10.2026, so «первый» and «второй» both moved corridor1 AND
    # corridor2 — find_action_targets reads the digit back and keeps only
    # the relay the user named.
    digit = ordinal_digit(t)
    if hint and digit:
        hint = f"{hint} {digit}"
    return ResolvedCall(
        tool, args,
        speak_ok="Включила" if turn_on else "Выключила",
        area_source=area_src,
        hint=hint,
    )


# --- Escalation hint: near-miss device words --------------------------------
# Field case 28.09.2026 («Выключи кашеварку»): one corrupted word made
# resolve_action bail out, and L2 received the bare utterance — it guessed a
# name, HA answered MatchFailedError, the honesty veto corrected the lie and
# the turn was lost (1 of 5 turns of that dialogue). resolve_action itself
# must stay conservative (a fuzzy match may NOT pick a device on its own), so
# the hint below does the opposite: it TELLS L2 what the unknown word most
# probably means and lets the model — which sees the whole utterance plus the
# dialogue history — decide whether to use it.
#
# Narrow by construction, all four guards must pass:
#   * a command verb is present (a question/state gets no nudge to act);
#   * _DEVICE_NOUN does not match — i.e. the exact branch that made
#     resolve_action return None ("no recognizable device noun");
#   * no negation («не выключи кофеварку» must never be nudged toward an
#     action the user explicitly refused);
#   * no candidate that the dictionary already knows (then the fast path
#     failed for a verb/slot reason, not because the device is unknown).
_HINT_THRESHOLD = 0.70  # difflib ratio; «кашеварк» vs «кофеварк» = 0.75

# Verbs, pronouns and fillers — words that can never name a device. Matched
# against a whole token, so «выключи» is dropped while «кашеварку» survives.
_RE_HINT_STOP = re.compile(
    r"^(?:включ\w*|выключ\w*|зажг\w*|зажечь|погас\w*|отключ\w*|подними|поднять|"
    r"опусти|опустить|сдела\w*|постав\w*|убери|убрать|запусти|запустить|"
    r"пожалуйста|давай|просто|будто|может|чтоб|"
    r"это|эта|этот|эти|её|ее|он|она|они|оно|тот|та|те|то|"
    r"вс[её]|весь|вся|мой|моя|мо[её]|наш|наша|сам|сама|"
    r"такой|такая|здесь|там|сейчас|пока|потом|ну|же|бы|ли|что|как)$",
    re.IGNORECASE,
)

# Every word the hint may match against -> the name to hand to ha_action.
# Both spellings matter: the stem («кофеварк») catches inflected forms, the
# exact name («кофеварка») is what makes a heavily corrupted word still line
# up («криварка» scores 0.706 against the name but only 0.667 against the
# stem — i.e. it would lose its hint without this).
_HINT_VOCAB: list[tuple[str, str]] = list(
    dict.fromkeys(
        pair
        for stem, (_domain, name) in THING.items()
        for pair in ((stem, name or stem), ((name or stem), name or stem))
    )
)
for _extra in ("освещени", "люстр", "насос"):
    _HINT_VOCAB.append((_extra, _extra))


def _hint_candidates(text: str) -> list[str]:
    """Words of the utterance that may still be a (misheard) device name.

    Filters: >= 5 chars (short words match stems too easily), stop words,
    action verbs (RE_ON/RE_OFF) and room words (RE_AREA) — all of them were
    already understood by the fast path, so they cannot be the unknown noun.
    """
    out: list[str] = []
    for w in re.findall(r"[а-яё]+", text.lower()):
        if len(w) < 5 or _RE_HINT_STOP.match(w):
            continue
        if RE_ON.match(w) or RE_OFF.match(w) or RE_AREA.match(w):
            continue
        out.append(w)
    return out


def _hint_norm(word: str) -> str:
    """Lowercase + ё→е + ONE case ending dropped («кашеварку» -> «кашеварк»).

    One character only: Russian endings can be longer («-ому», «-ями»), but
    stripping more would turn a device into a different device — and the
    fuzzy step only needs the noun stem to line up.
    """
    w = word.lower().replace("ё", "е")
    if w.endswith("ь"):
        return w[:-1]
    if len(w) > 4 and w[-1] in "аяыеиоуюе":
        return w[:-1]
    return w


def _hint_sim(a: str, b: str) -> float:
    """Best difflib ratio of the raw and the de-inflected spellings."""
    best = SequenceMatcher(None, a, b).ratio()
    na, nb = _hint_norm(a), _hint_norm(b)
    if (na, nb) != (a, b):
        best = max(best, SequenceMatcher(None, na, nb).ratio())
    return best


def device_hint_from(text: str, max_words: int = 3) -> str:
    """The DEVICE a previous turn talked about, with its verb removed.

    Exists because a follow-up carries the action but not the target: «включи
    свет» then «а теперь выключи» leaves `resolve_action` with a verb and nothing
    to apply it to, so it returns None and the turn escalates. Measured 05.10.2026:
    the user said exactly that and the router answered `resolver_ambiguous`
    after 6 s of L2 — the dialogue looks broken because the room does not
    remember what it was just talking about.

    Only the noun survives. Appending the whole previous text instead is unsafe
    and was measured to be: `resolve_action("а теперь выключи включи свет")`
    returns **HassTurnOn**, because the resolver scans for any verb and finds
    «включи» in the borrowed text. The verb is the part we must NOT inherit; the
    device is the part we must.

    Returns "" when there is nothing noun-shaped to take, which is the case for
    «включи» on its own and for a turn that named no device.
    """
    t = (text or "").strip().lower()
    if not t:
        return ""
    # Drop a leading action/filler prefix: «а теперь выключи свет» -> «свет».
    # Repeated, because the fillers stack: «а теперь выключи» has two of them and
    # a single pass stripped only «а», leaving «теперь» as the device.
    t = re.sub(
        r"^(?:\s*(?:и|а|ну|так|теперь|да|вот|"
        r"пожалуйста|please)\b[\s,]*)+",
        "",
        t,
        flags=re.IGNORECASE,
    )
    for rx in (RE_ON, RE_OFF, RE_BRIGHTER, RE_DIMMER):
        t = rx.sub(" ", t, count=1)
    t = re.sub(r"\b(?:в|во|на|у|для|мне|мне\s+пожалуйста|все|всё|там|тут)\b", " ", t)
    t = re.sub(r"[^\w\s-]", " ", t).strip()
    words = [w for w in t.split() if w]
    if not words or len(words) > max_words:
        return ""
    return " ".join(words)


def unresolved_hint(text: str) -> str:
    """RU hint for L2 when the fast path could not name the device, else "".

    Returned text is a suggestion, never an instruction: it names the
    near-miss and says what to do ONLY IF that is what the user meant, so a
    wrong guess costs L2 one wasted call instead of a wrong side effect.
    Pure and offline (no registry access) — see tests/test_router_resolution.
    """
    t = (text or "").strip()
    if not t:
        return ""
    if not (RE_ON.search(t) or RE_OFF.search(t)):
        return ""  # not an on/off command: no device is being requested
    if _DEVICE_NOUN.search(t):
        return ""  # the dictionary knows a device word: failed for another reason
    if RE_NEGATION.search(t):
        return ""  # user refused the action: never nudge toward it
    cands = _hint_candidates(t)
    if not cands:
        return ""  # pronoun/room only («выключи её») — history, not a name guess
    for c in cands:
        if any(needle in c for needle, _name in _HINT_VOCAB):
            return ""  # the dictionary already knows this word
    best_cand, best_name, best_r = "", "", _HINT_THRESHOLD
    for c in cands:
        for needle, name in _HINT_VOCAB:
            r = _hint_sim(c, needle)
            if r > best_r:
                best_cand, best_name, best_r = c, name, r
    if not best_cand:
        return ""
    return (
        f"Слово «{best_cand}» не распознано — вероятно, STT его исказил. "
        f"Похожее устройство: «{best_name}». Если это оно, вызывай ha_action "
        f"с точным именем «{best_name}»."
    )


# --- General knowledge questions --------------------------------------------
#
# Measured 12.11.2026, the 08:51 kitchen turn «Сколько будет город из трех»
# (STT mangle of «корень из трех»): resolve_query has no answer for it, the
# fallback escalated to complex_logic, and the tool agent burned 161.5 s / 6
# steps / 69k tokens hunting a phantom media title «Три города» in the Kodi
# library before WORKER_TIMEOUT killed the turn — the honest «не поняла»
# arrived 41 s AFTER the turn was closed, and the progress heartbeats had
# suppressed the apology, so the room said nothing at all. The same question
# mangled differently («только будет корень трех», 11.11 18:54 corridor) went
# low_confidence(0.19) -> complex_logic -> 343 s / 16 steps / three parse
# failures -> NOTHING. Hermes answers «что такое корень из трех» in one
# sentence; the ladder simply had no step that led there.
#
# This is a WHITELIST, not a classifier: only the question classes OBSERVED
# falling into the L2 trap are routed to the chat brain (same rule as
# normalize_stt_verbs — no measured spelling, no repair). Everything else
# keeps the current escalation, so a state query the resolver has not grown
# yet still reaches L2 and its tools.
#
# Guards, both because the chat brain cannot see the house:
#  * time/date/weather words — «сколько будет времени» is a CLOCK question
#    and get_datetime answers it correctly today; handing it to Hermes would
#    be a regression (an LLM does not know the time);
#  * device/state nouns — «Сколько выключателей в нашей гостиной» (11.11
#    12:44) is an L2/ha_read turn: only the registry can count the switches.
#    «процент» is deliberately NOT in the positive list: «сколько процентов
#    заряда», «прибавь яркость на 20 процентов» are home questions/actions.
RE_KNOWLEDGE = re.compile(
    r"\b(?:что|кто)\s+так[ао][йе]\b"          # «что такое корень из трех»
    r"|\bсколько\s+(?:будет|составит)\b"       # «сколько будет корень из трех»
    r"|\b(?:корень|квадрат|куб|степен|синус|косинус|тангенс|логарифм"
    r"|процент|умнож|подели|раздели|плюс|минус)\w*\b",
    re.IGNORECASE,
)
RE_HOME_QUESTION = re.compile(
    r"\b(?:времени?|час[аов]|дат\w*|числ\w*|месяц\w*|год[ау]?|дн\w*|день|"
    r"сегодня|завтра|погод\w*|градус\w*|температур\w*|"
    r"выключател\w*|розетк\w*|датчик\w*|сенсор\w*|реле)\b",
    re.IGNORECASE,
)


def knowledge_question(text: str) -> bool:
    """True when the utterance is general knowledge / math the HA ladder
    (resolve_query -> complex_logic) can never answer and the chat brain
    (Hermes) should own. Pure and offline. The device-noun guard is inside
    so a caller cannot forget it: a sentence about a device is a HOME
    question even when it wears a knowledge shape."""
    t = (text or "")
    if not t:
        return False
    if _DEVICE_NOUN.search(t):
        return False  # a home question («сколько процентов заряда пылесоса»)
    if RE_HOME_QUESTION.search(t):
        return False  # time/date/weather/state: the ladder owns these today
    return bool(RE_KNOWLEDGE.search(t))


# --- Queries ----------------------------------------------------------------

# Query regexes: they pick the ANSWER SOURCE, not a tool. The captured kind
# decides which backend app.py talks to (HA datetime tool / open-meteo /
# live registry), and `entity_hint` is always a RU stem — ha_client._HINT_LAT
# expands it to the latin fragments that exist in entity_ids.
RE_TEMP = re.compile(
    r"\b(температур\w*|градус\w*)\b", re.IGNORECASE
)
RE_HUMID = re.compile(r"\b(влажност\w*|влажно)\b", re.IGNORECASE)
RE_BATT = re.compile(r"\b(заряд\w*|батаре\w*)\b", re.IGNORECASE)
# Two shapes: the yes/no form («включён ли свет») and the what-is-playing
# form («что сейчас играет») — both resolve to a registry state read.
RE_STATE_Q = re.compile(
    r"\b(включ[её]н|горит|работает|открыт|открыта|занят|активен|запущен|играет)\s+ли\b"
    r"|^\s*(?:а\s+)?что\s+(?:с\s+)?(?:сейчас\s+)?(?:играет|включено|идёт|идет)",
    re.IGNORECASE,
)
# Status phrasing about a NAMED device: «что там с нашим пылесосом?»,
# «что у нас с роботом?», «что с чайником», «чего с роботом?», «как пылесос?».
# The optional fillers (там/у нас/у тебя/вообще/в целом) are a chain, not a
# single slot: «что у нас с роботом?» (29.09.2026, 14:17) matched NONE of the
# earlier spellings, escalated to L2 and got a fabricated answer — 0.3 s of
# deterministic registry lookup instead. The second branch requires the
# question mark: STT keeps it, and without it «как включить свет» would read
# as a status question. Only ever consulted together with a THING match (see
# resolve_query), so «как дела?»/«привет» still escalate.
RE_STATUS_Q = re.compile(
    r"\b(?:что|чего)\s+(?:там\s+|нового\s+|у\s+нас\s+|у\s+тебя\s+|"
    r"вообще\s+|в\s+целом\s+)*(?:с|со)\b"
    r"|\bкак\s+(?:наш\w*|мой\w*|он|она|оно|сейчас)?\s*[\wа-яё-]+\s*\?",
    re.IGNORECASE,
)
# --- Kitchen scale (ESP32, 192.168.22.123) --------------------------------
# Narrow phrasings for the two step-1 commands. The device noun guard below is
# what keeps «сколько весит пылесос» out of this route: a weight word alone is
# not enough when the sentence names something else in the house. The
# optional «это» between «сколько» and «весит» is from the field: Whisper
# wrote «Сколько это весит?» on 22.11.2026 and the adjacency-only regex sent
# the turn to L2, which has no scale tool and never said the weight.
RE_SCALE_WEIGHT_Q = re.compile(
    r"\b(?:сколько\s+(?:это\s+)?(?:весит|весят|весов)|какой\s+вес|вес\s+на\s+весах"
    r"|что\s+показыва(?:ет|ют)\s+весы|сколько\s+грамм\w*)\b",
    re.IGNORECASE,
)
RE_SCALE_TARE = re.compile(
    r"\b(?:обнули(?:ть)?|тарируй(?:те)?|тарировать|сбросить|сбрось)\b.*\bвес"
    r"|\bвесы\s+в\s+ноль\b|\bсделай\s+тару\b",
    re.IGNORECASE,
)
# «обнулились» / «обнулились ты» / «обнулились ли» are what Whisper actually
# wrote for «обнули весы» on 23.11.2026 (09:37, 09:43, 10:29 — kitchen). They
# stand alone — no «вес» word follows — and are a PAST/reflexive form, i.e. the
# same shape as a state question. Kept separate from the imperative forms so
# the question gate can refuse «весы обнулились?» without losing the commands.
RE_SCALE_TARE_MANGLE = re.compile(r"\bобнулились\b", re.IGNORECASE)


# A percentage of what is on the scale (23.11.2026 18:09, kitchen: "посчитай
# два процента от того что на весах"). The weight word must be in the phrase:
# "два процента от заряда пылесоса" is a different device and stays with L2.
_RU_SCALE_NUMBERS = {
    "ноль": 0, "один": 1, "два": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90, "сто": 100,
}
_RE_SCALE_NUMBER = "|".join(sorted(_RU_SCALE_NUMBERS, key=len, reverse=True))
RE_SCALE_PERCENT = re.compile(
    rf"\b(\d{{1,3}}|{_RE_SCALE_NUMBER})\s*(?:%|процент\w*)\s*"
    r"(?:от\s+)?(?:того\s+)?(?:что\s+)?(?:на\s+)?(?:весах|веса|весов|вес)\b",
    re.IGNORECASE,
)


@dataclass
class ScaleCall:
    """A deterministic scale command: kind is "weight", "tare" or "percent"."""

    kind: str
    percent: float = 0.0


def resolve_scale(text: str) -> ScaleCall | None:
    """Recognise only the supported scale commands; no network, no LLM."""
    t = (text or "").strip()
    if not t:
        return None
    if RE_SCALE_TARE.search(t):
        return ScaleCall("tare")
    # The past-tense mangle is a command only when nobody is asking about the
    # scale. «весы обнулились?» is a question about its state, not an order to
    # press Zero; the imperative forms above keep their old behaviour.
    if not is_question_shape(t) and RE_SCALE_TARE_MANGLE.search(t):
        return ScaleCall("tare")
    m = RE_SCALE_PERCENT.search(t)
    if m:
        token = m.group(1).lower()
        pct = float(token) if token.isdigit() else _RU_SCALE_NUMBERS.get(token)
        if pct is not None and 0 <= pct <= 100:
            return ScaleCall("percent", pct)
    if RE_SCALE_WEIGHT_Q.search(t) and not _DEVICE_NOUN.search(t):
        return ScaleCall("weight")
    return None


@dataclass
class CalcCall:
    """A deterministic arithmetic question, already evaluated in L1."""

    value: float


# --- NVR (cameras, faces, watch tasks) -------------------------------------
# The NVR's MCP face catalog is Latin (Alexander, Marina, Vladislava) while the
# house speaks Russian: without this mapping the tool answers «человека
# «Марина» нет в справочнике лиц» about a person it knows perfectly well.
# Trailing \b matters: «марин[ауеи]» without it also matches «маринад», and
# «влад[ауеи]» matches «владелец».
_PERSON_ALIASES = (
    (re.compile(r"\bсаш[ауеи]\b|\bсашей\b|\bалександр\w*", re.I), "Alexander"),
    (re.compile(r"\bмарин[ауеи]\b|\bмариной\b", re.I), "Marina"),
    (re.compile(r"\bвлада\b|\bвладу\b|\bвлады\b|\bвладой\b|\bвладислав\w*", re.I), "Vladislava"),
)
RE_NVR_NOT_ALONE = re.compile(r"\bне\s+(?:одна|один|сам|сама)\b|\bс\s+кем-то\b", re.I)
RE_NVR_WATCH = re.compile(
    r"\b(?:предупреди|предупредить|сообщи)\b.*\b(?:если|когда)\b"
    r"|\b(?:поставь|создай)\s+наблюдение\b|\bследи\s+за\b|\bнаблюдай\s+за\b",
    re.I,
)
RE_NVR_WATCH_LIST = re.compile(r"\b(?:какие|что\s+за|мои|список)\b.*\bнаблюдени", re.I)
RE_NVR_WATCH_CANCEL = re.compile(r"\b(?:убери|отмени|удали)\b.*\bнаблюдени", re.I)
RE_NVR_PERSON_Q = re.compile(
    r"\b(?:где|когда|во\s+сколько|в\s+какое\s+время)\b"
    r"|\b(?:приходил\w*|приш(?:ёл|ла)|появлял\w*)\b",
    re.I,
)
RE_NVR_ARCHIVE = re.compile(r"\b(?:найди|поищи|ищи|поиск)\b[^.]*\bархив\w*", re.I)
RE_NVR_EVENTS = re.compile(
    r"\b(?:что\s+(?:было|происходило|произошло|случилось)|какие\s+события)\b", re.I
)
RE_NVR_EVENTS_YESTERDAY = re.compile(r"\bвчера\b", re.I)
RE_NVR_WHO = re.compile(
    r"(?<![\w-])кто(?![\w-]).*\b(?:дома|был[аи]?|приходил\w*|заходил\w*|приш[её]л\w*)\b",
    re.I,
)
RE_NVR_SHOW = re.compile(r"\bпокажи\b", re.I)
RE_NVR_CALL = re.compile(
    r"\b(?:позвони|позвоните|позвонить|набери|наберите|набрать|вызови|вызовите|вызвать)\b",
    re.I,
)
# Whisper writes the imperative as a past tense («позвонил на балкон»,
# 23.12.2026). Accepted only when the phrase is not a question about a call.
RE_NVR_CALL_PAST = re.compile(r"\bпозвонил[аи]?\b", re.I)
RE_NVR_CALL_QUESTION = re.compile(r"\b(?:кто|когда|куда|зачем|почему)\b", re.I)
RE_NVR_ANSWER = re.compile(
    r"\b(?:возьми|подними|сними|бери)\s+трубк|\bответь\s+на\s+звонок|\bприми\s+звонок",
    re.I,
)
RE_NVR_CLIP = re.compile(r"\bзапис(?:ь|и|ью|ей)\b|\bклип\w*|\bвидео\b|\bролик\w*", re.I)
# Russian room words -> NVR camera names (the same names go2rtc uses).
_ROOM_ALIASES = (
    (re.compile(r"\bкухн\w*", re.I), "kitchen"),
    (re.compile(r"\bгостин\w*", re.I), "livingroom"),
    (re.compile(r"\bприхож\w*", re.I), "entrance1"),
    (re.compile(r"\bкоридор\w*", re.I), "camera-corridor1"),
    (re.compile(r"\bбалкон\w*", re.I), "balcony"),
    (re.compile(r"\bкладовк\w*", re.I), "pantry"),
)


@dataclass
class NvrCall:
    """A deterministic NVR request: kind is person | watch | watch_list |
    watch_cancel | archive | events.

    person    -> canonical NVR face name (Alexander, Marina, Vladislava);
    not_alone -> the phrase asked for «не одна», which watch cannot detect;
    query     -> free text handed to archive_search;
    camera/day-> room and period for events_list.
    """

    kind: str
    person: str = ""
    not_alone: bool = False
    query: str = ""
    camera: str = ""
    day: str = "today"


def _nvr_person(text: str) -> str:
    for rx, name in _PERSON_ALIASES:
        if rx.search(text):
            return name
    return ""


def _nvr_room(text: str) -> str:
    for rx, name in _ROOM_ALIASES:
        if rx.search(text):
            return name
    return ""


def resolve_nvr(text: str) -> NvrCall | None:
    """Recognise NVR questions and watch requests; no network, no LLM.

    Watch forms are checked BEFORE person questions: «предупреди меня если
    марина пришла» also contains a person and a past-tense arrival verb.
    """
    t = (text or "").strip()
    if not t:
        return None
    if _DEVICE_NOUN.search(t):
        return None
    archive = RE_NVR_ARCHIVE.search(t)
    if archive:
        query = t[archive.end():].strip(" ,.!?:;")
        if query:
            return NvrCall("archive", query=query)
    if RE_NVR_EVENTS.search(t):
        room = _nvr_room(t)
        if room:
            return NvrCall(
                "events", camera=room,
                day="yesterday" if RE_NVR_EVENTS_YESTERDAY.search(t) else "today",
            )
    if RE_NVR_WHO.search(t):
        return NvrCall(
            "who", camera=_nvr_room(t),
            day="yesterday" if RE_NVR_EVENTS_YESTERDAY.search(t) else "today",
        )
    if RE_NVR_SHOW.search(t):
        room = _nvr_room(t)
        if room:
            return NvrCall(
                "clip" if RE_NVR_CLIP.search(t) else "snapshot", camera=room
            )
        person = _nvr_person(t)
        if person:
            return NvrCall("person_show", person=person)
    call_request = bool(RE_NVR_CALL.search(t)) or (
        bool(RE_NVR_CALL_PAST.search(t))
        and not RE_NVR_CALL_QUESTION.search(t)
    )
    if call_request:
        room = _nvr_room(t)
        if room:
            return NvrCall("call", camera=room)
    if RE_NVR_ANSWER.search(t):
        return NvrCall("answer", camera=_nvr_room(t))
    person = _nvr_person(t)
    not_alone = bool(RE_NVR_NOT_ALONE.search(t))
    if person and RE_NVR_WATCH_CANCEL.search(t):
        return NvrCall("watch_cancel", person=person)
    if RE_NVR_WATCH_LIST.search(t):
        return NvrCall("watch_list", person=person)
    if person and RE_NVR_WATCH.search(t):
        return NvrCall("watch", person=person, not_alone=not_alone)
    if person and RE_NVR_PERSON_Q.search(t):
        return NvrCall("person", person=person)
    return None


def resolve_calc(text: str) -> CalcCall | None:
    """Only a parseable expression. Everything else keeps its old route.

    Called AFTER `resolve_scale`, so a percentage of the scale reading stays
    on the scale route; before the classifier, so no LLM ever sees the maths.
    """
    value = calc.evaluate(text)
    return CalcCall(value) if value is not None else None


RE_TIME_Q = re.compile(
    # «сколько времени» is how the question is actually asked — measured
    # 05.10.2026 22:14, the user said «Сколько времени?» and it went to L2 for
    # 4 s, while «который час» answered in 0.26 s. Both mean the same thing and
    # the second one was in the list; the first is the more common phrasing and
    # was simply missing.
    r"\b(который час|какое (?:сейчас )?время|какое (?:сегодня )?число|какая дата"
    r"|дата сегодня|сколько (?:сейчас )?времени|времени сколько|час сколько"
    r"|какой (?:сегодня )?день(?: недели)?)\b",
    re.IGNORECASE,
)
RE_WEATHER_Q = re.compile(r"\bпогод\w*|улице\s+(?:жарко|холодно)", re.IGNORECASE)

# 26.11.2026, user's decision: a bare clock question gets ONLY hours/minutes
# (24-hour form), a bare date question gets ONLY day/month/year. Asking both
# keeps the combined answer. These are narrower than RE_TIME_Q, which also
# covers the combined phrasings.
RE_TIME_ONLY_Q = re.compile(
    r"\b(?:сколько\s+(?:сейчас\s+)?времени|времени\s+сколько|час\s+сколько"
    r"|который\s+час|какое\s+(?:сейчас\s+)?время)\b",
    re.IGNORECASE,
)
RE_DATE_ONLY_Q = re.compile(
    r"\b(?:какое\s+(?:сегодня\s+)?число|какая\s+дата|дата\s+сегодня)\b",
    re.IGNORECASE,
)
# 26.11.2026: the weekday is already in the HA clock payload, so this is a
# lower-level answer, not a knowledge question for Hermes. It used to fall
# through to complex_logic, where the worker answered nothing at all.
RE_DAY_OF_WEEK_Q = re.compile(
    r"\b(?:какой\s+(?:сегодня\s+)?день(?:\s+недели)?|день\s+недели\s+какой)\b",
    re.IGNORECASE,
)


@dataclass
class ResolvedQuery:
    """One resolved easy_query — the input of the app.py easy_query branch.

    kind       -> "datetime" (HA llm__GetDateTime), "weather" (open-meteo
                  hybrid chain) or "state" (live registry lookup).
    args       -> optional matcher slots for the state read: domain/name/
                  area, with `area` again the HA registry display name, plus
                  `label` — a RU device word («пылесос») that describe_entity
                  speaks instead of the latin friendly name.
    entity_hint-> RU stem handed to ha_client.find_entity() for the
                  bilingual (RU stem -> latin entity) match.
    """

    kind: str  # "datetime" | "state" | "weather"
    args: dict = field(default_factory=dict)
    entity_hint: str = ""
    # datetime only: "time" / "date" / "all" — which part of the HA clock
    # payload the user actually asked for. "all" is the historical answer.
    mode: str = "all"


def resolve_query(text: str, stream_name: str) -> ResolvedQuery | None:
    """Classify an easy_query utterance -> ResolvedQuery, or None = escalate.

    Order matters: datetime first (unambiguous phrasing), then weather —
    but only when the question carries NO temperature word, otherwise a
    mixed «градусы и погода» question would be answered from the forecast
    instead of the sensor — then the sensor/state families.
    Returns None for an empty input or a phrasing none of the regexes
    cover; app.py then escalates to complex_logic.
    """
    t = (text or "").strip()
    if not t:
        return None

    # datetime: HA-side clock, no slots to fill. A bare clock or date question
    # answers only that part; asking both keeps the full phrase.
    if RE_TIME_Q.search(t):
        want_time = bool(RE_TIME_ONLY_Q.search(t))
        want_date = bool(RE_DATE_ONLY_Q.search(t))
        want_weekday = bool(RE_DAY_OF_WEEK_Q.search(t))
        chosen = [name for name, want in (("time", want_time), ("date", want_date),
                                          ("weekday", want_weekday)) if want]
        mode = chosen[0] if len(chosen) == 1 else "all"
        return ResolvedQuery("datetime", mode=mode)

    # Weather only if no temperature word (see docstring).
    if RE_WEATHER_Q.search(t) and not RE_TEMP.search(t):
        return ResolvedQuery("weather")

    # The area *source* is irrelevant for queries (nothing is toggled).
    area, area_src = _find_area(t, stream_name)
    device_room_named = area_src != "default"
    thing_domain, thing_name, _low, thing_stem = _find_thing(t)

    # Sensor reads: domain=sensor (+ room when known); the RU stem travels
    # in entity_hint and ha_client.find_entity() does the bilingual lookup.
    if RE_TEMP.search(t):
        args: dict = {"domain": ["sensor"]}
        if area:
            args["area"] = area
        return ResolvedQuery("state", args, entity_hint="температур")
    if RE_HUMID.search(t):
        args = {"domain": ["sensor"]}
        if area:
            args["area"] = area
        return ResolvedQuery("state", args, entity_hint="влажн")
    if RE_BATT.search(t):
        args = {"domain": ["sensor"]}
        # A DEVICE is named: the satellite's default room is where the SPEAKER
        # stands, not where the device stands. Keeping it made the kitchen
        # answer «Пылесос: 24,1 градусов» from the room thermometer (23.11).
        # An explicitly named room stays a hard constraint.
        if area and (device_room_named or not thing_stem and not thing_name):
            args["area"] = area
        # «сколько заряда у робота» (29.09.2026): the METRIC alone matches
        # every battery in the house and find_entity returns the first one
        # in registry order — the phone («SM-A546E Battery level: 33
        # процентов» answered for the robot). The device word travels in
        # `device`, and find_entity() then competes only inside it.
        # `label` says WHAT is being read: without it the head of the
        # phrase falls back to the latin friendly name.
        if thing_stem or thing_name:
            args["device"] = thing_name or thing_stem
        args["label"] = thing_name or thing_stem or "заряд"
        # find_entity() returns None when the named device has no such
        # reading (it refuses to borrow another device's number — «Чайник:
        # 33 процентов» would be that borrowing). The generic «не нашла
        # такого устройства» would be wrong too: the device is known, the
        # READING is what does not exist, so say exactly that.
        args["missing"] = (
            "Данных о заряде этого устройства в Home Assistant нет."
            if (thing_stem or thing_name)
            else "Данных о заряде в Home Assistant нет."
        )
        return ResolvedQuery("state", args, entity_hint="заряд")

    # Status question about a NAMED device («что там с нашим пылесосом?»):
    # THING already resolved the noun to a domain, so this is a registry
    # state read in ~1 s instead of an L2 escalation. Field case 29.09.2026:
    # the phrasing fell through to None, the free model was asked instead
    # and invented «работает, заряда 45 %» while HA reported `docked` (and
    # has no battery attribute for that vacuum at all) — 20 s of latency for
    # a lookup this branch does deterministically.
    if thing_domain and RE_STATUS_Q.search(t):
        args = {"domain": thing_domain}
        if thing_name:
            args["name"] = thing_name
        if area:
            args["area"] = area
        # RU stem («пылесос») rather than the domain: ha_client._HINT_LAT
        # expands it to vacuum/roborock/robot, and describe_entity() speaks
        # it back instead of the latin «Roborock Robot».
        args["label"] = thing_name or thing_stem
        return ResolvedQuery(
            "state", args, entity_hint=thing_stem or thing_name or thing_domain[0]
        )

    if RE_STATE_Q.search(t):
        args = {}
        if thing_domain:
            args["domain"] = thing_domain
        if thing_name:
            args["name"] = thing_name
        if area:
            args["area"] = area
        # A playback question with a ROOM and no device word is about the
        # players of that room: the media default used to sit behind
        # `if not args`, so «что сейчас играет в гостиной» carried the area
        # alone and answered «Не нашла такого устройства» about a TV that was
        # playing (field check 03.10.2026).
        if (
            not thing_domain
            and re.search(r"играет|воспроизвод|музык|фильм|сериал|показ", t, re.I)
        ):
            args["domain"] = ["media_player"]
        if not args:
            # "что сейчас играет" with no named device: default to the
            # media domain rather than escalating a very common query.
            if re.search(r"играет|воспроизвод|музык", t, re.I):
                args = {"domain": ["media_player"]}
            else:
                return None
        hint = thing_name or (thing_domain[0] if thing_domain else "media_player")
        return ResolvedQuery("state", args, entity_hint=hint)

    return None


# ---------------------------------------------------------------------------
# datetime_phrase: the «Сколько времени?» answer, spelled in WORDS.
# ---------------------------------------------------------------------------
# Measured 13.11.2026 on the kitchen turn of 07:30 UTC (silero log): the
# phrase used to travel as DIGITS — «Сегодня пятница, 13 ноября 2026.
# Сейчас 10:30.» — and num2ru read every one cardinally with NO noun:
# `num2ru: 13->тринадцать`, `num2ru: 2026->две тысячи двадцать шесть`,
# `num2ru: 10->десять`, `num2ru: 30->тридцать`. Spoken result: «…две тысячи
# двадцать шесть. Сейчас десять тридцать.» The user asked for every numeral
# to agree with its noun, so the words are built HERE — the one place that
# knows what noun each number belongs to. TTS now receives no digits at all.
# Lives in resolver.py (pure string logic, importable by the offline tests);
# app.py only forwards the HA payload.

_WEEKDAYS_RU = {
    "Monday": "понедельник", "Tuesday": "вторник", "Wednesday": "среда",
    "Thursday": "четверг", "Friday": "пятница", "Saturday": "суббота",
    "Sunday": "воскресенье",
}
# Keyed by the "MM" slice of the ISO date returned by HA (date[5:7]).
_MONTHS_RU = {
    "01": "января", "02": "февраля", "03": "марта", "04": "апреля",
    "05": "мая", "06": "июня", "07": "июля", "08": "августа",
    "09": "сентября", "10": "октября", "11": "ноября", "12": "декабря",
}

# Cardinal 0..19; the feminine list differs only where gender does (1/2):
# «одна минута», «две минуты» — but «один час», «два часа».
_UNITS_M = ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь",
            "восемь", "девять", "десять", "одиннадцать", "двенадцать",
            "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать",
            "семнадцать", "восемнадцать", "девятнадцать")
_UNITS_F = _UNITS_M[:1] + ("одна", "две") + _UNITS_M[3:]
_TENS = ("", "", "двадцать", "тридцать", "сорок", "пятьдесят",
         "шестьдесят", "семьдесят", "восемьдесят", "девяносто")

# Ordinal in the masculine nominative; the other needed forms are derived
# mechanically from the ending («первый» -> «первое»/«первого», «шестой» ->
# «шестое»/«шестого», «третий» -> «третье»/«третьего»). The day is read as a
# neuter ordinal («тринадцатое ноября» — agrees with the implied «число»),
# the year as a masculine GENITIVE ordinal followed by «года».
_ORD_M = ("нулевой", "первый", "второй", "третий", "четвёртый", "пятый",
          "шестой", "седьмой", "восьмой", "девятый", "десятый",
          "одиннадцатый", "двенадцатый", "тринадцатый", "четырнадцатый",
          "пятнадцатый", "шестнадцатый", "семнадцатый", "восемнадцатый",
          "девятнадцатый")
_ORD_TENS = ("", "", "двадцатый", "тридцатый", "сороковой", "пятидесятый",
             "шестидесятый", "семидесятый", "восьмидесятый", "девяностый")


def _cardinal(n: int, fem: bool = False) -> str:
    """0..99 in words; fem=True gives «одна»/«две» (the minutes are feminine)."""
    units = _UNITS_F if fem else _UNITS_M
    if n < 20:
        return units[n]
    t, u = divmod(n, 10)
    if u == 0:  # round tens: «тридцать», never «тридцать ноль»
        return _TENS[t]
    return f"{_TENS[t]} {units[u]}"


def _ordinal(n: int, form: str) -> str:
    """0..99 ordinal in words. form 'm' = nom masc, 'n' = nom neut, 'g' = gen."""
    if n < 20:
        base = _ORD_M[n]
    else:
        t, u = divmod(n, 10)
        base = _ORD_TENS[t] if not u else f"{_TENS[t]} {_ORD_M[u]}"
    if form == "m":
        return base
    if base.endswith("ий"):  # «третий» -> «третье» / «третьего»
        return base[:-2] + ("ье" if form == "n" else "ьего")
    return base[:-2] + ("ое" if form == "n" else "ого")


def _hour_word(h: int) -> str:
    """The noun form of «час» after h: один час / два часа / пять часов."""
    if h % 10 == 1 and h % 100 != 11:
        return "час"
    if h % 10 in (2, 3, 4) and h % 100 not in (12, 13, 14):
        return "часа"
    return "часов"


def _minute_word(m: int) -> str:
    """The noun form of «минута» after m: одна минута / две минуты / пять минут."""
    if m % 10 == 1 and m % 100 != 11:
        return "минута"
    if m % 10 in (2, 3, 4) and m % 100 not in (12, 13, 14):
        return "минуты"
    return "минут"


def _year_words(year: int) -> str:
    """A year is read as an ordinal with «года»: 2026 -> «две тысячи двадцать
    шестого». Scoped to 2000-2099 — the century this deployment lives in;
    anything outside keeps the digit form (num2ru reads it; that branch is
    unreachable in practice and produces no agreement — documented, not
    hidden)."""
    rest = year - 2000
    if 1 <= rest <= 99:
        return f"две тысячи {_ordinal(rest, 'g')}"
    if rest == 0:
        return "двухтысячного"
    return str(year)


def _datetime_phrase(result, mode: str = "all") -> str | None:
    """llm__GetDateTime payload -> speakable Russian phrase.

    Shape verified live: {"date": "2026-09-24", "time": "17:52:46",
    "timezone": "MSK", "weekday": "Thursday"} — a plain string is also
    accepted for forward compatibility.
    Every numeral is spelled out and agrees with its noun:
      «Сегодня пятница, тринадцатое ноября две тысячи двадцать шестого года.
       Сейчас десять часов тридцать минут.»

    `mode` is the user's question (26.11.2026):
      "time" -> only hours and minutes, 24-hour form;
      "date" -> only day, month and year;
      "weekday" -> only the day of the week (HA already sends it);
      "all"  -> the historical combined phrase.
    Returns None when the REQUESTED part is missing, so the caller escalates
    instead of answering a different question or staying silent.
    """
    if isinstance(result, str):
        return result.strip() or None
    if not isinstance(result, dict):
        return None
    if mode == "weekday":
        # The day of week is a field of the SAME HA payload — no tool, no L2,
        # no Hermes. Missing weekday is not an answer: let the caller escalate.
        wd = _WEEKDAYS_RU.get(str(result.get("weekday", "")), "")
        return f"Сегодня {wd}." if wd else None

    date_part = ""
    date = str(result.get("date", ""))
    # len/date[4] guards distinguish a real "YYYY-MM-DD" from a short or
    # differently formatted value before slicing it apart.
    if len(date) >= 10 and date[4] == "-":
        month = _MONTHS_RU.get(date[5:7], "")
        if month:
            day = int(date[8:10])
            year = int(date[:4])
            date_ru = f"{_ordinal(day, 'n')} {month} {_year_words(year)} года"
            if mode == "date":
                # A bare date question keeps no weekday and no "Сегодня".
                date_part = date_ru[:1].upper() + date_ru[1:] + "."
            else:
                wd = _WEEKDAYS_RU.get(str(result.get("weekday", "")), "")
                date_part = (f"Сегодня {wd}, {date_ru}." if wd
                             else f"Сегодня {date_ru}.")

    time_part = ""
    # "17:52:46" -> "17:52": seconds are noise for speech.
    t = str(result.get("time", ""))[:5]
    try:
        h, m = (int(x) for x in t.split(":"))
        # m=0 is dropped: «Сейчас десять часов», not «…десять часов ноль минут».
        # h=0 keeps the 24h reading «ноль часов» — every numeral still has
        # its noun (the traditional «пять минут первого» is a different
        # system and was not asked for).
        time_ru = f"{_cardinal(h)} {_hour_word(h)}"
        if m:
            time_ru += f" {_cardinal(m, fem=True)} {_minute_word(m)}"
        time_part = f"Сейчас {time_ru}."
    except ValueError:
        # Malformed time: the old digit form, so the turn still answers
        # rather than escalating a working clock.
        if t:
            time_part = f"Сейчас {t}."

    if mode == "time":
        return time_part or None
    if mode == "date":
        return date_part or None
    return " ".join(p for p in (date_part, time_part) if p) or None
