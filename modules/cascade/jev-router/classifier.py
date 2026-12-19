"""Semantic route classification: Ollama embeddings + calibrated cosine scoring.

PURPOSE
  First decision point of every voice turn in the L1 router (see app.py):
  map the utterance to one of the five cascade routes BEFORE anything is
  executed, so cheap deterministic handling (resolver + HA) runs for easy
  commands and the expensive L2 CodeAgent only for what needs it.

  Output contract: `Classifier.classify(text)` -> RouteDecision with the
  winning `route`, a calibrated `confidence` in [0,1], per-route `scores`
  and a non-empty `reason` whenever the verdict was ESCALATED to
  `complex_logic` (reason = why: low_confidence/low_margin/ambiguous/
  no_mcp_tool_for_request/classifier_unavailable/embed_failed/empty_text).
  app.py logs that reason into the SSE `route` event — it is the primary
  debugging aid when a command takes the slow path.

Scoring model mirrors semantic-router's Route/utterance approach (one centroid-free
max-cosine per route) but is hand-rolled because:
  * embeddings come from a self-hosted Ollama model (semantic-router's built-in
    encoders all require cloud/HF model downloads);
  * the repo has no pip on the test host, so a numpy-only module stays unit-testable;
  * thresholds are calibrated against real measurements (see config.py).

  Deterministic regex fast-paths sit ON TOP of the cosine verdict for plain
  Russian imperatives («включи свет»): an unambiguous verb pattern beats a
  doubtful cosine, except when the embedding verdict is a *confident*
  expert/complex one — «поччини и включи роутер» must stay expert.

Swap-in point: `Classifier.classify()` is the only entry — a semantic-router backend
could replace the body without touching callers.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field

import aiohttp
import numpy as np

import config

logger = logging.getLogger("router.classifier")

# ---------------------------------------------------------------------------
# Route definitions (utterance sets = semantic-router Route configs)
# Embedded ONCE in warmup(); a route's score is the max cosine over its own
# set, so each paraphrase widens that route's net. Sets stay deliberately
# small (10-17 lines): warmup must remain a single Ollama call, and an
# oversized example set would blur the top1/top2 margin the escalation
# rules compare against.
# ---------------------------------------------------------------------------
ROUTES: dict[str, list[str]] = {
    "easy_action": [
        "включи свет на кухне",
        "выключи свет в спальне",
        "зажги свет",
        "погаси подсветку",
        "сделай свет ярче",
        "приглуши свет",
        "убавь громкость",
        "открой шторы",
        "закрой шторы",
        "включи пылесос",
        "запусти пылесос",
        "выключи таймеры",
        "включи телевизор",
        "выключи музыку",
        "поставь коди на паузу",
        "сделай громче",
        "переключи следующий трек",
        "скажи всем что обед готов",
        "включи лампу в гостиной",
        "выключи все светильники",
    ],
    "easy_query": [
        "сколько градусов в спальне",
        "какая температура на кухне",
        "какая влажность в гостиной",
        "включён ли свет в коридоре",
        "горит ли свет на кухне",
        "зарядка телефона сколько процентов",
        "сколько заряда у датчика",
        "который час",
        "какая сейчас погода",
        "что сейчас играет",
        "чайник сейчас работает",
        "какое сегодня число",
    ],
    "complex_logic": [
        "если температура выше 25 то включи кондиционер",
        "каждый день в 8 утра включай свет в гостиной",
        "когда я уйду выключи всё в доме",
        "настрой сценарий доброе утро",
        "сделай так чтобы свет включался когда я захожу",
        "свяжи включение чайника с датчиком движения",
        "каждый час напоминай проверить огонь",
        "автоматизируй полив растений по расписанию",
    ],
    "expert": [
        "почему не работает роутер",
        "диагностика домашней сети",
        "почему не отвечает сервер",
        "почини nginx",
        "что случилось с пылесосом он не работает",
        "проверь логи домассистента",
        "почему не работает пылесос",
        "диагностика умного дома",
        "почему камера не показывает",
        "разберись почему нет интернета",
    ],
    "general_qa": [
        "расскажи анекдот",
        "объясни как работает квантовая запутанность",
        "как сварить кофе в турке",
        "что посоветуешь почитать",
        "напиши стих про осень",
        "почему небо голубое",
        "кто ты",
        "привет как дела",
        "что такое блокчейн",
        "пошути мне",
    ],
}

# ---------------------------------------------------------------------------
# Deterministic fast-paths (regex boost). Russian imperative device commands are
# unambiguous enough to bypass embedding doubt; resolver still validates slots.
# ---------------------------------------------------------------------------
ACTION_VERBS_ON = r"включи|включить|зажг|зажечь|подними|поднять"
ACTION_VERBS_OFF = r"выключи|выключить|погаси|погасить|отключи|отключить|сруби|опусти|опустить"

RE_ACTION = re.compile(
    rf"^\s*(?:а|и|ну)?\s*(?:пожалуйста,?\s*)?\s*(?:{ACTION_VERBS_ON}|{ACTION_VERBS_OFF})\b",
    re.IGNORECASE,
)
RE_ACTION_MID = re.compile(
    rf"\b(?:{ACTION_VERBS_ON}|{ACTION_VERBS_OFF})\b", re.IGNORECASE
)
RE_QUERY = re.compile(
    # «А сколько времени?» is the same question as «Сколько времени?»: Whisper
    # often adds «а» at the start, and such a question must not lose its
    # deterministic answer just because of the particle (22.11.2026, living room).
    r"^\s*(?:а\s+)?(?:сколько|какая|какой|каковы|который час|какое число|что)\b"
    r"|\b(?:включ[её]н|горит|работает|открыт|открыта|занят|активен|играет)\s+ли\b",
    re.IGNORECASE,
)
# Media transport verbs (03.10.2026). They look like nothing else in Russian —
# no on/off verb, no question word — so the cosine alone kept sending
# «поставь его на паузу» / «сделай громче» to complex_logic (field log:
# route=complex_logic conf=0.32) for a command the resolver now answers in
# one REST call. «громкость»/«звук» are IN this list because they are exactly
# the words RE_NO_TOOL used to escalate on (see below) — the transport branch
# is what made them actionable.
ACTION_VERBS_MEDIA = (
    r"пауз\w*|приостанов\w*|замороз\w*|продолж\w*|возобнов\w*|доиграй|"
    r"следующ\w*\s+(?:трек|песн|сери[юяи]|сериал|эпизод|часть)|"
    r"предыдущ\w*\s+(?:трек|песн|сери[юяи]|сериал|эпизод|часть)|"
    r"переключ\w*\s+трек|"
    r"громче|тише|приглуш\w*|заглуш\w*|разглуш\w*|громкост\w*|звук|"
    r"останов\w*\s+(?:плеер|воспроизвод|музык)|стоп"
)
RE_MEDIA_ACTION = re.compile(
    rf"\b(?:{ACTION_VERBS_MEDIA})\b", re.IGNORECASE
)

# Not actionable by voice: no tool exists (documented limitation) => escalate.
# «громкость»/«звук» used to sit here as well — before 03.10.2026 that was
# TRUE (HA's MCP tool list has no media intent at all), which sent «убавь
# громкость» to L2 for a refusal. The media fast path handles them now, so
# RE_NO_TOOL only has to keep the REMINDER words: a timer reminder is not a
# device action, with or without a player in the sentence.
RE_NO_TOOL = re.compile(
    r"\b(?:напомни|напоминание|напомни мне|таймер(?:ы)? на|громкость|звук)\b",
    re.IGNORECASE,
)
RE_NO_REMINDER = re.compile(
    r"\b(?:напомни|напоминание|напомни мне|таймер(?:ы)? на)\b", re.IGNORECASE,
)


@dataclass
class RouteDecision:
    """Outcome of L1 classification: chosen route + scoring detail.

    `confidence` is the calibrated [0,1] margin-derived score; `scores`
    keeps the per-route cosine values for debugging; `reason` non-empty
    means the utterance was escalated (see `escalated`).
    """
    route: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    top1: float = 0.0
    top2: float = 0.0
    margin: float = 0.0
    reason: str = ""

    @property
    def escalated(self) -> bool:
        return self.reason != ""


# Utterances per embeddings request. Measured on this host (03.10.2026):
# 1 utterance ~1.2-1.7 s, the whole 60-utterance warm-up batch ~102 s — far
# past the 30 s client timeout. 8 keeps a chunk near 14 s.
EMBED_CHUNK = 8

# Warm-up retry schedule. Ollama and Qdrant are containers on the same host that
# start in PARALLEL with this router, so "not up yet" is the normal case at boot,
# not an exception — measured 05.10.2026, both router restarts logged
# `Cannot connect to host 192.168.22.102:11434` and the classifier stayed cold
# for two hours. Linear backoff over ~2 minutes covers a slow model load.
_WARMUP_ATTEMPTS = 6
_WARMUP_BACKOFF_S = 15.0
_WARMUP_MAX_S = 45.0


def chunked(seq: list, size: int = EMBED_CHUNK) -> list[list]:
    """Split `seq` into consecutive chunks of at most `size` (pure)."""
    if size < 1:
        raise ValueError("chunk size must be >= 1")
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def confidence_from_score(score: float) -> float:
    """Map cosine to [0,1]: 0.50 -> 0.0, 0.90 -> 1.0 (calibrated Sep 2026)."""
    return float(np.clip((score - 0.50) / 0.40, 0.0, 1.0))


class Embedder:
    """Async embeddings client (OpenAI /v1/embeddings) with batch warm-up.

    Works against both llama-server (the dedicated embeddings container)
    and Ollama's OpenAI-compatible endpoint — the wire shape is the same."""

    def __init__(self, url: str = config.EMBEDDINGS_URL, model: str = config.EMBED_MODEL):
        """Point the client at Ollama; the HTTP session is opened lazily."""
        self.url = url
        self.model = model
        self.session: aiohttp.ClientSession | None = None

    async def _sess(self) -> aiohttp.ClientSession:
        """Return a live session, opening one on first use or after a close."""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30)
            )
        return self.session

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed `texts` and L2-normalise the rows (cosine = dot product).

        CHUNKED, because one 60-utterance batch took 102 s on this box while
        the HTTP client allows 30 s per request — the warm-up therefore timed
        out on EVERY start (empty `asyncio.TimeoutError`, logged as
        `classifier warmup failed: ` on 03.10.2026 18:38-18:43) and the
        classifier stayed cold until a lazy retry happened to land in a loaded
        Ollama. A chunk is ~8 x 1.7 s, comfortably inside the timeout, and the
        rows are concatenated back in order.

        Raises RuntimeError on a non-200 so callers can fail the warm-up
        loudly instead of classifying against a half-built matrix.
        """
        sess = await self._sess()
        rows: list[np.ndarray] = []
        for chunk in chunked(texts, EMBED_CHUNK):
            async with sess.post(
                f"{self.url}/v1/embeddings",
                json={"model": self.model, "input": chunk},
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"embeddings http {resp.status}: {body[:200]}")
                data = await resp.json()
            ordered = sorted(data["data"], key=lambda r: r.get("index", 0))
            rows.append(np.asarray(
                [r["embedding"] for r in ordered], dtype=np.float32
            ))
        arr = np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    async def close(self) -> None:
        if self.session and not self.session.closed:
            await self.session.close()


class Classifier:
    def __init__(self, embedder: Embedder | None = None,
                 conf_threshold: float = config.CONFIDENCE_THRESHOLD,
                 margin_min: float = config.MARGIN_MIN):
        """Wire the embedder and the two escalation gates.

        conf_threshold/margin_min are the calibrated floor and the
        top1-top2 spread below which a decision is considered ambiguous
        and gets escalated to L2 rather than guessed.
        """
        self.embedder = embedder or Embedder()
        self.conf_threshold = conf_threshold
        self.margin_min = margin_min
        self._matrix: np.ndarray | None = None  # (N, D) normalized utterance embeddings
        self._route_of_row: list[str] = []
        self.warmed = False
        self._warming = False
        self._warming_task: asyncio.Task | None = None

    async def warmup(self) -> bool:
        """Embed all route utterances, retrying with a real backoff.

        Failure is not fatal — classify() falls back to the deterministic regex
        action path — but the backoff is what makes it non-fatal in practice.

        Measured 05.10.2026: the router started twice while Ollama and Qdrant
        were still coming up, and BOTH warm-ups failed with
        `Cannot connect to host 192.168.22.102:11434`. The two attempts were
        microseconds apart, so both hit a socket that had not opened yet. The
        classifier then sat cold for two hours and the first voice command paid
        for it: `включи свет` took **22.35 s** — Whisper finished at 14:52:57.7,
        `classifier warmed` was logged at 14:53:20.6 inside that request, and the
        same command took 0.78 s once warm.

        The dependency is a container on the same host that starts in parallel
        with this one, so the retry has to outlast startup, not just a blip:
        `_WARMUP_ATTEMPTS` tries over roughly two minutes. And `classify()` no
        longer awaits the warm-up — it starts it in the background and answers
        from the regex path, so no user request is ever charged for it.
        """
        texts: list[str] = []
        route_of: list[str] = []
        for route, utts in ROUTES.items():
            for u in utts:
                texts.append(u)
                route_of.append(route)
        if self._warming:
            # One warm-up at a time: startup and a cold first request must not
            # embed the same 60 utterances concurrently.
            return self.warmed
        self._warming = True
        try:
            last: Exception | None = None
            for attempt in range(1, _WARMUP_ATTEMPTS + 1):
                try:
                    self._matrix = await self.embedder.embed(texts)
                    self._route_of_row = route_of
                    self.warmed = True
                    logger.info(
                        "classifier warmed: %d utterances, %d routes (attempt %d)",
                        len(texts), len(ROUTES), attempt,
                    )
                    return True
                except Exception as e:
                    # An empty str() here IS a timeout — name the type.
                    last = e or type(e).__name__
                    self.warmed = False
                    if attempt < _WARMUP_ATTEMPTS:
                        delay = min(_WARMUP_BACKOFF_S * attempt, _WARMUP_MAX_S)
                        logger.warning(
                            "classifier warmup attempt %d/%d failed (%s), "
                            "retrying in %.0fs",
                            attempt, _WARMUP_ATTEMPTS, last, delay,
                        )
                        await asyncio.sleep(delay)
            logger.error("classifier warmup gave up after %d attempts: %s",
                         _WARMUP_ATTEMPTS, last)
            return False
        finally:
            self._warming = False

    def start_warmup(self) -> None:
        """Kick the warm-up off in the background and return immediately.

        Used instead of awaiting it: a cold classifier used to charge the first
        voice command 22 s, and nothing about the answer needed the matrix —
        `_regex_action` is the deterministic path for exactly this case.
        """
        if self.warmed or self._warming or self._warming_task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warming_task = loop.create_task(self._reap_warmup())

    async def _reap_warmup(self) -> None:
        try:
            await self.warmup()
        except Exception as e:  # warmup already logs; never kill the loop
            logger.debug("background warmup ended: %s", e or type(e).__name__)
        finally:
            self._warming_task = None

    def _regex_action(self, text: str) -> bool:
        """True for an unambiguous imperative the regex layer recognises.

        The single definition of `action_like and not no_tool`, shared by the
        cosine path and the cold-embedder fallbacks so the two can never
        disagree about what counts as an action.
        """
        media_like = bool(RE_MEDIA_ACTION.search(text))
        if bool(RE_NO_TOOL.search(text)) and not (
            media_like and not RE_NO_REMINDER.search(text)
        ):
            return False
        return bool(
            RE_ACTION.match(text) or RE_ACTION_MID.search(text) or media_like
        )

    def _regex_query(self, text: str) -> bool:
        """True for a question the regex layer recognises without embeddings.

        The query counterpart of `_regex_action`: used by BOTH cold-embedder
        and embed-failed fallbacks, so a plain «Сколько времени?» is answered
        by the resolver instead of burning 10 s in L2 and making the gateway
        say «Секунду, занимаюсь…» (measured 22.11.2026, livingroom). An
        unresolvable query still escalates in app._handle — this only gives
        the deterministic resolver a chance to answer first.
        """
        if bool(RE_NO_TOOL.search(text)):
            return False
        return bool(RE_QUERY.match(text))

    async def classify(self, text: str) -> RouteDecision:
        t = (text or "").strip()
        if not t:
            return RouteDecision("complex_logic", 0.0, reason="empty_text")

        if not self.warmed:
            # Background, never awaited. Awaiting it here is what made a cold
            # classifier cost 22 s of the user's first command (measured
            # 05.10.2026: `включи свет` 14:52:57.7 -> 14:53:20.8, the warm-up
            # logged from inside that request). Nothing in the answer needs the
            # matrix, so the cold case goes down the deterministic path below and
            # the warm-up finishes on its own.
            self.start_warmup()
        if not self.warmed or self._matrix is None:
            # No embeddings — but the DETERMINISTIC action fast path needs no
            # cosine at all, and app._handle re-runs resolve_action as a
            # pre-flight (an unresolvable one is downgraded there, so this
            # cannot produce a wrong side effect). Without it, one cold Ollama
            # escalated every voice command in the house (03.10.2026 18:38).
            if self._regex_action(t):
                logger.info("classifier cold, regex action path: %r", t[:60])
                return RouteDecision("easy_action", 0.92, reason="")
            if self._regex_query(t):
                logger.info("classifier cold, regex query path: %r", t[:60])
                return RouteDecision("easy_query", 0.90, reason="")
            return RouteDecision("complex_logic", 0.0, reason="classifier_unavailable")

        try:
            v = await self.embedder.embed([t])
        except Exception as e:
            logger.error("embed failed, escalating: %s", e or type(e).__name__)
            if self._regex_action(t):
                logger.info("embed failed, regex action path: %r", t[:60])
                return RouteDecision("easy_action", 0.92, reason="")
            if self._regex_query(t):
                logger.info("embed failed, regex query path: %r", t[:60])
                return RouteDecision("easy_query", 0.90, reason="")
            return RouteDecision("complex_logic", 0.0, reason="embed_failed")

        cos = self._matrix @ v[0]

        # Per-route max cosine
        scores: dict[str, float] = {}
        for route in ROUTES:
            idx = [i for i, r in enumerate(self._route_of_row) if r == route]
            scores[route] = float(cos[idx].max()) if idx else 0.0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_route, top1 = ranked[0]
        top2 = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top1 - top2
        conf = confidence_from_score(top1)

        reason = ""
        final_route = top_route

        # --- Deterministic fast-paths for imperative device commands ---------
        # A media command («поставь на паузу», «сделай громче») is an action
        # even without an on/off verb — and it clears RE_NO_TOOL, whose
        # «громкость/звук» entries only meant "no such tool" back when HA had
        # no media intent at all.
        action_like = self._regex_action(t)
        media_like = bool(RE_MEDIA_ACTION.search(t))
        no_tool = bool(RE_NO_TOOL.search(t)) and not (
            media_like and not RE_NO_REMINDER.search(t))
        query_like = self._regex_query(t)
        fast_path = False  # regex intent beats cosine doubt (see thresholds below)

        if action_like and not no_tool:
            # Never override a confident expert/complex verdict (e.g.
            # "почини и включи роутер" stays expert).
            if not (top_route in ("complex_logic", "expert") and conf >= self.conf_threshold):
                final_route = "easy_action"
                conf = max(conf, 0.92)
                fast_path = True
        elif query_like and not no_tool:
            if not (top_route in ("complex_logic", "expert") and conf >= self.conf_threshold):
                final_route = "easy_query"
                conf = max(conf, 0.90)
                fast_path = True

        # --- Escalation rules -----------------------------------------------
        if no_tool and final_route in ("easy_action", "easy_query"):
            # Escalated means complex_logic, like every other reason below:
            # returning the easy route WITH a reason made app._handle
            # execute it (it branches on route, reason is only logged) —
            # «напомни выключить свет через 5 минут» switched the light off
            # immediately (13.12.2026 wave 1.5).
            return RouteDecision(
                "complex_logic", conf, scores, top1, top2, margin,
                reason="no_mcp_tool_for_request",
            )

        if final_route in ("easy_action", "easy_query"):
            if fast_path:
                pass  # explicit regex intent: cosine margin/threshold N/A
            elif conf < self.conf_threshold:
                reason = f"low_confidence({conf:.2f}<{self.conf_threshold})"
            elif margin < self.margin_min:
                reason = f"low_margin({margin:.2f}<{self.margin_min})"
        elif conf < 0.55:
            reason = f"ambiguous({conf:.2f}<0.55)"

        if reason:
            return RouteDecision("complex_logic", conf, scores, top1, top2, margin, reason)

        return RouteDecision(final_route, round(conf, 3), scores,
                             top1, top2, margin, "")
