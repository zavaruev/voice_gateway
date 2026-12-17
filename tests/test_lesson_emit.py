"""W1.7 (13.12.2026): the worker-side lesson emitter.

The router has consumed {"type":"lesson"} events for weeks, but no producer
existed in the worker — the learning loop was dead end-to-end. The emitter
is deterministic, not model-generated: it derives the rewrite from the
unresolved_hint text the ROUTER itself put into the escalation context
(the unresolved_hint format — see resolver.unresolved_hint) and fires only when
the outcome was mechanically confirmed by the worker (verified ack or a
fingerprint-checked media event).
"""

import os
import sys

_WORKER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "modules", "cascade", "smolagents-worker")
)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from lesson_emit import candidate_from  # noqa: E402

_CTX = (
    "Слово «кафеварку» не распознано — вероятно, STT его исказил. "
    "Похожее устройство: «кофеварку». Если это оно, вызывай ha_action "
    "с точным именем «кофеварку»."
)


def test_candidate_rewrites_the_misheard_word():
    cand = candidate_from("включи кафеварку", _CTX, confirmed=True)
    assert cand is not None
    assert cand["from_text"] == "включи кафеварку"
    assert cand["to_text"] == "включи кофеварку"
    assert cand["source_level"] == "l2"
    assert cand["outcome"]["confirmed"] is True


def test_no_candidate_without_confirmation():
    assert candidate_from("включи кафеварку", _CTX, confirmed=False) is None


def test_no_candidate_without_the_hint():
    assert candidate_from("включи кафеварку", "какой-то другой контекст",
                          confirmed=True) is None


def test_no_candidate_when_the_word_is_already_right():
    ctx = _CTX.replace("кафеварку", "кофеварку", 1)
    assert candidate_from("включи кофеварку", ctx, confirmed=True) is None
