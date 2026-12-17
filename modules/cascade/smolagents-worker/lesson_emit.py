"""Deterministic lesson candidate derivation (13.12.2026 wave 1.7).

The router consumes {"type":"lesson"} events and persists them as pending
rewrites, but no producer existed in the worker — the self-learning loop
was dead end-to-end (the file this module replaces was lost before
2026-12-09; only the router half survived).

The candidate is NOT model-generated text. It is derived from the
unresolved_hint the ROUTER itself wrote into the escalation context
(the unresolved_hint format — see resolver.unresolved_hint): from_text is the
user's own utterance, to_text is that utterance with the misheard word
replaced by the router's suggested device word. It fires only when the
caller passes confirmed=True — a mechanically verified outcome in
app._run_agent (verified-on/off ack present, or a fingerprint-checked
media event ok), never the model's say-so.
"""

import re

_HINT_RE = re.compile(
    r"Слово «(.+?)» не распознано.*?Похожее устройство: «(.+?)»", re.S
)


def candidate_from(text: str, context: str, *, confirmed: bool) -> dict | None:
    """-> lesson candidate dict (router schema) or None."""
    if not confirmed:
        return None
    m = _HINT_RE.search(context or "")
    if not m:
        return None
    wrong, right = m.group(1).strip(), m.group(2).strip()
    if not wrong or not right or wrong.lower() == right.lower():
        return None
    src = (text or "").strip()
    if not src:
        return None
    dst, n = re.subn(re.escape(wrong), right, src, count=1, flags=re.I)
    if not n or dst.strip().lower() == src.lower():
        return None
    return {
        "type": "lesson",
        "from_text": src,
        "to_text": dst.strip(),
        "source_level": "l2",
        "outcome": {"kind": "stt_repair", "confirmed": True},
        "veto": False,
    }
