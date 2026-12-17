"""Sentence-boundary rules for TTS chunking — ONE implementation, three copies.

Unified 13.12.2026 (wave 4.4). These rules previously lived as hand copies
in backends.py (gateway), jev-router/chat_proxy.py and
smolagents-worker/app.py, "verbatim" by comment and divergent in fact
(the worker's sanitizer missed the [/thinking] strip the chat proxy had).
This file is byte-identical in all three images (gateway root +
modules/cascade/jev-router/ + modules/cascade/smolagents-worker/); tests/test_hint_sync.py
enforces the identity and pins the behaviour: abbreviations («т.д.»,
«16.09») must never tear across TTS chunks (the v2.25 stutter bug).
"""

import re

# Chars that may start a new sentence (after ". " / "? " / "! ").
# A period counts as a sentence boundary only before one of these —
# this keeps abbreviations ("мм рт. ст.", "т.д.", "г.", "16.09")
# from being torn into separate TTS utterances (audible stutter).
_BOUNDARY_NEXT = frozenset(
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789\"«'("
)

_EMOTION_TAG = re.compile(r"\[(happy|neutral|thinking|surprised|sad|angry)\]")


def sentence_boundary(text: str) -> int:
    """End offset just past the last real sentence boundary, or -1.

    A [.!?…] run counts only when followed by whitespace and then a
    capital/quote/digit (or end of text) — otherwise abbreviations
    ("мм рт. ст.", "т.д.", "г.", "16.09") would be split into separate
    TTS utterances (audible stutter). Returns the LAST valid boundary so
    callers can peel complete sentences off the front; -1 = none yet.
    """
    best = -1
    for m in re.finditer(r"[.!?…]+", text):
        after = text[m.end():]
        if after == "":
            best = m.end()
            continue
        if after[0] in " \t\n":
            rest = after.lstrip()
            if rest == "" or rest[0] in _BOUNDARY_NEXT:
                best = m.end()
    return best


def speakable(s: str) -> str:
    """Strip tags/markdown and collapse whitespace (TTS-safe).

    Free models leak markdown into voice answers (verified during E2E:
    «### 1.», «$\\rightarrow$», «* **Кабель:**»); reading those aloud is
    worse than useless, so everything non-verbal is removed here and
    fragments without a single letter are dropped by the caller.
    """
    s = re.sub(r"\[/?thinking\]", "", s, flags=re.I)
    s = _EMOTION_TAG.sub("", s)
    s = re.sub(r"\[[^\]]{0,40}\]", "", s)
    s = re.sub(r"\$[^$]{0,80}\$|\\rightarrow|\\Rightarrow|\\to\b", " ", s)  # LaTeX
    s = re.sub(r"[*_`#~]+", "", s)                     # bold/italic/code/headings
    s = re.sub(r"^\s*(?:[-–—•]|\d+[.)])\s+", "", s.strip())  # list markers
    return re.sub(r"\s+", " ", s).strip()


def has_letters(s: str) -> bool:
    """True when the fragment contains a letter (drops punctuation-only
    debris like «...», «—», «$$$» — not a real answer)."""
    return bool(re.search(r"[A-Za-zА-Яа-яЁё]", s))


def split_sentences(text: str) -> list[str]:
    """Split a final answer into speakable TTS chunks.

    Newlines are flattened first (the model likes lists), then complete
    sentences are peeled off via `sentence_boundary`; whatever is left is
    emitted as a final tail. Chunks that survive sanitizing but contain no
    letters (pure punctuation/emoji) are dropped. Returns [] for an empty
    or fully-symbolic answer — the caller turns that into an SSE error.
    """
    buf = speakable(text.replace("\n", " "))
    out: list[str] = []
    while True:
        bi = sentence_boundary(buf)
        if bi == -1:
            break
        head, buf = buf[:bi], buf[bi:]
        s = speakable(head)
        if s and has_letters(s):
            out.append(s)
    tail = speakable(buf)
    if tail and has_letters(tail):
        out.append(tail)
    return out
