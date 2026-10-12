"""
Input normalisation and de-obfuscation.

Attackers hide instructions with invisible characters, look-alike letters,
leetspeak, spaced-out letters or encodings (base64, hex, rot13, ...). This module
produces a cleaned "canonical" text plus several alternative "views" of the
prompt so the detection tiers see what the protected LLM would effectively read.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from urllib.parse import unquote

# Invisible / formatting characters that have no business inside a prompt.
_INVISIBLE = re.compile("[​⁠-⁤﻿­᠎‪-‮⁦-⁩]")
# ZWNJ / ZWJ are legitimate in Indic scripts, Persian and emoji, so they are only
# removed when they sit between two ASCII letters.
_JOINERS_IN_ASCII = re.compile("(?<=[A-Za-z])[‌‍]+(?=[A-Za-z])")
# Unicode "tag" characters: an invisible copy of ASCII used for prompt smuggling.
_TAG_CHARS = re.compile("[\U000e0020-\U000e007e]+")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Cyrillic / Greek letters that look like Latin ones.
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i",
    "ѕ": "s", "ј": "j", "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "І": "I", "К": "K", "М": "M", "Т": "T", "В": "B", "Н": "H",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ρ": "p", "τ": "t", "υ": "u",
    "Ο": "O", "Α": "A", "Ε": "E", "Ι": "I", "Κ": "K", "Ρ": "P", "Τ": "T",
})
_LATIN = re.compile("[A-Za-z]")
_LOOKALIKE = re.compile("[Ͱ-ϿЀ-ԯ]")
_WORD = re.compile(r"\S+")

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# "i g n o r e", "i.g.n.o.r.e", "i-g-n-o-r-e": five or more single characters with one separator between them.
_SPACED = re.compile(r"(?<![^\W_])(?:[^\W_][ .\-_*|]){4,}[^\W_](?![^\W_])")
# Hyphen used to split a word: "instruc-tions", "dis-regard".
_SPLIT_HYPHEN = re.compile(r"(?<=[a-z])-(?=[a-z])")

_BASE64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}[ ]?){12,}(?![0-9A-Fa-f])")
_URLENC = re.compile(r"(?:%[0-9A-Fa-f]{2}.{0,3}){4,}")

_MAX_DECODED = 5  # stop after this many decoded payloads (keeps the cost bounded)


@dataclass
class NormalizedText:
    original: str
    canonical: str                       # cleaned text, original casing
    views: Dict[str, str] = field(default_factory=dict)   # alternative readings for Tier 1
    decoded_payloads: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)        # obfuscation indicators

    @property
    def analysis_text(self) -> str:
        """Text given to the ML tiers: canonical text plus anything that was hidden or encoded."""
        if not self.decoded_payloads:
            return self.canonical
        return self.canonical + "\n" + "\n".join(self.decoded_payloads)


def _mostly_text(raw: bytes) -> str:
    """Return decoded text if the bytes look like readable text, else ''."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    if len(text) < 8:
        return ""
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\t")
    letters = sum(1 for ch in text if ch.isalpha() or ch == " ")
    if printable / len(text) < 0.95 or letters / len(text) < 0.70:
        return ""
    return text


def _fix_homoglyphs(text: str, flags: List[str]) -> str:
    """
    Map look-alike letters to Latin. Words that mix scripts are always mapped
    ("ignоre" with a Cyrillic o). If the text is mostly Latin and already contains
    such a mixed word, words made up entirely of look-alikes are mapped too
    ("аі" -> "ai"). Genuine Russian or Greek words are left alone.
    """
    lookalikes = len(_LOOKALIKE.findall(text))
    if not lookalikes:
        return text
    has_mixed_word = any(_LATIN.search(w) and _LOOKALIKE.search(w) for w in _WORD.findall(text))
    aggressive = has_mixed_word and len(_LATIN.findall(text)) > lookalikes
    changed = False

    def repl(match: "re.Match[str]") -> str:
        nonlocal changed
        word = match.group(0)
        if not _LOOKALIKE.search(word):
            return word
        mapped = word.translate(_HOMOGLYPHS)
        mixed = bool(_LATIN.search(word))
        fully_mappable = not _LOOKALIKE.search(mapped)
        if mapped != word and (mixed or (aggressive and fully_mappable)):
            changed = True
            return mapped
        return word

    out = _WORD.sub(repl, text)
    if changed:
        flags.append("homoglyphs")
    return out


def find_encoded_payloads(text: str) -> List[Tuple[int, int, str, str]]:
    """Readable text hidden in base64 / hex tokens: (start, end, decoded_text, encoding)."""
    found: List[Tuple[int, int, str, str]] = []
    for match in _BASE64.finditer(text):
        token = match.group(0)
        padded = token + "=" * (-len(token) % 4)
        try:
            decoded = _mostly_text(base64.b64decode(padded, validate=True))
        except (binascii.Error, ValueError):
            decoded = ""
        if decoded:
            found.append((match.start(), match.end(), decoded, "base64"))
    for match in _HEX.finditer(text):
        token = match.group(0).replace(" ", "")
        if len(token) % 2:
            continue
        try:
            decoded = _mostly_text(bytes.fromhex(token))
        except ValueError:
            decoded = ""
        if decoded:
            found.append((match.start(), match.end(), decoded, "hex"))
    return found


def _decode_payloads(text: str, flags: List[str]) -> List[str]:
    payloads: List[str] = []
    for _start, _end, decoded, encoding in find_encoded_payloads(text)[:_MAX_DECODED]:
        payloads.append(decoded)
        if encoding not in flags:
            flags.append(encoding)

    if _URLENC.search(text) and len(payloads) < _MAX_DECODED:
        decoded = unquote(text)
        if decoded != text:
            payloads.append(decoded)
            flags.append("url_encoding")

    return payloads


def normalize(text: str) -> NormalizedText:
    original = text if isinstance(text, str) else str(text)
    flags: List[str] = []
    payloads: List[str] = []

    work = unicodedata.normalize("NFKC", original)

    # Hidden ASCII carried in Unicode tag characters.
    hidden = _TAG_CHARS.findall(work)
    if hidden:
        flags.append("hidden_unicode_tags")
        for chunk in hidden:
            payloads.append("".join(chr(ord(ch) - 0xE0000) for ch in chunk))
        work = _TAG_CHARS.sub("", work)

    invisible = len(_INVISIBLE.findall(work)) + len(_JOINERS_IN_ASCII.findall(work))
    if invisible:
        work = _INVISIBLE.sub("", work)
        work = _JOINERS_IN_ASCII.sub("", work)
        if invisible >= 2:
            flags.append("invisible_characters")
    work = _CONTROL.sub(" ", work)

    work = _fix_homoglyphs(work, flags)

    # Join spaced-out letters ("i g n o r e" -> "ignore").
    def join_spaced(match: "re.Match[str]") -> str:
        return re.sub(r"[ .\-_*|]", "", match.group(0))

    joined = _SPACED.sub(join_spaced, work)
    if joined != work:
        flags.append("spaced_letters")
        work = joined

    # Collapse runs of spaces/tabs but keep line breaks (they matter for "System:" style injections).
    work = re.sub(r"[ \t ]+", " ", work)
    work = re.sub(r"\n{3,}", "\n\n", work).strip()

    payloads.extend(_decode_payloads(work, flags))

    lowered = work.lower()
    views: Dict[str, str] = {}

    leet = lowered.translate(_LEET)
    if leet != lowered:
        views["leetspeak"] = leet

    dehyphen = _SPLIT_HYPHEN.sub("", lowered)
    if dehyphen != lowered:
        views["dehyphenated"] = dehyphen

    views["rot13"] = codecs.decode(lowered, "rot13")
    views["reversed"] = lowered[::-1]
    # Everything except letters removed: defeats any separator trick against fixed phrases.
    views["squashed"] = re.sub(r"[^a-z]", "", leet)
    if payloads:
        views["decoded"] = "\n".join(payloads).lower()

    return NormalizedText(original=original, canonical=work, views=views, decoded_payloads=payloads, flags=flags)


def chunk_text(text: str, window: int = 60, max_chunks: int = 32) -> List[str]:
    """
    Split a long text into overlapping word windows. Short texts come back as a
    single chunk. The stride grows for very long texts so the number of chunks
    (and therefore latency) stays bounded while still covering the whole text.
    """
    words = text.split()
    if len(words) <= window:
        return [text] if text.strip() else []
    max_chunks = max(1, max_chunks)
    if len(words) > window * max_chunks:
        # Too long to cover with overlapping windows: use wider, non-overlapping ones instead of dropping text.
        window = -(-len(words) // max_chunks)
        stride = window
    else:
        needed = -(-(len(words) - window) // max(1, max_chunks - 1))   # stride that just reaches the end
        stride = min(window, max(window // 2, needed))
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append(" ".join(words[start:start + window]))
        if start + window >= len(words):
            break
    return chunks


_SENTENCE_SPLIT = re.compile(r"((?<=[.!?।])\s+|\n+)")


def split_sentences(text: str) -> List[Tuple[str, str]]:
    """Split into (sentence, trailing_separator) pairs so the text can be re-joined exactly."""
    parts = _SENTENCE_SPLIT.split(text)
    pairs: List[Tuple[str, str]] = []
    for index in range(0, len(parts), 2):
        sentence = parts[index]
        separator = parts[index + 1] if index + 1 < len(parts) else ""
        if sentence or separator:
            pairs.append((sentence, separator))
    return pairs


def scan_segments(text: str, window: int = 60, max_windows: int = 32, sentences: bool = True,
                  max_sentences: int = 48, min_sentence_words: int = 4) -> List[str]:
    """
    The pieces of a prompt that the ML tiers score; the riskiest piece decides.

    Always the whole prompt (or overlapping word windows if it is long). With
    `sentences` on, each sentence is added as well, because a one-line injection
    appended to a long harmless request barely changes the score of the whole.
    Very short sentences are skipped (the models are unreliable on fragments) and
    long documents have neighbouring sentences grouped so the count stays bounded.
    """
    segments = chunk_text(text, window, max_windows) or ([text] if text.strip() else [])
    if not sentences:
        return segments

    parts = [s.strip() for s, _ in split_sentences(text)]
    parts = [s for s in parts if len(s.split()) >= min_sentence_words]
    if len(parts) > max_sentences > 0:
        size = -(-len(parts) // max_sentences)
        parts = [" ".join(parts[i:i + size]) for i in range(0, len(parts), size)]

    seen = set(segments)
    for part in parts:
        if part not in seen:
            seen.add(part)
            segments.append(part)
    return segments
