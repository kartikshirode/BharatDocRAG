"""Text normalization and language-tag validation.

Normalization is deliberately conservative: Unicode NFC plus whitespace
cleanup, nothing that could alter matras or conjuncts. Script validation
checks that a text's dominant script matches its language tag, which
catches mislabeled documents early instead of at retrieval time.
"""

from __future__ import annotations

import unicodedata

# Main Unicode block per language. Devanagari serves both hi and mr.
SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "hi": (0x0900, 0x097F),
    "mr": (0x0900, 0x097F),
    "gu": (0x0A80, 0x0AFF),
    "ta": (0x0B80, 0x0BFF),
}


def normalize_text(text: str) -> str:
    """NFC normalization plus whitespace cleanup. Content-preserving."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def script_ratio(text: str, language: str) -> float:
    """Fraction of alphabetic characters that sit in the language's script block.

    ASCII letters count against the ratio on purpose: a Hindi document
    that is mostly Latin text is mislabeled, even if every Devanagari
    character in it is valid.
    """
    if language not in SCRIPT_RANGES:
        raise ValueError(f"no script range for language {language!r}")
    lo, hi = SCRIPT_RANGES[language]
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    in_block = sum(1 for c in letters if lo <= ord(c) <= hi)
    return in_block / len(letters)


def matches_language(text: str, language: str, threshold: float = 0.5) -> bool:
    """True when the dominant script matches the language tag."""
    return script_ratio(text, language) >= threshold
