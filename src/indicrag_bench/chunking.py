"""Chunking: fixed token windows and structure-aware sentence packing.

Both strategies work on character offsets into the normalized document
text, so a chunk can always be mapped back to the exact span it came
from. That mapping is what lets evaluation mark a chunk relevant when
it overlaps a gold passage.

Tokens here are whitespace-separated pieces (regex \\S+). That is crude
for agglutinative Tamil, but it is the same yardstick for every
strategy, which is what chunk-size comparisons need. Model tokenizers
enter the picture in later weeks if chunk length turns out to matter.

Sentence splitting is a small in-house heuristic instead of a library:
danda and double danda always end a sentence, periods end one unless
they sit inside a number, and short fragments (initials like "पु. ल.")
get merged forward. See docs/DECISIONS.md for why this is not
indic-nlp-library yet.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from indicrag_bench.config import ChunkingConfig
from indicrag_bench.schema import DocumentRecord

TOKEN_RE = re.compile(r"\S+")

# Characters that always end a sentence. Danda, double danda, question
# and exclamation marks, ellipsis.
_HARD_TERMINALS = set("।॥?!…")

# Characters allowed to trail a terminal and stay in the same sentence:
# closing quotes and brackets, plus further terminal marks ("?!", "...").
_TRAILERS = set("\"'”’)]»›.") | _HARD_TERMINALS

# A sentence candidate shorter than this many characters is treated as a
# fragment (an initial, a stray mark) and merged with what follows.
_MIN_SENTENCE_CHARS = 10


class Chunk(BaseModel):
    """One retrieval unit. start/end are char offsets into document text."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    language: str
    start: int
    end: int
    text: str


def token_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in TOKEN_RE.finditer(text)]


def _period_is_boundary(text: str, i: int) -> bool:
    """A period ends a sentence unless it sits between two digits (3.5)."""
    before = text[i - 1] if i > 0 else ""
    after = text[i + 1] if i + 1 < len(text) else ""
    if before.isdigit() and after.isdigit():
        return False
    return True


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _merge_short(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge fragments shorter than _MIN_SENTENCE_CHARS into the next span."""
    merged: list[tuple[int, int]] = []
    carry_start: int | None = None
    for start, end in spans:
        s = carry_start if carry_start is not None else start
        if end - s < _MIN_SENTENCE_CHARS:
            carry_start = s
            continue
        merged.append((s, end))
        carry_start = None
    if carry_start is not None:
        if merged:
            last_start, _ = merged[-1]
            merged[-1] = (last_start, spans[-1][1])
        else:
            merged.append((carry_start, spans[-1][1]))
    return merged


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence boundaries as (start, end) char spans, whitespace-trimmed.

    Newlines are hard boundaries: normalized text keeps paragraph breaks
    as newlines, and headings sit on their own lines, so a sentence never
    crosses either. Within a line, terminals split as described in the
    module docstring. Works fine on text with no space after the period.
    """
    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0
    i = 0

    def close(end_exclusive: int) -> None:
        s, e = _trimmed(text, start, end_exclusive)
        if e > s:
            spans.append((s, e))

    while i < n:
        ch = text[i]
        if ch == "\n":
            close(i)
            start = i + 1
            i += 1
            continue
        if ch in _HARD_TERMINALS or (ch == "." and _period_is_boundary(text, i)):
            j = i + 1
            while j < n and text[j] in _TRAILERS:
                j += 1
            close(j)
            start = j
            i = j
            continue
        i += 1
    close(n)
    return _merge_short(spans)


def fixed_spans(text: str, size_tokens: int, overlap_tokens: int) -> list[tuple[int, int]]:
    """Sliding token windows over the whole text, mapped to char spans."""
    if not 0 <= overlap_tokens < size_tokens:
        raise ValueError("need 0 <= overlap_tokens < size_tokens")
    spans = token_spans(text)
    if not spans:
        return []
    step = size_tokens - overlap_tokens
    out: list[tuple[int, int]] = []
    i = 0
    while True:
        j = min(i + size_tokens, len(spans))
        out.append((spans[i][0], spans[j - 1][1]))
        if j == len(spans):
            break
        i += step
    return out


def structure_spans(text: str, size_tokens: int, overlap_tokens: int) -> list[tuple[int, int]]:
    """Pack whole sentences into chunks of at most size_tokens tokens.

    Chunk boundaries never fall inside a sentence, except when a single
    sentence alone exceeds the budget; that one gets hard-split with
    fixed windows. Overlap carries trailing whole sentences from the
    previous chunk, at most overlap_tokens of them, trimmed further if
    they would leave no room for the incoming sentence.
    """
    units: list[tuple[int, int, int]] = []  # (start, end, token_count)
    for s, e in sentence_spans(text):
        count = len(TOKEN_RE.findall(text[s:e]))
        if count <= size_tokens:
            units.append((s, e, count))
        else:
            for fs, fe in fixed_spans(text[s:e], size_tokens, 0):
                sub = (s + fs, s + fe)
                units.append((sub[0], sub[1], len(TOKEN_RE.findall(text[sub[0] : sub[1]]))))
    if not units:
        return []

    chunks: list[list[tuple[int, int, int]]] = []
    cur: list[tuple[int, int, int]] = []
    cur_tokens = 0
    fresh = 0  # units added since the last flush, i.e. not overlap seed

    for unit in units:
        _, _, count = unit
        if fresh > 0 and cur_tokens + count > size_tokens:
            chunks.append(cur)
            seed: list[tuple[int, int, int]] = []
            seed_tokens = 0
            for prev in reversed(cur):
                if seed_tokens + prev[2] <= overlap_tokens:
                    seed.insert(0, prev)
                    seed_tokens += prev[2]
                else:
                    break
            # Overlap must not crowd out the sentence that triggered the flush.
            while seed and seed_tokens + count > size_tokens:
                dropped = seed.pop(0)
                seed_tokens -= dropped[2]
            cur = list(seed)
            cur_tokens = seed_tokens
            fresh = 0
        cur.append(unit)
        cur_tokens += count
        fresh += 1
    if fresh > 0:
        chunks.append(cur)

    return [(chunk[0][0], chunk[-1][1]) for chunk in chunks]


def chunk_document(doc: DocumentRecord, cfg: ChunkingConfig) -> list[Chunk]:
    if cfg.strategy == "fixed":
        spans = fixed_spans(doc.text, cfg.size_tokens, cfg.overlap_tokens)
    elif cfg.strategy == "structure":
        spans = structure_spans(doc.text, cfg.size_tokens, cfg.overlap_tokens)
    else:
        raise NotImplementedError(
            f"chunking strategy {cfg.strategy!r} is scheduled for the ablation week"
        )
    return [
        Chunk(
            chunk_id=f"{doc.doc_id}::c{i:03d}",
            doc_id=doc.doc_id,
            language=doc.language,
            start=start,
            end=end,
            text=doc.text[start:end],
        )
        for i, (start, end) in enumerate(spans)
    ]
