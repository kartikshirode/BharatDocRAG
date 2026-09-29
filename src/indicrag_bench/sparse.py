"""BM25 retrieval over chunks, with Indic-aware tokenization.

Whitespace tokenization is a poor fit for Indic text: the danda sticks
to the last word of every sentence, quotes and commas glue onto tokens,
and that noise lands straight in the BM25 statistics. Tokens come from
indic-nlp-library's trivial tokenizer instead, which separates script
punctuation correctly for Devanagari, Tamil and Gujarati. Tokens with
no letter or digit in them (bare danda, commas, brackets) are dropped:
they appear everywhere and carry no signal. Latin letters are
lowercased so English terms inside Indic text still match across case.

The index is rebuilt in memory from the chunk list on every run. BM25
over a few thousand chunks builds in milliseconds, so it needs none of
the disk caching the dense side has.

bm25s does the scoring (lucene variant, its default). Query tokens
missing from the corpus vocabulary are ignored, and chunks that score
zero are treated as not retrieved rather than padded in at rank k.
"""

from __future__ import annotations

import re

import bm25s
import numpy as np
from indicnlp.tokenize import indic_tokenize

from indicrag_bench.chunking import Chunk

# At least one letter, digit or combining mark somewhere in the token.
_WORD_CHAR_RE = re.compile(r"[^\W_]")


def bm25_tokens(text: str, language: str) -> list[str]:
    """Tokenize one text for BM25: Indic-aware split, punctuation dropped."""
    tokens = indic_tokenize.trivial_tokenize(text, lang=language)
    return [t.lower() for t in tokens if _WORD_CHAR_RE.search(t)]


class SparseIndex:
    """BM25 over a chunk list, queried one text at a time."""

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("cannot build a BM25 index over zero chunks")
        self.chunks = chunks
        corpus_tokens = [bm25_tokens(c.text, c.language) for c in chunks]
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)

    def search(self, query: str, language: str, k: int) -> list[tuple[int, float]]:
        """Top-k (chunk position, score) pairs, best first, zero scores excluded.

        The result can be shorter than k, or empty when no query token
        appears in the corpus. Callers must not assume k entries.
        """
        tokens = bm25_tokens(query, language)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        if not np.any(scores > 0.0):
            return []
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        # Deterministic order: score descending, chunk position ascending.
        top = top[np.lexsort((top, -scores[top]))]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0.0]
