"""Embedding backends behind one small interface.

Week 2 ships two backends. BGE-M3 dense vectors come through
sentence-transformers (heavy: torch plus a ~2 GB model download, so the
import happens lazily and the dependency lives in the optional
"embeddings" extra). The "stub" backend is a deterministic character
trigram hasher with no downloads at all; tests and the CI smoke
benchmark run on it.

Every backend returns float32 rows that are L2-normalized, so inner
product equals cosine similarity everywhere downstream.

BGE-M3 takes queries and passages as-is, no instruction prefix. When
E5 arrives in week 3 the interface grows prefix support, because E5
does need "query: " / "passage: " markers.
"""

from __future__ import annotations

import os
import re
import zlib
from typing import Protocol

import numpy as np

STUB_MODEL_NAME = "stub"
_STUB_DIM = 256
_WS_RE = re.compile(r"\s+")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray: ...


class HashingEmbedder:
    """Character trigram hashing into a fixed-size signed vector.

    No model, no download, deterministic across runs and machines
    (crc32, not Python's salted hash). Texts sharing character n-grams
    land close together, which is enough lexical signal for pipeline
    tests to assert real rankings instead of coin flips.
    """

    name = STUB_MODEL_NAME
    dim = _STUB_DIM

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), _STUB_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            padded = " " + _WS_RE.sub(" ", text.strip().lower()) + " "
            for i in range(len(padded) - 2):
                h = zlib.crc32(padded[i : i + 3].encode("utf-8"))
                idx = (h >> 1) % _STUB_DIM
                out[row, idx] += 1.0 if h & 1 else -1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0.0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    """Any sentence-transformers model by name, BGE-M3 in week 2."""

    def __init__(self, model_name: str):
        # transformers imports TensorFlow when it finds one, and the TF on
        # this machine hard-crashes the process (access violation) on
        # import. Nothing here needs TF, so keep it out. setdefault leaves
        # room for an explicit override from the environment.
        os.environ.setdefault("USE_TF", "0")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                f"model {model_name!r} needs sentence-transformers; "
                'install with: python -m pip install -e ".[embeddings]"'
            ) from e
        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(model_name: str) -> Embedder:
    if model_name == STUB_MODEL_NAME:
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
