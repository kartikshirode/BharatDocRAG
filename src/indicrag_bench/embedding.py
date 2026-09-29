"""Embedding backends behind one small interface.

Two kinds of backend. Real models come through sentence-transformers
(heavy: torch plus multi-GB downloads, so the import happens lazily and
the dependency lives in the optional "embeddings" extra). The "stub"
backend is a deterministic character trigram hasher with no downloads
at all; tests and the CI smoke benchmark run on it.

Every backend returns float32 rows that are L2-normalized, so inner
product equals cosine similarity everywhere downstream.

Some models want the input marked by role. E5 was trained with
"query: " and "passage: " prefixes; Qwen3-Embedding expects a retrieval
instruction on the query side and raw text on the passage side. The
prefix is a property of the model, not an experiment knob, so it lives
in a registry here rather than in the config: config hashes and index
cache keys stay exactly where week 2 left them. Models missing from the
registry (BGE-M3, the stub) get no prefix on either side, which keeps
their vectors byte-identical to week 2 output.
"""

from __future__ import annotations

import os
import re
import zlib
from typing import Literal, Protocol

import numpy as np

STUB_MODEL_NAME = "stub"
_STUB_DIM = 256
_WS_RE = re.compile(r"\s+")

TextKind = Literal["query", "passage"]

_E5_PREFIXES = ("query: ", "passage: ")

# The instruction Qwen3-Embedding's model card recommends for retrieval
# queries; passages are embedded bare.
_QWEN3_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages "
    "that answer the query\nQuery: "
)

# model name -> (query prefix, passage prefix)
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "intfloat/multilingual-e5-small": _E5_PREFIXES,
    "intfloat/multilingual-e5-base": _E5_PREFIXES,
    "intfloat/multilingual-e5-large": _E5_PREFIXES,
    "Qwen/Qwen3-Embedding-0.6B": (_QWEN3_QUERY_PREFIX, ""),
}


def text_prefix(model_name: str, kind: TextKind) -> str:
    query_prefix, passage_prefix = MODEL_PREFIXES.get(model_name, ("", ""))
    return query_prefix if kind == "query" else passage_prefix


class Embedder(Protocol):
    name: str
    dim: int

    def encode(
        self, texts: list[str], batch_size: int = 32, kind: TextKind = "passage"
    ) -> np.ndarray: ...


class HashingEmbedder:
    """Character trigram hashing into a fixed-size signed vector.

    No model, no download, deterministic across runs and machines
    (crc32, not Python's salted hash). Texts sharing character n-grams
    land close together, which is enough lexical signal for pipeline
    tests to assert real rankings instead of coin flips.
    """

    name = STUB_MODEL_NAME
    dim = _STUB_DIM

    def encode(
        self, texts: list[str], batch_size: int = 32, kind: TextKind = "passage"
    ) -> np.ndarray:
        prefix = text_prefix(self.name, kind)  # "" for the stub, by design
        out = np.zeros((len(texts), _STUB_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            padded = " " + _WS_RE.sub(" ", (prefix + text).strip().lower()) + " "
            for i in range(len(padded) - 2):
                h = zlib.crc32(padded[i : i + 3].encode("utf-8"))
                idx = (h >> 1) % _STUB_DIM
                out[row, idx] += 1.0 if h & 1 else -1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0.0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    """Any sentence-transformers model by name.

    Week 2 shipped BGE-M3; week 3 adds multilingual-e5-base and
    Qwen3-Embedding-0.6B through the same class plus the prefix
    registry above.
    """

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

    def encode(
        self, texts: list[str], batch_size: int = 32, kind: TextKind = "passage"
    ) -> np.ndarray:
        prefix = text_prefix(self.name, kind)
        vecs = self._model.encode(
            [prefix + t for t in texts],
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
