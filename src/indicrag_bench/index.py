"""Dense FAISS index building with content-addressed caching.

The cache key covers exactly what changes the index: which documents go
in (languages, source_type, corpus content), how they are chunked, and
which embedding model runs. Retrieval settings like top_k stay out on
purpose, so tweaking them never recomputes embeddings. batch_size stays
out too; it changes speed, not output.

Layout on disk:

    artifacts/index/<key>/
      manifest.json   what was built, from what, sanity fields
      chunks.jsonl    every chunk with doc_id and char offsets
      index.faiss     IndexFlatIP over normalized vectors

A second run with the same key loads instead of rebuilding. Exact
search (IndexFlatIP) is the right call at this corpus size; approximate
indexes are a scaling decision for later.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import faiss

from indicrag_bench.chunking import Chunk, chunk_document
from indicrag_bench.config import ExperimentConfig
from indicrag_bench.dataset import read_jsonl, write_jsonl
from indicrag_bench.embedding import Embedder
from indicrag_bench.schema import DocumentRecord

MANIFEST_SCHEMA = 1


def select_documents(
    documents: list[DocumentRecord], cfg: ExperimentConfig
) -> list[DocumentRecord]:
    return [
        d
        for d in documents
        if d.language in cfg.languages and d.source_type == cfg.source_type
    ]


def corpus_fingerprint(documents: list[DocumentRecord]) -> str:
    """Hash of the selected corpus content, stable across record order."""
    payload = [
        {
            "doc_id": d.doc_id,
            "language": d.language,
            "source_type": d.source_type.value,
            "text": d.text,
        }
        for d in sorted(documents, key=lambda d: d.doc_id)
    ]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def index_key(cfg: ExperimentConfig, corpus_fp: str) -> str:
    payload = {
        "languages": cfg.languages,
        "source_type": cfg.source_type.value,
        "chunking": cfg.chunking.model_dump(mode="json"),
        "embedding_model": cfg.embedding.model,
        "corpus": corpus_fp,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class DenseIndex:
    key: str
    dir: Path
    chunks: list[Chunk]
    index: faiss.Index
    cached: bool


def _try_load(dir: Path, key: str) -> DenseIndex | None:
    """Load a cached index; any damage means cache miss, not a crash."""
    manifest_path = dir / "manifest.json"
    chunks_path = dir / "chunks.jsonl"
    faiss_path = dir / "index.faiss"
    if not (manifest_path.exists() and chunks_path.exists() and faiss_path.exists()):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("index_key") != key:
            return None
        chunks = [Chunk.model_validate(r) for r in read_jsonl(chunks_path)]
        index = faiss.read_index(str(faiss_path))
    except Exception:
        return None
    if index.ntotal != len(chunks) or len(chunks) != manifest.get("n_chunks"):
        return None
    return DenseIndex(key=key, dir=dir, chunks=chunks, index=index, cached=True)


def build_or_load_index(
    cfg: ExperimentConfig,
    documents: list[DocumentRecord],
    embedder: Embedder,
    root: str | Path = "artifacts",
    force: bool = False,
) -> DenseIndex:
    docs = select_documents(documents, cfg)
    if not docs:
        raise ValueError(
            f"no documents match languages={cfg.languages} "
            f"source_type={cfg.source_type.value}"
        )
    fp = corpus_fingerprint(docs)
    key = index_key(cfg, fp)
    dir = Path(root) / "index" / key

    if not force:
        loaded = _try_load(dir, key)
        if loaded is not None:
            return loaded

    chunks = [c for d in docs for c in chunk_document(d, cfg.chunking)]
    vectors = embedder.encode(
        [c.text for c in chunks], batch_size=cfg.embedding.batch_size, kind="passage"
    )
    index = faiss.IndexFlatIP(int(vectors.shape[1]))
    index.add(vectors)

    dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(dir / "chunks.jsonl", [c.model_dump(mode="json") for c in chunks])
    faiss.write_index(index, str(dir / "index.faiss"))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "index_key": key,
        "corpus_fingerprint": fp,
        "embedding_model": cfg.embedding.model,
        "chunking": cfg.chunking.model_dump(mode="json"),
        "languages": cfg.languages,
        "source_type": cfg.source_type.value,
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "dim": int(vectors.shape[1]),
    }
    (dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return DenseIndex(key=key, dir=dir, chunks=chunks, index=index, cached=False)
