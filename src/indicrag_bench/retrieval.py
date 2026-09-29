"""Run queries against the indexes and keep full per-query traces.

A trace records everything needed to debug a miss later: the query,
every retrieved chunk with rank, score and char offsets, and a short
text preview. Unanswerable trap queries run too; they are excluded from
retrieval metrics but their traces feed the abstention track in later
weeks.

Two modes share this module. Dense mode searches FAISS and writes the
same trace shape week 2 did. Hybrid mode also runs BM25 over the same
chunks, fuses both rankings with reciprocal rank fusion, and adds
dense_rank / sparse_rank fields to each result row so the failure
analysis can see which side of the fusion carried a hit.

RRF: fused(c) = sum over systems of 1 / (rrf_k + rank_in_system). The
sum runs over the systems that actually returned the chunk in their
top k. Ties break by best dense rank, then chunk position, so output
order is deterministic.
"""

from __future__ import annotations

from indicrag_bench.embedding import Embedder
from indicrag_bench.index import DenseIndex
from indicrag_bench.schema import BenchmarkExample
from indicrag_bench.sparse import SparseIndex

PREVIEW_CHARS = 80


def _dense_ranking(
    dense: DenseIndex, vector, k: int
) -> list[tuple[int, float]]:
    """Top-k (chunk position, score) for one query vector, best first."""
    scores, indices = dense.index.search(vector.reshape(1, -1), k)
    return [
        (int(idx), float(score))
        for score, idx in zip(scores[0], indices[0])
        if idx >= 0
    ]


def reciprocal_rank_fusion(
    rankings: list[list[int]], rrf_k: int
) -> list[tuple[int, float]]:
    """Fuse rankings of chunk positions; returns (position, score), best first.

    Each input ranking lists chunk positions best-first. A chunk absent
    from a ranking simply contributes nothing from that system. Ties
    break by rank in the first ranking (the dense one, by convention),
    then by chunk position.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, pos in enumerate(ranking, start=1):
            fused[pos] = fused.get(pos, 0.0) + 1.0 / (rrf_k + rank)
    first = {pos: rank for rank, pos in enumerate(rankings[0], start=1)} if rankings else {}
    ordered = sorted(
        fused.items(),
        key=lambda item: (-item[1], first.get(item[0], len(first) + 1), item[0]),
    )
    return ordered


def _result_row(rank: int, dense_index: DenseIndex, pos: int, score: float) -> dict:
    chunk = dense_index.chunks[pos]
    return {
        "rank": rank,
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "score": round(score, 6),
        "start": chunk.start,
        "end": chunk.end,
        "text_preview": chunk.text[:PREVIEW_CHARS],
    }


def run_queries(
    examples: list[BenchmarkExample],
    embedder: Embedder,
    dense: DenseIndex,
    top_k: int,
    batch_size: int = 32,
    sparse: SparseIndex | None = None,
    rrf_k: int = 60,
) -> list[dict]:
    """Trace every example. Dense-only when sparse is None, hybrid otherwise."""
    if not examples:
        return []
    queries = [ex.query for ex in examples]
    vectors = embedder.encode(queries, batch_size=batch_size, kind="query")
    k = min(top_k, len(dense.chunks))

    traces = []
    for ex, vector in zip(examples, vectors):
        dense_ranking = _dense_ranking(dense, vector, k)
        if sparse is None:
            results = [
                _result_row(rank, dense, pos, score)
                for rank, (pos, score) in enumerate(dense_ranking, start=1)
            ]
        else:
            sparse_ranking = sparse.search(ex.query, ex.language, k)
            dense_positions = [pos for pos, _ in dense_ranking]
            sparse_positions = [pos for pos, _ in sparse_ranking]
            fused = reciprocal_rank_fusion(
                [dense_positions, sparse_positions], rrf_k
            )[:k]
            dense_rank_of = {pos: r for r, pos in enumerate(dense_positions, start=1)}
            sparse_rank_of = {pos: r for r, pos in enumerate(sparse_positions, start=1)}
            results = []
            for rank, (pos, score) in enumerate(fused, start=1):
                row = _result_row(rank, dense, pos, score)
                row["dense_rank"] = dense_rank_of.get(pos)
                row["sparse_rank"] = sparse_rank_of.get(pos)
                results.append(row)
        traces.append(
            {
                "example_id": ex.example_id,
                "language": ex.language,
                "query": ex.query,
                "answerable": ex.answerable,
                "gold_doc_ids": ex.supporting_doc_ids,
                "results": results,
            }
        )
    return traces
