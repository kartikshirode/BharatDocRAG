"""Run queries against a dense index and keep full per-query traces.

A trace records everything needed to debug a miss later: the query,
every retrieved chunk with rank, score and char offsets, and a short
text preview. Unanswerable trap queries run too; they are excluded from
retrieval metrics but their traces feed the abstention track in later
weeks.
"""

from __future__ import annotations

from indicrag_bench.embedding import Embedder
from indicrag_bench.index import DenseIndex
from indicrag_bench.schema import BenchmarkExample

PREVIEW_CHARS = 80


def run_queries(
    examples: list[BenchmarkExample],
    embedder: Embedder,
    dense: DenseIndex,
    top_k: int,
    batch_size: int = 32,
) -> list[dict]:
    if not examples:
        return []
    queries = [ex.query for ex in examples]
    vectors = embedder.encode(queries, batch_size=batch_size)
    k = min(top_k, len(dense.chunks))
    scores, indices = dense.index.search(vectors, k)

    traces = []
    for ex, row_scores, row_indices in zip(examples, scores, indices):
        results = []
        rank = 0
        for score, idx in zip(row_scores, row_indices):
            if idx < 0:
                continue
            rank += 1
            chunk = dense.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "score": round(float(score), 6),
                    "start": chunk.start,
                    "end": chunk.end,
                    "text_preview": chunk.text[:PREVIEW_CHARS],
                }
            )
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
