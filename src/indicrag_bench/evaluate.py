"""Retrieval scoring via pytrec_eval.

Hand-rolled nDCG is a classic source of silently wrong benchmarks, so
the trec_eval C implementation does all the math here. This module only
builds qrels and the run dict, then aggregates per-query scores.

Relevance is chunk-level: a chunk counts as relevant when it overlaps
the gold passage span inside the example's document. Chunks cover every
non-whitespace character of a document, so an answerable query always
has at least one relevant chunk; if it does not, something upstream
broke and this module raises instead of scoring garbage.

The run is truncated to depth 10 before scoring, which makes
recip_rank exactly MRR@10 and leaves the other cut measures untouched.
"""

from __future__ import annotations

import pytrec_eval

from indicrag_bench.chunking import Chunk
from indicrag_bench.schema import BenchmarkExample, DocumentRecord

EVAL_DEPTH = 10

# pytrec_eval measure name -> report key
MEASURES = {
    "recall_1": "recall@1",
    "recall_5": "recall@5",
    "recall_10": "recall@10",
    "recip_rank": "mrr@10",
    "ndcg_cut_10": "ndcg@10",
}


def relevant_chunk_ids(
    example: BenchmarkExample,
    document: DocumentRecord,
    chunks_by_doc: dict[str, list[Chunk]],
) -> set[str]:
    # find() takes the first occurrence. If the passage text repeats in the
    # document, any chunk holding that same text is equally good evidence,
    # so anchoring to the first copy is safe.
    passage_start = document.text.find(example.passage)
    if passage_start < 0:
        raise ValueError(
            f"{example.example_id}: passage not found in document {example.doc_id}"
        )
    passage_end = passage_start + len(example.passage)
    relevant = {
        c.chunk_id
        for c in chunks_by_doc.get(example.doc_id, [])
        if c.start < passage_end and c.end > passage_start
    }
    if not relevant:
        raise ValueError(
            f"{example.example_id}: no chunk overlaps the gold passage in "
            f"{example.doc_id}; chunking should cover the whole document"
        )
    return relevant


def build_qrels(
    examples: list[BenchmarkExample],
    documents: dict[str, DocumentRecord],
    chunks: list[Chunk],
) -> dict[str, dict[str, int]]:
    """Chunk-level qrels for the answerable examples only."""
    chunks_by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        chunks_by_doc.setdefault(c.doc_id, []).append(c)

    qrels: dict[str, dict[str, int]] = {}
    for ex in examples:
        if not ex.answerable:
            continue
        doc = documents.get(ex.doc_id)
        if doc is None:
            raise ValueError(f"{ex.example_id}: unknown doc_id {ex.doc_id!r}")
        qrels[ex.example_id] = {
            chunk_id: 1 for chunk_id in relevant_chunk_ids(ex, doc, chunks_by_doc)
        }
    return qrels


def evaluate_traces(
    traces: list[dict], qrels: dict[str, dict[str, int]]
) -> dict:
    """Score traces against qrels, aggregated overall and by language."""
    run: dict[str, dict[str, float]] = {}
    language_of: dict[str, str] = {}
    for t in traces:
        qid = t["example_id"]
        if qid not in qrels:
            continue
        run[qid] = {
            r["chunk_id"]: float(r["score"]) for r in t["results"][:EVAL_DEPTH]
        }
        language_of[qid] = t["language"]
    missing = sorted(set(qrels) - set(run))
    if missing:
        raise ValueError(f"qrels queries missing from traces: {missing}")

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(MEASURES))
    raw = evaluator.evaluate(run)
    # Aggregate from the raw scores; rounding happens only at the edges.
    exact = {
        qid: {MEASURES[m]: v for m, v in scores.items()} for qid, scores in raw.items()
    }
    per_query = {
        qid: {key: round(v, 4) for key, v in scores.items()}
        for qid, scores in exact.items()
    }

    def mean_over(qids: list[str]) -> dict[str, float]:
        return {
            key: round(sum(exact[q][key] for q in qids) / len(qids), 4)
            for key in MEASURES.values()
        }

    all_qids = sorted(per_query)
    by_language: dict[str, dict] = {}
    for lang in sorted(set(language_of.values())):
        lang_qids = [q for q in all_qids if language_of[q] == lang]
        by_language[lang] = {"n_queries": len(lang_qids), **mean_over(lang_qids)}

    return {
        "n_queries": len(all_qids),
        "overall": mean_over(all_qids),
        "by_language": by_language,
        "per_query": per_query,
    }
