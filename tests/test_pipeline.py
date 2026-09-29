"""Index caching, qrels construction, metric math, and one full
end-to-end run over the shipped dataset on the stub embedder.

These are the tests that would catch a silently wrong benchmark:
a cache returning stale artifacts, a gold passage with no relevant
chunk, or metric aggregation drifting from what trec_eval computes.
"""

from pathlib import Path

import pytest

from indicrag_bench.config import ExperimentConfig
from indicrag_bench.dataset import load_documents, load_examples
from indicrag_bench.embedding import get_embedder
from indicrag_bench.evaluate import build_qrels, evaluate_traces
from indicrag_bench.index import build_or_load_index, corpus_fingerprint, index_key
from indicrag_bench.pipeline import run_experiment

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "data" / "raw" / "documents.jsonl"
DEV = REPO / "data" / "benchmark" / "dev.jsonl"


def stub_cfg(**overrides) -> ExperimentConfig:
    base = dict(
        name="testcfg",
        languages=["hi", "mr", "ta", "gu"],
        chunking={"strategy": "structure", "size_tokens": 128, "overlap_tokens": 16},
        embedding={"model": "stub", "batch_size": 32},
        retrieval={"mode": "dense", "top_k": 10},
    )
    base.update(overrides)
    return ExperimentConfig.model_validate(base)


class TestIndexCaching:
    def test_second_build_hits_cache(self, tmp_path):
        docs = load_documents(DOCS)
        emb = get_embedder("stub")
        first = build_or_load_index(stub_cfg(), docs, emb, tmp_path)
        second = build_or_load_index(stub_cfg(), docs, emb, tmp_path)
        assert not first.cached
        assert second.cached
        assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in second.chunks]

    def test_force_rebuilds(self, tmp_path):
        docs = load_documents(DOCS)
        emb = get_embedder("stub")
        build_or_load_index(stub_cfg(), docs, emb, tmp_path)
        again = build_or_load_index(stub_cfg(), docs, emb, tmp_path, force=True)
        assert not again.cached

    def test_corrupt_cache_is_a_miss_not_a_crash(self, tmp_path):
        docs = load_documents(DOCS)
        emb = get_embedder("stub")
        first = build_or_load_index(stub_cfg(), docs, emb, tmp_path)
        (first.dir / "chunks.jsonl").write_text("{not json", encoding="utf-8")
        rebuilt = build_or_load_index(stub_cfg(), docs, emb, tmp_path)
        assert not rebuilt.cached

    def test_key_ignores_retrieval_but_tracks_chunking(self):
        docs = load_documents(DOCS)
        fp = corpus_fingerprint(docs)
        base = index_key(stub_cfg(), fp)
        other_topk = index_key(
            stub_cfg(retrieval={"mode": "dense", "top_k": 5}), fp
        )
        other_chunker = index_key(
            stub_cfg(chunking={"strategy": "fixed", "size_tokens": 128, "overlap_tokens": 16}),
            fp,
        )
        assert base == other_topk
        assert base != other_chunker

    def test_key_tracks_corpus_content(self):
        docs = load_documents(DOCS)
        fp_full = corpus_fingerprint(docs)
        fp_partial = corpus_fingerprint(docs[:4])
        assert index_key(stub_cfg(), fp_full) != index_key(stub_cfg(), fp_partial)


class TestQrels:
    def test_every_answerable_query_has_relevant_chunks(self, tmp_path):
        docs = load_documents(DOCS)
        examples = load_examples(DEV)
        for strategy in ("fixed", "structure"):
            cfg = stub_cfg(
                chunking={"strategy": strategy, "size_tokens": 64, "overlap_tokens": 8}
            )
            dense = build_or_load_index(cfg, docs, get_embedder("stub"), tmp_path)
            qrels = build_qrels(examples, {d.doc_id: d for d in docs}, dense.chunks)
            assert len(qrels) == 24
            assert all(len(rels) >= 1 for rels in qrels.values())


class TestEvaluate:
    def test_hand_computed_metrics(self):
        qrels = {"q1": {"c1": 1}, "q2": {"c9": 1}}
        traces = [
            {
                "example_id": "q1",
                "language": "hi",
                "query": "x",
                "answerable": True,
                "results": [
                    {"chunk_id": "c1", "score": 0.9},
                    {"chunk_id": "c2", "score": 0.5},
                ],
            },
            {
                "example_id": "q2",
                "language": "ta",
                "query": "y",
                "answerable": True,
                "results": [
                    {"chunk_id": f"c{i}", "score": 1.0 - i / 10} for i in range(1, 6)
                ],
            },
        ]
        m = evaluate_traces(traces, qrels)
        assert m["overall"]["recall@1"] == 0.5
        assert m["overall"]["recall@5"] == 0.5
        assert m["per_query"]["q1"]["mrr@10"] == 1.0
        assert m["per_query"]["q2"]["mrr@10"] == 0.0
        assert m["by_language"]["hi"]["recall@1"] == 1.0

    def test_missing_query_in_traces_raises(self):
        qrels = {"q1": {"c1": 1}}
        with pytest.raises(ValueError):
            evaluate_traces([], qrels)


class TestEndToEnd:
    def test_full_run_on_shipped_dataset(self, tmp_path):
        result = run_experiment(
            stub_cfg(),
            documents_path=DOCS,
            examples_path=DEV,
            artifacts_root=tmp_path,
        )
        m = result["metrics"]
        assert m["n_queries"] == 24
        assert m["n_traced"] == 28
        assert m["n_unanswerable_traced"] == 4
        assert set(m["by_language"]) == {"hi", "mr", "ta", "gu"}
        for key in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
            assert 0.0 <= m["overall"][key] <= 1.0
        run_dir = Path(result["run_dir"])
        for artifact in ("traces.jsonl", "metrics.json", "config.json"):
            assert (run_dir / artifact).exists()

    def test_full_hybrid_run_on_shipped_dataset(self, tmp_path):
        # Week 2 asserted hybrid mode fails loudly; week 3 implemented it,
        # so the assertion flipped to a real end-to-end run.
        cfg = stub_cfg(name="testcfg-hybrid", retrieval={"mode": "hybrid", "top_k": 10})
        result = run_experiment(
            cfg, documents_path=DOCS, examples_path=DEV, artifacts_root=tmp_path
        )
        m = result["metrics"]
        assert m["n_queries"] == 24
        assert m["n_traced"] == 28
        for key in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
            assert 0.0 <= m["overall"][key] <= 1.0
        # Hybrid traces must say which side of the fusion produced each hit.
        import json

        run_dir = Path(result["run_dir"])
        first = json.loads(
            (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        for row in first["results"]:
            assert "dense_rank" in row and "sparse_rank" in row
            assert row["dense_rank"] is not None or row["sparse_rank"] is not None

    def test_reranker_block_fails_loudly(self, tmp_path):
        cfg = stub_cfg(reranker={"model": "BAAI/bge-reranker-v2-m3", "top_k_in": 20})
        with pytest.raises(NotImplementedError):
            run_experiment(
                cfg, documents_path=DOCS, examples_path=DEV, artifacts_root=tmp_path
            )
