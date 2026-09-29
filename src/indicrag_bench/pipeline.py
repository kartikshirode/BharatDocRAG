"""End-to-end retrieval experiment: chunk, embed, index, retrieve, score.

One call runs a config against the dataset and leaves two artifact
sets behind:

    artifacts/index/<index_key>/       cached, shared across runs
    artifacts/runs/<name>-<confhash>/  traces.jsonl, metrics.json, config.json

Dense and hybrid retrieval both work as of week 3. Hybrid builds a BM25
index in memory over the same chunks the dense index holds and fuses
the two rankings with RRF. Rerankers and generators are declared in the
config format already, but asking for them here fails loudly instead of
being silently skipped.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from indicrag_bench.config import ExperimentConfig, config_hash
from indicrag_bench.dataset import load_documents, load_examples, write_jsonl
from indicrag_bench.embedding import get_embedder
from indicrag_bench.evaluate import build_qrels, evaluate_traces
from indicrag_bench.index import build_or_load_index
from indicrag_bench.retrieval import run_queries
from indicrag_bench.sparse import SparseIndex


def run_experiment(
    cfg: ExperimentConfig,
    documents_path: str | Path = "data/raw/documents.jsonl",
    examples_path: str | Path = "data/benchmark/dev.jsonl",
    artifacts_root: str | Path = "artifacts",
    force: bool = False,
) -> dict:
    if cfg.reranker is not None or cfg.generator is not None:
        raise NotImplementedError(
            "reranker and generator stages land in week 5; drop those config blocks"
        )

    documents = load_documents(documents_path)
    examples = [
        ex
        for ex in load_examples(examples_path)
        if ex.language in cfg.languages and ex.source_type == cfg.source_type
    ]
    if not examples:
        raise ValueError(
            f"no examples match languages={cfg.languages} "
            f"source_type={cfg.source_type.value}"
        )

    embedder = get_embedder(cfg.embedding.model)
    dense = build_or_load_index(cfg, documents, embedder, artifacts_root, force)
    sparse = SparseIndex(dense.chunks) if cfg.retrieval.mode == "hybrid" else None
    traces = run_queries(
        examples,
        embedder,
        dense,
        cfg.retrieval.top_k,
        cfg.embedding.batch_size,
        sparse=sparse,
        rrf_k=cfg.retrieval.rrf_k,
    )

    documents_by_id = {d.doc_id: d for d in documents}
    qrels = build_qrels(examples, documents_by_id, dense.chunks)
    metrics = evaluate_traces(traces, qrels)
    metrics["n_traced"] = len(traces)
    metrics["n_unanswerable_traced"] = sum(1 for t in traces if not t["answerable"])

    run_dir = Path(artifacts_root) / "runs" / f"{cfg.name}-{config_hash(cfg)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "traces.jsonl", traces)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    provenance = {
        "config": cfg.model_dump(mode="json"),
        "config_hash": config_hash(cfg),
        "index_key": dense.key,
        "index_cached": dense.cached,
        "n_chunks": len(dense.chunks),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    return {
        "run_dir": str(run_dir),
        "index_key": dense.key,
        "index_cached": dense.cached,
        "n_chunks": len(dense.chunks),
        "metrics": metrics,
    }
