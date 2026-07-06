# IndicRAG Bench

An end-to-end benchmark for Indian-language document RAG. It measures what actually breaks when you run retrieval-augmented generation over Hindi, Marathi, Tamil, and Gujarati documents: OCR quality, chunking, embeddings, hybrid retrieval, reranking, and grounded answer generation, scored component by component with latency and cost alongside quality.

## Why another benchmark

Good Indic benchmarks exist. None of them evaluate the full document pipeline.

| Benchmark | Retrieval | Generation | OCR track | Native docs | Chunking ablations | Latency/cost | Abstention |
|---|---|---|---|---|---|---|---|
| IndicRAGSuite / IndicMSMarco (2025) | yes | yes | no | no (translated MS MARCO) | no | no | no |
| Indic QA Benchmark (2024) | no | yes | no | partial | no | no | no |
| IndicSQuAD (2025) | no | extractive QA | no | no (translated SQuAD) | no | no | no |
| IndicGenBench (2024) | no | yes | no | no (translated) | no | no | no |
| MIRAGE-Bench (2024) | yes | yes | no | no | no | no | no |
| **IndicRAG Bench** | yes | yes | yes | yes | yes | yes | yes |

Real Indian-language RAG starts from a scanned PDF, not from a clean translated query set. This benchmark keeps the whole path in view, from page image to cited answer, and reports where each language's pipeline falls apart.

## Success criteria

- A published dataset of native documents and queries in 4 languages, with license and provenance per record, including an unanswerable subset.
- Reproducible experiment runs: every config hashes into its artifact paths, identical configs never recompute.
- Per-language recommendations backed by numbers: best retrieval config, best OCR-aware config, best latency-quality tradeoff.
- LLM-judge scores calibrated against human labels per language before any judge metric is trusted.
- Everything runs on free resources: local machine, Kaggle/Colab free GPU, open weights, free API tiers.

## Status

Week 1 done: schema and config format frozen, validation tooling, starter dataset (8 native Wikipedia documents, 28 hand-built examples across hi/mr/ta/gu including unanswerable ones).

## Layout

```
configs/     experiment configs (YAML, frozen format, hashed)
data/raw/    source documents with provenance
data/benchmark/  benchmark examples (JSONL, schema-validated)
docs/        decision log and session log
scripts/     data builders (fetch, dev-set build)
src/indicrag_bench/  schema, normalization, config, validation CLI
tests/       global test suite
```

## Quickstart

Installs into the global Python (3.12+), no virtualenv:

```
python -m pip install -e ".[dev]"
indicrag validate
indicrag stats
pytest
```

## Data schema

Each benchmark example carries: `doc_id`, `language`, `source_type`, `source_url`, `license`, `passage`, `query`, `query_language`, `answerable`, `reference_answer`, `supporting_doc_ids`, `supporting_spans` (character offsets into the passage), `difficulty`, `split`, `notes`. See [src/indicrag_bench/schema.py](src/indicrag_bench/schema.py); the schema is frozen, changes need a decision-log entry and a version bump.

## Roadmap

Follows [PLAN.md](PLAN.md): clean-text retrieval baseline, retrieval comparison across embeddings and hybrid modes, OCR track with downstream impact measurement, reranking and grounded generation, judge calibration, ablations, final report. One week per stage.
