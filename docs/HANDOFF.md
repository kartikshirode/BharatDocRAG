# Handoff

Read this first when starting a session. Rewrite it at the end of every session so the next one starts warm.

## Project in one line

IndicRAG Bench: an end-to-end benchmark for Indian-language document RAG (hi, mr, ta, gu) measuring OCR, chunking, retrieval, reranking and grounded generation, on zero budget (open weights and free tiers only, see PLAN.md "Zero-budget ground rules").

## Current state

Week 2 done (2026-07-06). The clean-text retrieval baseline works end to end: both chunkers, BGE-M3 dense index in FAISS with content-addressed caching, pytrec_eval metrics with per-query traces, `indicrag run` CLI, CI smoke benchmark on the stub embedder. 62 global tests pass. Headline numbers (24 queries, dense BGE-M3, top 10): structure chunking recall@5 0.9792 / mrr@10 0.9792, fixed chunking recall@5 0.9514. Details and caveats in [progress/week-02.md](progress/week-02.md).

## Environment

Global Python 3.12, no virtualenv (D-012). Setup on a fresh machine:

```
python -m pip install -e ".[dev]"
python -m pip install -e ".[embeddings]"   # only for real BGE-M3 runs
```

BGE-M3 (~2 GB) is cached under ~/.cache/huggingface. Two machine quirks, both documented in D-018: the global TensorFlow is broken and would crash any process that imports it, so the embedding backend forces USE_TF=0 itself; and huggingface.co connections are flaky from here. If a model download stalls on read timeouts, kill it, pull the missing files one by one with hf_hub_download (retry loop), then run with HF_HUB_OFFLINE=1.

Daily commands: `indicrag validate`, `indicrag stats`, `indicrag run --config configs/smoke.yaml`, `pytest`. Real runs: `indicrag run --config configs/week2-bgem3-structure.yaml` (cached index makes re-runs cheap).

## Session rules

- One session = one PLAN.md week. Do not span two weeks.
- Order: read plan, plan session, check resources, implement, temp weekly tests, fix, fresh-context audit, fix, delete temp tests, extend global tests, check compatibility with previous weeks.
- Document everything: decisions in docs/DECISIONS.md (numbered), session journal in docs/SESSIONS.md, weekly snapshot in docs/progress/week-NN.md, this file rewritten, docs/REPO_MAP.md updated if the structure changed.
- Commit in 3+ logical commits, plain descriptive messages, no push.

## Next task: Week 3, retrieval comparison

From PLAN.md: add multilingual-e5-base and Qwen3-Embedding-0.6B, hybrid retrieval (bm25s + dense with reciprocal rank fusion), Indic-aware BM25 tokenization via indic-nlp-library, run the one-factor-at-a-time matrix plus the chunking x embedding factorial, write the first failure analysis from the saved traces.

Watch out for:

- E5 needs "query: " and "passage: " prefixes; the Embedder interface must grow prefix support without changing stub or BGE-M3 behavior (their index keys must not shift).
- The corpus is 8 documents / 21 chunks; recall@10 is saturated. Either grow the corpus first or keep conclusions at recall@1/@5. Growing it means new QA authoring work.
- bm25s and indic-nlp-library are new dependencies; check wheels exist for Windows py312 before committing to them.
- Qwen3-Embedding-0.6B is ~1.2 GB and huggingface downloads stall on this connection; leave time or pre-fetch with the retry loop.

## Open debts

- QA pairs need native-speaker verification (tracked in each record's notes field).
- PIB document collection deferred to the OCR weeks (D-001).
- No test split yet, intentional until the dataset grows (D-007).
- BGE-M3 sparse output unused; worth wiring when hybrid retrieval lands.
