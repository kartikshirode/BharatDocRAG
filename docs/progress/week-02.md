# Week 2: clean-text retrieval baseline

Status: done (2026-07-06, session 2)

## Scope vs delivered

| Planned (PLAN.md week 2) | Delivered |
|---|---|
| Ingestion and both chunkers | yes: fixed token windows and structure-aware sentence packing, both over char offsets (Indic splitter, D-013) |
| BGE-M3 dense index in FAISS | yes: IndexFlatIP over normalized vectors, exact search |
| First Recall/MRR numbers via pytrec_eval | yes, table below, per-query traces saved per run |
| Config hashing and artifact caching | yes: content-addressed index cache (D-015), run dirs keyed by config hash |
| CI smoke benchmark | yes: GitHub Actions runs tests, validation and a stub end-to-end run on every push |

## Numbers

24 answerable dev queries, 8 documents chunked to 21 chunks at 256/32, BGE-M3 dense, top 10. Full metrics and traces in results/week-02/.

| metric | fixed | structure |
|---|---|---|
| recall@1 | 0.6319 | 0.6875 |
| recall@5 | 0.9514 | 0.9792 |
| recall@10 | 1.0000 | 1.0000 |
| mrr@10 | 0.9792 | 0.9792 |
| ndcg@10 | 0.9680 | 0.9670 |

Reading these honestly:

- recall@10 is saturated by construction: 10 retrieved from a 21-chunk corpus. recall@1 and recall@5 carry the signal until the corpus grows.
- Structure-aware chunking is ahead at both cutoffs. The gap sits mostly in Marathi (recall@5 0.9167 vs 0.8056) and Gujarati recall@1 (0.9167 vs 0.7500).
- The stub embedder on the same structure config scores recall@5 0.8333, so BGE-M3 buys about 15 points of recall@5 over pure lexical matching even on this small set.
- Both arms score identical mrr@10 (0.9792): the first relevant chunk is almost always at rank 1, chunking mostly moves what happens further down the list.

## Decisions this week

D-013 in-house Indic sentence splitter. D-014 whitespace tokens as chunk-size unit. D-015 narrow index cache key. D-016 chunk-level passage-overlap relevance. D-017 stub embedder as first-class backend. D-018 USE_TF=0 plus pyarrow upgrade. D-019 docs moved under docs/. Full text in docs/DECISIONS.md.

## Audit

Ran inline (same setup as D-010). Findings fixed in-session: corrupt index cache crashed instead of rebuilding, metric aggregation averaged rounded per-query values, CLI printed a raw traceback for not-yet-implemented config blocks, fixed_spans could loop forever when called directly with bad overlap, README had no reproducible run command.

## Debts carried forward

- Native-speaker verification of QA pairs, still the top data-quality item.
- Corpus is 8 documents; recall@10 means nothing until it grows. Grow it before drawing chunking conclusions.
- BGE-M3 sparse signals unused so far; dense-only this week, hybrid lands next week.
- Traces only eyeballed. The real failure analysis is week 3 scope.

## Next week

Week 3: retrieval comparison. Two more embedding models (multilingual-e5-base needs query/passage prefixes, so the embedder interface grows prefix support; Qwen3-Embedding-0.6B), hybrid retrieval with bm25s and Indic-aware tokenization, reciprocal rank fusion, the one-factor matrix plus the chunking x embedding factorial, first failure write-up.
