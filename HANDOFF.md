# Handoff

Read this first when starting a session. Rewrite it at the end of every session so the next one starts warm.

## Project in one line

IndicRAG Bench: an end-to-end benchmark for Indian-language document RAG (hi, mr, ta, gu) measuring OCR, chunking, retrieval, reranking and grounded generation, on zero budget (open weights and free tiers only, see PLAN.md "Zero-budget ground rules").

## Current state

Week 1 done (2026-07-06). Schema and config format are frozen, validation tooling works, starter dataset shipped: 8 native Wikipedia documents, 28 examples (24 answerable, 4 unanswerable traps), all split=dev. 28 global tests pass. Details in [progress/week-01.md](progress/week-01.md).

## Environment

Global Python 3.12, no virtualenv (D-012). Setup on a fresh machine:

```
python -m pip install -e ".[dev]"
```

Daily commands: `indicrag validate`, `indicrag stats`, `pytest`. Data builders: `python scripts/fetch_wikipedia.py` (careful, see D-009), `python scripts/build_dev_set.py`.

## Session rules

- One session = one PLAN.md week. Do not span two weeks.
- Order: read plan, plan session, check resources, implement, temp weekly tests, fix, fresh-context audit, fix, delete temp tests, extend global tests, check compatibility with previous weeks.
- Document everything: decisions in docs/DECISIONS.md (numbered), session journal in docs/SESSIONS.md, weekly snapshot in progress/week-NN.md, this file rewritten, REPO_MAP.md updated if the structure changed.
- Commit in 3+ logical commits, plain descriptive messages, no push.

## Next task: Week 2, clean-text baseline

From PLAN.md: ingestion, fixed and structure-aware chunking, BGE-M3 dense index (FAISS), first Recall@5 / MRR@10 numbers via pytrec_eval, per-query traces. Also set up config hashing in artifact paths (module exists, wire it), artifact caching, and the CI smoke benchmark (GitHub Actions, tiny corpus, CPU-only) while the codebase is small.

Watch out for: sentence splitting needs Indic-aware boundaries (danda, no space after periods in some text); BGE-M3 download is ~2 GB, first run is slow; keep the smoke benchmark on a small CPU-friendly embedding model or a stub.

## Open debts

- QA pairs need native-speaker verification (tracked in each record's notes field).
- PIB document collection deferred to the OCR weeks (D-001).
- No test split yet, intentional until the dataset grows (D-007).
