# Week 1: definition, data skeleton, prior art

Status: done (2026-07-06, session 1)

## Scope vs delivered

| Planned (PLAN.md week 1) | Delivered |
|---|---|
| Freeze languages, sources, schema, config format | yes: hi/mr/ta/gu, schema v1.0, config format with hashing |
| Related-work comparison table in README | yes, 5 benchmarks compared |
| Hand-checked starter set, 20-30 examples, some unanswerable | 28 examples, 4 unanswerable traps |

## Numbers

- Documents: 8 (2 per language), mean 3,572 chars, all with source URL + license + retrieval date
- Examples: 28 total, 7 per language; 24 answerable with machine-computed evidence spans; difficulty 9 easy / 11 medium / 8 hard
- Tests: 28 global, all passing; validator: 0 errors, 0 warnings

## Decisions this week

D-001 Wikipedia over PIB for starter corpus. D-002 passage-relative spans. D-003 evidence-string authoring. D-005 UTF-8 stdout on Windows. D-006 sorted languages in config hash. D-009 frozen corpus rule. D-011 LF endings. D-012 global Python, no venv. Full text in docs/DECISIONS.md.

## Audit

Ran inline (subagent declined, D-010). 5 findings, all fixed in-session: CLI encoding crash risk, order-sensitive config hash, missing doc_id consistency rule, missing LICENSE, undocumented refetch hazard.

## Debts carried forward

- Native-speaker verification of all 28 QA pairs (highest priority for data quality)
- PIB/government documents deferred to OCR weeks
- No test split until the dataset grows

## Next week

Week 2: clean-text baseline. Ingestion, 2 chunkers, BGE-M3 + FAISS dense index, Recall@5 / MRR@10 via pytrec_eval, per-query traces, artifact caching wired to config hashes, CI smoke benchmark.
