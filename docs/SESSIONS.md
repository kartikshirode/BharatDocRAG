# Session log

One entry per working session. Each session covers one PLAN.md week.

## Session 1 (2026-07-06): Week 1, definition and data skeleton

Scope from PLAN.md: freeze languages, sources, schema and config format; README with the related-work table; hand-checked starter set of 20-30 examples including unanswerable ones.

Shipped:

- Repo skeleton: src layout, uv packaging, pytest wiring, MIT license.
- Frozen schema (schema.py, SCHEMA_VERSION 1.0) with answerability and span consistency rules enforced by pydantic.
- Frozen experiment config format (config.py + configs/experiment.example.yaml) with content hashing for artifact paths; unknown keys rejected.
- Normalization and script validation (normalize.py): NFC plus script-block checks that catch mislabeled documents.
- Dataset tooling (dataset.py, cli.py): `indicrag validate` and `indicrag stats`.
- Starter corpus: 8 native Wikipedia articles, 2 per language, with source URL, license and retrieval date per record.
- Starter benchmark: 28 examples (6 answerable + 1 unanswerable trap per language pair of docs), spans computed from authored evidence strings.
- Global test suite: 28 tests covering schema rules, normalization, config hashing, dataset integrity and rebuild determinism.

Workflow notes:

- Temp weekly test was written, passed, and replaced by the global suite at session end, per the session rule.
- Audit ran inline after the subagent run was declined (see D-010); five findings, all fixed same session.
- Windows cp1252 console bit twice; every entry point now forces UTF-8 stdout (D-005).

Post-session addendum (same day): environment switched from uv-managed
.venv to the global Python at user request (D-012); HANDOFF.md,
REPO_MAP.md and progress/week-01.md added as standing session artifacts.

Misalignments with PLAN.md:

- PIB documents deferred in favor of Wikipedia for the starter set (D-001).
- QA pairs are author-checked only. Native-speaker verification is still open and tracked in each record's notes field. This is the main data-quality debt going into week 2.

Next session: Week 2, clean-text baseline. Ingestion, both chunkers, BGE-M3 dense index, first Recall/MRR numbers, plus CI smoke benchmark and artifact caching while the codebase is small.

## Session 2 (2026-07-06): Week 2, clean-text retrieval baseline

Scope from PLAN.md: ingestion, both chunkers, BGE-M3 dense index, first Recall/MRR numbers via pytrec_eval, config hashing wired into artifact paths, artifact caching, CI smoke benchmark.

Shipped:

- Indic sentence splitter (chunking.py): danda/double danda, period handling that survives missing spaces and decimal numbers, newline as hard boundary, short-fragment merge for initials. Checked against the real corpus, no fragment sentences (D-013).
- Both chunkers over char offsets into document text: fixed token windows with overlap, structure-aware sentence packing with hard-split fallback for oversized sentences. Coverage invariant tested: every non-whitespace char lands in a chunk.
- Embedding interface (embedding.py) with two backends: BGE-M3 through sentence-transformers, and a deterministic hashing stub that carries tests and CI (D-017).
- FAISS dense index with content-addressed caching (index.py): cache key covers corpus fingerprint, chunking, embedding model; top_k and experiment name stay out (D-015).
- Retrieval runner with full per-query traces, evaluation through pytrec_eval with chunk-overlap qrels (D-016), `indicrag run` CLI command printing a per-language metrics table.
- Configs: smoke.yaml (stub, CI), week2-bgem3-fixed.yaml, week2-bgem3-structure.yaml.
- CI workflow: tests, dataset validation, smoke run on every push.
- Global suite grew 28 to 62 tests; week 1 tests untouched and passing.
- Baseline numbers for both chunking arms in progress/week-02.md and results/week-02/.

Workflow notes:

- Temp weekly tests lived in the scratchpad, got promoted into tests/test_chunking.py, test_embedding.py, test_pipeline.py, then deleted.
- Audit ran inline again (same as D-010). Findings fixed in-session: corrupt index cache crashed instead of rebuilding, metric aggregation averaged rounded values, CLI dumped a raw traceback on not-implemented config blocks, fixed_spans could loop forever on bad direct input, README lacked the reproducible run command.
- Two environment fights, both documented in D-018: broken global TensorFlow killing the process on import (fixed with USE_TF=0 in the embedding backend) and a pyarrow too old for the installed datasets (upgraded 16 to 24).
- Docs moved under docs/ (D-019); REPO_MAP and README links updated.

Misalignments with PLAN.md:

- PLAN week 2 mentions uv setup; the project runs on global Python per D-012, so nothing to do there.
- indic-nlp-library deferred to week 3 where BM25 tokenization actually needs it (D-013).

Next session: Week 3, retrieval comparison. Add multilingual-e5-base and Qwen3-Embedding-0.6B, hybrid retrieval with bm25s and Indic-aware tokenization, reciprocal rank fusion, the one-factor-at-a-time matrix plus the chunking x embedding factorial, first failure analysis.

## Session 3 (2026-07-06): weekly-loop skill (infrastructure, no plan-week)

Designed and shipped the weekly-loop skill instead of executing a plan
week. Brainstormed topology (fresh agent per week, thin supervisor,
full autopilot, generic with per-repo config), took an 11-point design
review, reworked the gate layer to mechanical checks only, added the
crash sentinel and the never-fake-a-blocked-step rule. Wording
micro-tested with 5 fresh subagents (3 blocked-step scenarios, 2
parallel-write scenarios): 5/5 complied, including against a
false-authority prompt suggesting MTEB scores as proxy data. Repo
gained the spec, the config and D-020. Week 3 remains next and should
be the skill's supervised first run.
