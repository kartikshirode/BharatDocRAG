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
