# Repo map

Update this file whenever the structure changes.

```
PLAN.md                     project plan, week-by-week; the source of truth for scope
README.md                   thesis, related-work table, quickstart
HANDOFF.md                  session handoff; read first, rewritten every session
REPO_MAP.md                 this file
LICENSE                     MIT for code; dataset text is CC BY-SA 4.0
pyproject.toml              packaging; install with: python -m pip install -e ".[dev]"
.gitattributes              forces LF endings (byte-deterministic data files, D-011)

configs/
  experiment.example.yaml   frozen experiment config format; unknown keys are errors

data/
  README.md                 data card: sources, licensing, build rules
  raw/documents.jsonl       starter corpus, 8 native Wikipedia articles with provenance
  benchmark/
    authoring/dev_qa.json   hand-authored QA with exact evidence strings (edit HERE)
    dev.jsonl               built benchmark set (never edit by hand; rebuild instead)

docs/
  DECISIONS.md              numbered decision log (D-001...), every deviation from plan
  SESSIONS.md               session journal, one entry per working session

progress/
  week-01.md                weekly snapshot: scope, delivered, numbers, debts

scripts/
  fetch_wikipedia.py        corpus fetcher (MediaWiki API); refetch is destructive, D-009
  build_dev_set.py          builds dev.jsonl from authoring file, computes spans

src/indicrag_bench/
  __init__.py               package version
  schema.py                 frozen dataset schema v1.0 (pydantic), languages list
  normalize.py              NFC + whitespace cleanup, script-vs-language validation
  config.py                 experiment config models, content hashing, artifact paths
  dataset.py                JSONL io, cross-record validation, stats
  cli.py                    `indicrag validate` and `indicrag stats`

tests/                      global suite (28 tests), grows every week, never per-week temp
  test_schema.py            schema rules
  test_normalize.py         normalization and script detection
  test_config.py            config loading and hash behavior
  test_dataset.py           shipped-dataset integrity, rebuild determinism
```
