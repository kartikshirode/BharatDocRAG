# Repo map

Update this file whenever the structure changes.

```
README.md                   thesis, related-work table, quickstart, baseline command
LICENSE                     MIT for code; dataset text is CC BY-SA 4.0
pyproject.toml              packaging; install with: python -m pip install -e ".[dev]"
                            BGE-M3 runs need the extra: ".[embeddings]"
.gitattributes              forces LF endings (byte-deterministic data files, D-011)
.gitignore                  keeps artifacts/ and caches out of git

.github/workflows/
  ci.yml                    smoke benchmark on every push: tests, validate, stub run

configs/
  experiment.example.yaml   frozen experiment config format; unknown keys are errors
  smoke.yaml                CI config: stub embedder, completes in seconds
  week2-bgem3-fixed.yaml    baseline, fixed-token chunking arm
  week2-bgem3-structure.yaml  baseline, structure-aware chunking arm

data/
  README.md                 data card: sources, licensing, build rules
  raw/documents.jsonl       starter corpus, 8 native Wikipedia articles with provenance
  benchmark/
    authoring/dev_qa.json   hand-authored QA with exact evidence strings (edit HERE)
    dev.jsonl               built benchmark set (never edit by hand; rebuild instead)

docs/
  PLAN.md                   project plan, week-by-week; the source of truth for scope
  HANDOFF.md                session handoff; read first, rewritten every session
  REPO_MAP.md               this file
  DECISIONS.md              numbered decision log (D-001...), every deviation from plan
  SESSIONS.md               session journal, one entry per working session
  progress/
    week-01.md              weekly snapshots: scope, delivered, numbers, debts
    week-02.md

results/
  week-02/                  committed metrics and traces for the baseline runs

scripts/
  fetch_wikipedia.py        corpus fetcher (MediaWiki API); refetch is destructive, D-009
  build_dev_set.py          builds dev.jsonl from authoring file, computes spans

src/indicrag_bench/
  __init__.py               package version
  schema.py                 frozen dataset schema v1.0 (pydantic), languages list
  normalize.py              NFC + whitespace cleanup, script-vs-language validation
  config.py                 experiment config models, content hashing, artifact paths
  dataset.py                JSONL io, cross-record validation, stats
  chunking.py               Indic sentence splitting, fixed + structure chunkers
  embedding.py              BGE-M3 via sentence-transformers, stub hashing backend
  index.py                  FAISS IndexFlatIP build/load, content-addressed cache (D-015)
  retrieval.py              top-k search with per-query traces
  evaluate.py               chunk-overlap qrels + pytrec_eval metrics (D-016)
  pipeline.py               end-to-end runner behind `indicrag run`
  cli.py                    `indicrag validate`, `stats` and `run`

artifacts/                  (gitignored) index cache and run outputs
  index/<key>/              chunks.jsonl, index.faiss, manifest.json
  runs/<name>-<hash>/       traces.jsonl, metrics.json, config.json

tests/                      global suite (62 tests), grows every week, never per-week temp
  test_schema.py            schema rules
  test_normalize.py         normalization and script detection
  test_config.py            config loading and hash behavior
  test_dataset.py           shipped-dataset integrity, rebuild determinism
  test_chunking.py          sentence boundaries, both chunkers, coverage invariant
  test_embedding.py         stub embedder contract
  test_pipeline.py          index caching, qrels invariant, metrics math, end-to-end run
```
