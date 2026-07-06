# Decision log

Every decision that changes a path, a format, or anything PLAN.md assumed. Newest at the bottom.

## D-001 (2026-07-06): Wikipedia instead of PIB for the starter corpus

PLAN.md day 2 says "PIB or similar native documents". The starter set uses native Wikipedia articles instead: the MediaWiki API returns exact plain text with no scraping fragility, and licensing is clean CC BY-SA 4.0 per record. PIB collection moves to the OCR/document expansion weeks where real PDFs matter. This is a deviation from the plan text, not from its intent (native, non-translated documents).

## D-002 (2026-07-06): Spans are relative to the passage, not the document

`supporting_spans` offsets index into `passage`. Documents get re-chunked constantly during experiments; passage-relative offsets survive that, document-relative ones would not.

## D-003 (2026-07-06): QA authored as evidence strings, offsets computed

Hand-writing character offsets in Indic scripts is guaranteed to produce silent errors. The authoring file (data/benchmark/authoring/dev_qa.json) carries exact evidence substrings; scripts/build_dev_set.py locates them and computes spans. A typo fails the build loudly instead of shipping a wrong offset.

## D-004 (2026-07-06): uv installed via pip --user, invoked as `python -m uv`

No system installer used. On this machine plain `uv` may not be on PATH; `python -m uv` always works.

## D-005 (2026-07-06): UTF-8 stdout everywhere on Windows

Windows consoles default to cp1252 and crash printing Indic text. Every script and the CLI reconfigure stdout to UTF-8. Found the hard way when the fetch script crashed on its first print.

## D-006 (2026-07-06): Config languages sorted before hashing

[hi, mr] and [mr, hi] describe the same experiment, so the config validator sorts and de-duplicates the language list. Otherwise the artifact cache would silently double.

## D-007 (2026-07-06): Whole starter set is split=dev

28 examples is too small to carve a test split from. The test split gets created when the dataset grows past a few hundred examples, and dev examples never migrate into it.

## D-008 (2026-07-06): Documents truncated near 4,500 chars at paragraph boundaries

Keeps starter documents readable and hand-checkable. Full-length documents arrive with the scaling weeks.

## D-009 (2026-07-06): Refetching the corpus is a destructive operation

Wikipedia text changes over time. Re-running scripts/fetch_wikipedia.py rewrites documents.jsonl and can orphan dev.jsonl passages. The breakage is loud (validate fails, build fails on missing evidence) but recovery means re-checking QA pairs, so the corpus is treated as frozen.

## D-012 (2026-07-06): Global Python environment, no virtualenv

User decision: everything installs into the global Python 3.12, no .venv
and no uv-managed environment. `python -m pip install -e ".[dev]"` is
the setup command; uv.lock was dropped and dev dependencies moved from
dependency-groups to optional-dependencies so plain pip handles them.
Reproducibility relies on pyproject version bounds instead of a
lockfile. This supersedes D-004 for day-to-day use.

## D-011 (2026-07-06): LF line endings enforced via .gitattributes

The rebuild-determinism test compares dev.jsonl bytes. With git's default
autocrlf on Windows, a fresh clone would check out CRLF while the build
script writes LF, failing the test on every machine except this one.
`* text=auto eol=lf` pins the working tree to LF everywhere.

## D-010 (2026-07-06): Week 1 audit ran inline instead of via subagent

The session workflow calls for a fresh-context audit. The subagent run was declined, so the audit ran as a manual checklist pass instead. Findings fixed: cp1252 crash risk in the CLI, order-sensitive config hash for languages, missing doc_id-in-supporting_doc_ids rule, missing LICENSE file, undocumented refetch hazard.

## D-013 (2026-07-06): In-house Indic sentence splitter, not indic-nlp-library

PLAN.md names indic-nlp-library for Indic tokenization. Week 2 only needs sentence boundaries for the structure chunker, and that fits in about 60 lines: danda and double danda always split, periods split unless they sit inside a number, newlines are hard boundaries, and fragments under 10 chars (initials like "पु. ल.") merge forward instead of becoming one-word sentences. The library still arrives in week 3, where BM25 needs real word tokenization. If failure analysis shows bad splits, the splitter is one function behind one interface; swapping it is cheap.

## D-014 (2026-07-06): Whitespace tokens are the chunk-size unit

size_tokens counts regex \S+ pieces, not model-tokenizer tokens. Crude for agglutinative Tamil, but it is the same yardstick for both strategies, which is what a chunking comparison needs. Model-tokenizer budgets matter once a context window can actually overflow; revisit then.

## D-015 (2026-07-06): Index cache key is narrower than the config hash

Embeddings are the expensive artifact. Changing top_k or renaming an experiment must never re-embed the corpus, so artifacts/index/<key> is keyed only by what changes the index: languages, source_type, chunking config, embedding model, and a fingerprint of the selected corpus content. Run outputs (traces, metrics) live separately under artifacts/runs/<name>-<confighash>. batch_size is excluded from the key: it changes speed, not output.

## D-016 (2026-07-06): Relevance is chunk-level passage overlap

A retrieved chunk counts as relevant when it overlaps the gold passage span inside the example's document. Document-level relevance would be nearly free with 8 documents, any system would score high. Both chunkers cover every non-whitespace character, so an answerable query always has at least one relevant chunk; evaluation raises if that invariant breaks instead of scoring garbage. Unanswerable traps get traced but stay out of retrieval metrics. MRR is reported at depth 10; the run is truncated before scoring, so recip_rank from trec_eval is exactly MRR@10.

## D-017 (2026-07-06): Stub embedder is a first-class backend

embedding.model "stub" selects a deterministic character-trigram hashing embedder: no downloads, no torch, and enough lexical signal that tests can assert real rankings. The test suite and the CI smoke benchmark run on it, which let sentence-transformers move to the optional [embeddings] extra; CI installs stay small. Stub numbers mean nothing beyond "the pipeline runs end to end".

## D-018 (2026-07-06): USE_TF=0 forced, pyarrow upgraded 16 to 24

Two environment landmines surfaced while wiring BGE-M3. The global TensorFlow install kills the process with an access violation (exit code 5, no traceback) the moment transformers imports it; the embedding backend now sets USE_TF=0 before importing sentence-transformers, and nothing in this project needs TF. Separately, the installed datasets 4.8.4 calls pyarrow.json_(), which pyarrow 16.1.0 lacks, so pyarrow moved to 24.0.0. Neither package is a direct dependency of this repo.

## D-019 (2026-07-06): Project docs live under docs/

PLAN.md, HANDOFF.md, REPO_MAP.md and progress/ moved from the repo root into docs/ (user move, committed in the week 2 session). The root keeps README, LICENSE and packaging files only.

## D-020 (2026-07-06): Weekly workflow encoded as the weekly-loop skill

The 9-step session workflow now lives as a generic skill in the user's
global skills directory; this repo carries only .claude/weekly-loop.md
(paths, gate commands, markers, blocked-triggers). Weeks can run on
autopilot under /loop: one fresh agent per week, mechanical gates
verified by a supervisor, halt on PLAN-DONE, GATE-FAIL,
BLOCKED-ON-USER or DIRTY-TREE. Design spec:
docs/specs/2026-07-06-weekly-loop-skill-design.md. First run must be
a supervised one-shot of week 3 before unattended looping.

## D-021 (2026-07-06): Audit occurrence is a mechanical gate

Reviewer finding: audit delivery was guaranteed but execution was
honor-system. The week-agent now writes the auditor's findings
verbatim to docs/audit/week-NN.md ending with a "Findings: N" line,
and the supervisor gates on that file plus marker. Also added: the
checkpoint_every loop knob (IndicRAG stays on full autopilot, risk
stated in the skill), and stale-sentinel guidance for human commits
made during halts. Fix-agent diffs stay unaudited by choice.
