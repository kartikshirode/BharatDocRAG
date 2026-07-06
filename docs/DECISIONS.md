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
