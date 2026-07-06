# Data

## raw/documents.jsonl

Starter corpus: 8 native Wikipedia articles (2 per language for hi, mr, ta, gu), fetched via the MediaWiki TextExtracts API, NFC-normalized, truncated at a paragraph boundary near 4,500 characters. Each record carries `source_url`, `license` (CC BY-SA 4.0), and the `retrieved` date. The text is a snapshot; refetching changes it and invalidates the benchmark passages, so treat the file as frozen.

## benchmark/dev.jsonl

28 examples, 7 per language: 6 answerable and 1 unanswerable each. Built from `benchmark/authoring/dev_qa.json` by `scripts/build_dev_set.py`, which locates the authored evidence string in the document, takes its paragraph as the gold passage, and computes `supporting_spans` mechanically. Never edit dev.jsonl by hand; edit the authoring file and rebuild.

Unanswerable examples are traps on purpose: each passage looks topically right and contains a nearby fact (construction duration instead of cost, upbringing village instead of birth city) but not the asked one.

QA pairs were written by the project author against the native articles and still need native-speaker verification; each record's `notes` field tracks this.
