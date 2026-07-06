"""Global tests over the shipped dataset and the dataset-level validator.

These run against the real repo artifacts on purpose: the dataset is a
deliverable, and a regression here means the benchmark itself broke.
"""

import json
import subprocess
import sys
from pathlib import Path

from indicrag_bench.dataset import load_examples, validate_dataset, write_jsonl
from indicrag_bench.schema import LANGUAGES

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "data" / "raw" / "documents.jsonl"
DEV = REPO / "data" / "benchmark" / "dev.jsonl"


def test_shipped_dataset_validates():
    report = validate_dataset(DOCS, DEV)
    assert report.ok, report.errors
    assert report.n_documents == 8
    assert report.n_examples == 28


def test_composition_per_language():
    examples = load_examples(DEV)
    for lang in LANGUAGES:
        subset = [e for e in examples if e.language == lang]
        assert len(subset) == 7, f"{lang}: {len(subset)}"
        assert sum(1 for e in subset if not e.answerable) == 1


def test_provenance_on_every_example():
    for e in load_examples(DEV):
        assert e.license
        assert e.source_url.startswith("https://")


def test_spans_point_at_authored_evidence():
    authoring = json.loads(
        (REPO / "data" / "benchmark" / "authoring" / "dev_qa.json").read_text(encoding="utf-8")
    )
    evidence = {a["example_id"]: a.get("evidence") for a in authoring}
    checked = 0
    for e in load_examples(DEV):
        if e.supporting_spans:
            start, end = e.supporting_spans[0]
            assert e.passage[start:end] == evidence[e.example_id], e.example_id
            checked += 1
    assert checked == 24


def test_dev_set_rebuild_is_deterministic():
    before = DEV.read_bytes()
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_dev_set.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert DEV.read_bytes() == before


def test_validator_catches_cross_reference_errors(tmp_path):
    doc = {
        "doc_id": "hi-900",
        "language": "hi",
        "title": "t",
        "text": "ताजमहल आगरा में स्थित है। यह एक मकबरा है।",
        "source_url": "https://example.org",
        "license": "CC BY-SA 4.0",
        "retrieved": "2026-07-06",
        "source_type": "clean_text",
    }
    good = {
        "example_id": "hi-q-900",
        "doc_id": "hi-900",
        "language": "hi",
        "source_type": "clean_text",
        "source_url": "https://example.org",
        "license": "CC BY-SA 4.0",
        "passage": "ताजमहल आगरा में स्थित है। यह एक मकबरा है।",
        "query": "ताजमहल कहाँ है?",
        "query_language": "hi",
        "answerable": True,
        "reference_answer": "आगरा में",
        "supporting_doc_ids": ["hi-900"],
        "supporting_spans": [[0, 10]],
        "difficulty": "easy",
        "split": "dev",
        "notes": "",
    }
    unknown_doc = {**good, "example_id": "hi-q-901", "doc_id": "hi-999",
                   "supporting_doc_ids": ["hi-999"]}
    alien_passage = {**good, "example_id": "hi-q-902",
                     "passage": "यह पाठ दस्तावेज़ में कहीं नहीं है।", "supporting_spans": [[0, 5]]}

    docs_path = tmp_path / "documents.jsonl"
    ex_path = tmp_path / "examples.jsonl"
    write_jsonl(docs_path, [doc])
    write_jsonl(ex_path, [good, unknown_doc, alien_passage])

    report = validate_dataset(docs_path, ex_path)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "hi-q-901" in joined and "unknown doc_id" in joined
    assert "hi-q-902" in joined and "not a substring" in joined
