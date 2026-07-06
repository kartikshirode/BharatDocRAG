"""Build data/benchmark/dev.jsonl from the hand-authored QA file.

The authoring file carries exact evidence substrings instead of character
offsets. This script locates the paragraph containing the evidence, uses
it as the gold passage, and computes spans mechanically. Wrong offsets
are impossible by construction; a typo in an evidence string fails loudly.

Run: uv run python scripts/build_dev_set.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from indicrag_bench.dataset import load_documents, write_jsonl
from indicrag_bench.schema import BenchmarkExample

DOCUMENTS_PATH = Path("data/raw/documents.jsonl")
AUTHORING_PATH = Path("data/benchmark/authoring/dev_qa.json")
OUT_PATH = Path("data/benchmark/dev.jsonl")


def find_paragraph(doc_text: str, needle: str, label: str) -> str:
    if needle not in doc_text:
        raise SystemExit(f"{label}: text not found in document (check for typos): {needle[:60]!r}")
    for para in doc_text.split("\n\n"):
        if needle in para:
            return para
    raise SystemExit(f"{label}: evidence spans a paragraph boundary: {needle[:60]!r}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    documents = {d.doc_id: d for d in load_documents(DOCUMENTS_PATH)}
    entries = json.loads(AUTHORING_PATH.read_text(encoding="utf-8"))

    records = []
    for entry in entries:
        label = entry["example_id"]
        doc = documents[entry["doc_id"]]

        if entry["answerable"]:
            passage = find_paragraph(doc.text, entry["evidence"], label)
            start = passage.index(entry["evidence"])
            spans = [(start, start + len(entry["evidence"]))]
            reference_answer = entry["reference_answer"]
            supporting_doc_ids = [doc.doc_id]
        else:
            passage = find_paragraph(doc.text, entry["passage_hint"], label)
            spans = None
            reference_answer = ""
            supporting_doc_ids = []

        example = BenchmarkExample(
            example_id=label,
            doc_id=doc.doc_id,
            language=doc.language,
            source_type=doc.source_type,
            source_url=doc.source_url,
            license=doc.license,
            passage=passage,
            query=entry["query"],
            query_language=doc.language,
            answerable=entry["answerable"],
            reference_answer=reference_answer,
            supporting_doc_ids=supporting_doc_ids,
            supporting_spans=spans,
            difficulty=entry["difficulty"],
            split="dev",
            notes=entry.get("notes", ""),
        )
        records.append(example.model_dump(mode="json"))

    write_jsonl(OUT_PATH, records)
    print(f"wrote {len(records)} examples to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
