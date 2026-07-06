"""JSONL loading and dataset-level validation.

Schema-level checks (field types, span ranges, answerability rules) live
in the pydantic models. This module adds the checks that only make sense
across records: id uniqueness, cross-references between examples and
documents, and script/language agreement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from indicrag_bench.normalize import matches_language
from indicrag_bench.schema import BenchmarkExample, DocumentRecord


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
    return records


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_documents(path: str | Path) -> list[DocumentRecord]:
    return [DocumentRecord.model_validate(r) for r in read_jsonl(path)]


def load_examples(path: str | Path) -> list[BenchmarkExample]:
    return [BenchmarkExample.model_validate(r) for r in read_jsonl(path)]


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_documents: int = 0
    n_examples: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_dataset(documents_path: str | Path, examples_path: str | Path) -> ValidationReport:
    report = ValidationReport()

    documents: dict[str, DocumentRecord] = {}
    for i, raw in enumerate(read_jsonl(documents_path), start=1):
        try:
            doc = DocumentRecord.model_validate(raw)
        except ValidationError as e:
            report.errors.append(f"documents line {i}: {e.errors()[0]['msg']}")
            continue
        if doc.doc_id in documents:
            report.errors.append(f"duplicate doc_id {doc.doc_id!r}")
            continue
        if not matches_language(doc.text, doc.language):
            report.errors.append(
                f"{doc.doc_id}: dominant script does not match language tag {doc.language!r}"
            )
        documents[doc.doc_id] = doc
    report.n_documents = len(documents)

    seen_example_ids: set[str] = set()
    for i, raw in enumerate(read_jsonl(examples_path), start=1):
        try:
            ex = BenchmarkExample.model_validate(raw)
        except ValidationError as e:
            report.errors.append(f"examples line {i}: {e.errors()[0]['msg']}")
            continue
        if ex.example_id in seen_example_ids:
            report.errors.append(f"duplicate example_id {ex.example_id!r}")
            continue
        seen_example_ids.add(ex.example_id)

        if ex.doc_id not in documents:
            report.errors.append(f"{ex.example_id}: unknown doc_id {ex.doc_id!r}")
        else:
            doc = documents[ex.doc_id]
            if ex.language != doc.language:
                report.errors.append(
                    f"{ex.example_id}: language {ex.language!r} differs from document {doc.language!r}"
                )
            if ex.passage not in doc.text:
                report.errors.append(
                    f"{ex.example_id}: passage is not a substring of document {ex.doc_id}"
                )
        for ref in ex.supporting_doc_ids:
            if ref not in documents:
                report.errors.append(f"{ex.example_id}: unknown supporting doc_id {ref!r}")
        if not matches_language(ex.query, ex.query_language):
            report.warnings.append(
                f"{ex.example_id}: query script looks unlike {ex.query_language!r}"
            )
        report.n_examples += 1

    return report


def dataset_stats(documents_path: str | Path, examples_path: str | Path) -> dict:
    documents = load_documents(documents_path)
    examples = load_examples(examples_path)

    def count_by(items, key) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in items:
            k = str(key(item))
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    return {
        "documents": {
            "total": len(documents),
            "by_language": count_by(documents, lambda d: d.language),
            "mean_length_chars": (
                round(sum(len(d.text) for d in documents) / len(documents)) if documents else 0
            ),
        },
        "examples": {
            "total": len(examples),
            "by_language": count_by(examples, lambda e: e.language),
            "by_difficulty": count_by(examples, lambda e: e.difficulty.value),
            "by_split": count_by(examples, lambda e: e.split.value),
            "answerable": sum(1 for e in examples if e.answerable),
            "unanswerable": sum(1 for e in examples if not e.answerable),
            "with_spans": sum(1 for e in examples if e.supporting_spans),
        },
    }
