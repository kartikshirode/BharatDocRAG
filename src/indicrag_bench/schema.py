"""Dataset schema for IndicRAG Bench.

Frozen in week 1. Any field change after this needs a DECISIONS.md entry
and a SCHEMA_VERSION bump.

Span convention: supporting_spans are character offsets into `passage`,
not into the full document. See docs/DECISIONS.md.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

SCHEMA_VERSION = "1.0"

# MVP languages, frozen. Expansion is a post-MVP decision.
LANGUAGES = ("hi", "mr", "ta", "gu")

# query_language equals the document language in the MVP. "en" enters the
# set when the cross-lingual track starts, nothing else changes.
QUERY_LANGUAGES = LANGUAGES


class SourceType(str, Enum):
    CLEAN_TEXT = "clean_text"
    OCR_TEXT = "ocr_text"
    SCANNED_PDF = "scanned_pdf"
    SYNTHETIC_SCAN = "synthetic_scan"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Split(str, Enum):
    DEV = "dev"
    TEST = "test"


class DocumentRecord(BaseModel):
    """One source document in the retrieval corpus."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    language: str
    title: str
    text: str
    source_url: str
    license: str
    retrieved: str  # YYYY-MM-DD
    source_type: SourceType = SourceType.CLEAN_TEXT

    @field_validator("doc_id", "title", "text", "source_url", "license")
    @classmethod
    def non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("language")
    @classmethod
    def known_language(cls, v: str) -> str:
        if v not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}, got {v!r}")
        return v


class BenchmarkExample(BaseModel):
    """One query with its gold evidence and answer."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    doc_id: str
    language: str
    source_type: SourceType
    source_url: str
    license: str
    passage: str
    query: str
    query_language: str
    answerable: bool
    reference_answer: str = ""
    supporting_doc_ids: list[str]
    supporting_spans: list[tuple[int, int]] | None = None
    difficulty: Difficulty
    split: Split
    notes: str = ""

    @field_validator("example_id", "doc_id", "passage", "query", "source_url", "license")
    @classmethod
    def non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("language")
    @classmethod
    def known_language(cls, v: str) -> str:
        if v not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}, got {v!r}")
        return v

    @field_validator("query_language")
    @classmethod
    def known_query_language(cls, v: str) -> str:
        if v not in QUERY_LANGUAGES:
            raise ValueError(f"query_language must be one of {QUERY_LANGUAGES}, got {v!r}")
        return v

    @model_validator(mode="after")
    def check_consistency(self) -> "BenchmarkExample":
        if self.answerable:
            if not self.reference_answer.strip():
                raise ValueError("answerable example needs a reference_answer")
            if not self.supporting_doc_ids:
                raise ValueError("answerable example needs supporting_doc_ids")
            if self.doc_id not in self.supporting_doc_ids:
                raise ValueError("answerable example's doc_id must be in supporting_doc_ids")
        else:
            if self.reference_answer.strip():
                raise ValueError("unanswerable example must have empty reference_answer")
            if self.supporting_spans:
                raise ValueError("unanswerable example must not carry supporting_spans")
        if self.supporting_spans is not None:
            for start, end in self.supporting_spans:
                if not (0 <= start < end <= len(self.passage)):
                    raise ValueError(
                        f"span ({start}, {end}) out of range for passage of length {len(self.passage)}"
                    )
        return self
