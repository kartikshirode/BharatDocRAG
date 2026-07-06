import pytest
from pydantic import ValidationError

from indicrag_bench.schema import BenchmarkExample, DocumentRecord


def make_example(**overrides) -> BenchmarkExample:
    base = dict(
        example_id="hi-q-900",
        doc_id="hi-900",
        language="hi",
        source_type="clean_text",
        source_url="https://example.org/doc",
        license="CC BY-SA 4.0",
        passage="ताजमहल आगरा में स्थित है।",
        query="ताजमहल कहाँ स्थित है?",
        query_language="hi",
        answerable=True,
        reference_answer="आगरा में",
        supporting_doc_ids=["hi-900"],
        supporting_spans=[(0, 10)],
        difficulty="easy",
        split="dev",
    )
    base.update(overrides)
    return BenchmarkExample(**base)


def test_valid_example():
    ex = make_example()
    assert ex.language == "hi"


def test_unknown_language_rejected():
    with pytest.raises(ValidationError):
        make_example(language="bn")


def test_answerable_needs_answer():
    with pytest.raises(ValidationError):
        make_example(reference_answer="")


def test_answerable_doc_id_must_be_supporting():
    with pytest.raises(ValidationError):
        make_example(supporting_doc_ids=["other-doc"])


def test_unanswerable_must_stay_empty():
    ok = make_example(
        answerable=False, reference_answer="", supporting_doc_ids=[], supporting_spans=None
    )
    assert not ok.answerable
    with pytest.raises(ValidationError):
        make_example(answerable=False, reference_answer="कुछ", supporting_doc_ids=[])
    with pytest.raises(ValidationError):
        make_example(
            answerable=False, reference_answer="", supporting_doc_ids=[], supporting_spans=[(0, 3)]
        )


def test_span_out_of_range_rejected():
    with pytest.raises(ValidationError):
        make_example(supporting_spans=[(0, 10_000)])
    with pytest.raises(ValidationError):
        make_example(supporting_spans=[(5, 5)])


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        make_example(bogus_field=1)


def test_document_record_requires_provenance():
    with pytest.raises(ValidationError):
        DocumentRecord(
            doc_id="hi-900",
            language="hi",
            title="x",
            text="कुछ पाठ",
            source_url=" ",
            license="CC BY-SA 4.0",
            retrieved="2026-07-06",
        )
