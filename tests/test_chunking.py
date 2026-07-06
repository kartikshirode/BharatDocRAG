"""Chunking tests: Indic sentence boundaries and both chunk strategies.

The load-bearing invariant is coverage: every non-whitespace character
of a document must land in at least one chunk, whatever the strategy.
Evaluation relies on it, because a gold passage outside every chunk
would make its query silently unscorable.
"""

import pytest

from indicrag_bench.chunking import (
    TOKEN_RE,
    chunk_document,
    fixed_spans,
    sentence_spans,
    structure_spans,
)
from indicrag_bench.config import ChunkingConfig
from indicrag_bench.schema import DocumentRecord

HINDI = (
    "भारत एक विशाल देश है। इसकी राजधानी नई दिल्ली है। यहाँ अनेक भाषाएँ बोली जाती हैं।\n\n"
    "गंगा नदी हिमालय से निकलती है और बंगाल की खाड़ी में मिलती है। "
    "इसकी लंबाई लगभग 2525 किलोमीटर है।"
)


def make_doc(text: str, doc_id: str = "doc-hi-001", language: str = "hi") -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        language=language,
        title="t",
        text=text,
        source_url="https://example.org",
        license="CC BY-SA 4.0",
        retrieved="2026-07-06",
    )


def covers_all_content(text: str, spans: list[tuple[int, int]]) -> bool:
    covered = [False] * len(text)
    for s, e in spans:
        for i in range(s, e):
            covered[i] = True
    return all(covered[i] or text[i].isspace() for i in range(len(text)))


class TestSentenceSplitting:
    def test_danda_splits(self):
        assert len(sentence_spans("भारत एक विशाल देश है। इसकी राजधानी नई दिल्ली है।")) == 2

    def test_no_space_after_period_still_splits(self):
        spans = sentence_spans("இது ஒரு சோதனை வாக்கியம்.இரண்டாவது வாக்கியம் இங்கே உள்ளது.")
        assert len(spans) == 2

    def test_decimal_number_not_split(self):
        assert len(sentence_spans("नदी की लंबाई 25.5 किलोमीटर है। दूसरा वाक्य यहाँ है।")) == 2

    def test_initials_merge_forward(self):
        assert len(sentence_spans("पु. ल. देशपांडे यांचा जन्म मुंबई येथे झाला होता.")) == 1

    def test_newline_is_hard_boundary(self):
        assert len(sentence_spans("पहला शीर्षक बिना विराम\nदूसरी पंक्ति यहाँ है।")) == 2

    def test_question_mark_and_double_danda(self):
        spans = sentence_spans("क्या आप जानते हैं? हरि ॐ तत्सत् इति मन्त्रः॥ अगला वाक्य आता है।")
        assert len(spans) == 3

    def test_spans_trimmed_and_ordered(self):
        spans = sentence_spans(HINDI)
        for s, e in spans:
            assert not HINDI[s].isspace()
            assert not HINDI[e - 1].isspace()
        assert spans == sorted(spans)


class TestFixedChunking:
    def test_covers_all_tokens(self):
        assert covers_all_content(HINDI, fixed_spans(HINDI, 10, 2))

    def test_respects_size_bound(self):
        for s, e in fixed_spans(HINDI, 10, 2):
            assert len(TOKEN_RE.findall(HINDI[s:e])) <= 10

    def test_overlap_repeats_trailing_tokens(self):
        spans = fixed_spans(HINDI, 10, 3)
        assert len(spans) >= 2
        first = TOKEN_RE.findall(HINDI[spans[0][0] : spans[0][1]])
        second = TOKEN_RE.findall(HINDI[spans[1][0] : spans[1][1]])
        assert first[-3:] == second[:3]

    def test_rejects_overlap_not_smaller_than_size(self):
        with pytest.raises(ValueError):
            fixed_spans(HINDI, 10, 10)


class TestStructureChunking:
    def test_covers_everything(self):
        assert covers_all_content(HINDI, structure_spans(HINDI, 12, 3))

    def test_boundaries_fall_on_sentences(self):
        # Budget large enough that no sentence needs the hard-split fallback.
        sents = sentence_spans(HINDI)
        starts = {s for s, _ in sents}
        ends = {e for _, e in sents}
        for s, e in structure_spans(HINDI, 20, 0):
            assert s in starts
            assert e in ends

    def test_respects_size_bound(self):
        for s, e in structure_spans(HINDI, 12, 3):
            assert len(TOKEN_RE.findall(HINDI[s:e])) <= 12

    def test_long_sentence_gets_hard_split(self):
        long_sentence = " ".join(f"शब्द{i}" for i in range(50)) + "।"
        spans = structure_spans(long_sentence, 10, 2)
        assert len(spans) >= 5
        assert covers_all_content(long_sentence, spans)


class TestChunkDocument:
    def test_ids_sequential_and_text_matches_offsets(self):
        doc = make_doc(HINDI)
        cfg = ChunkingConfig(strategy="structure", size_tokens=12, overlap_tokens=3)
        chunks = chunk_document(doc, cfg)
        assert [c.chunk_id for c in chunks] == [
            f"doc-hi-001::c{i:03d}" for i in range(len(chunks))
        ]
        for c in chunks:
            assert c.text == doc.text[c.start : c.end]
            assert c.language == "hi"

    def test_semantic_strategy_not_implemented_yet(self):
        with pytest.raises(NotImplementedError):
            chunk_document(make_doc(HINDI), ChunkingConfig(strategy="semantic"))

    def test_config_rejects_bad_overlap(self):
        with pytest.raises(ValueError):
            ChunkingConfig(strategy="fixed", size_tokens=10, overlap_tokens=10)
