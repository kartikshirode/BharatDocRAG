"""Stub embedder tests. The real BGE-M3 backend is exercised manually
(it needs a 2 GB download), but the stub carries the test suite and CI,
so its contract has to hold exactly: deterministic, normalized, and
lexically meaningful.
"""

import numpy as np

from indicrag_bench.embedding import HashingEmbedder, get_embedder


def test_deterministic_across_calls():
    emb = HashingEmbedder()
    a = emb.encode(["भारत एक देश है", "இது ஒரு சோதனை"])
    b = emb.encode(["भारत एक देश है", "இது ஒரு சோதனை"])
    assert np.allclose(a, b)


def test_rows_l2_normalized():
    vecs = HashingEmbedder().encode(["ગુજરાત ભારતનું એક રાજ્ય છે", "x"])
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_lexical_overlap_beats_unrelated_text():
    vecs = HashingEmbedder().encode(
        [
            "गंगा नदी हिमालय से निकलती है",
            "गंगा नदी कहाँ से निकलती है",
            "வணக்கம் நண்பர்களே",
        ]
    )
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])


def test_whitespace_variants_collapse():
    emb = HashingEmbedder()
    a = emb.encode(["ताजमहल   आगरा\nमें है"])
    b = emb.encode(["ताजमहल आगरा में है"])
    assert np.allclose(a, b)


def test_get_embedder_returns_stub_for_stub_name():
    emb = get_embedder("stub")
    assert emb.name == "stub"
    assert emb.dim == 256
