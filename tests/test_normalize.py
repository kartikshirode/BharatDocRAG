import pytest

from indicrag_bench.normalize import matches_language, normalize_text, script_ratio


def test_normalize_line_endings_and_blank_runs():
    assert normalize_text("a\r\nb\r\n\r\n\r\n\r\nc") == "a\nb\n\nc"


def test_normalize_is_nfc():
    # e + combining acute composes to a single code point under NFC
    assert normalize_text("é") == "é"


def test_normalize_preserves_indic_content():
    text = "ताजमहल आगरा में स्थित है।"
    assert normalize_text(text) == text


def test_script_ratio_pure_and_mixed():
    assert script_ratio("ताजमहल", "hi") == 1.0
    assert script_ratio("english only", "hi") == 0.0
    mixed = script_ratio("ताजमहल Taj Mahal", "hi")
    assert 0.0 < mixed < 1.0


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("नमस्ते दुनिया", "hi"),
        ("महाराष्ट्र राज्य", "mr"),
        ("தமிழ் மொழி", "ta"),
        ("ગુજરાત રાજ્ય", "gu"),
    ],
)
def test_matches_language_native(text, language):
    assert matches_language(text, language)


def test_cross_script_mismatch():
    assert not matches_language("தமிழ் மொழி", "hi")
    assert not matches_language("ताजमहल", "ta")
