"""Fetch native Wikipedia articles as the week 1 starter corpus.

Uses the MediaWiki TextExtracts API (plain text, no LLM or scraping in
the middle) so passages stay verbatim. Truncates each article at a
paragraph boundary to keep starter documents a manageable size.

Careful: re-running this overwrites data/raw/documents.jsonl with the
CURRENT article text, which can orphan the passages and spans in
data/benchmark/dev.jsonl. That breakage is loud (`indicrag validate`
fails on passage mismatch, build_dev_set.py fails on missing evidence),
but the fix is to re-run build_dev_set.py and re-check the QA pairs, so
do not refetch casually.

Run: uv run python scripts/fetch_wikipedia.py
"""

from __future__ import annotations

import datetime
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from indicrag_bench.dataset import write_jsonl
from indicrag_bench.normalize import normalize_text

# doc_id -> (language, article title on that language's Wikipedia)
MANIFEST: dict[str, tuple[str, str]] = {
    "hi-001": ("hi", "ताजमहल"),
    "hi-002": ("hi", "हिमालय"),
    "mr-001": ("mr", "शिवाजी महाराज"),
    "mr-002": ("mr", "महाराष्ट्र"),
    "ta-001": ("ta", "திருக்குறள்"),
    "ta-002": ("ta", "தமிழ்நாடு"),
    "gu-001": ("gu", "ગુજરાત"),
    "gu-002": ("gu", "સરદાર વલ્લભભાઈ પટેલ"),
}

MAX_CHARS = 4500
OUT_PATH = Path("data/raw/documents.jsonl")


def fetch_extract(language: str, title: str) -> str:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "format": "json",
            "utf8": "1",
            "titles": title,
        }
    )
    url = f"https://{language}.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "IndicRAG-Bench/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    pages = payload["query"]["pages"]
    page = next(iter(pages.values()))
    if "extract" not in page or not page["extract"].strip():
        raise RuntimeError(f"no extract for {language}:{title}")
    return page["extract"]


def truncate_at_paragraph(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    paragraphs = text.split("\n\n")
    kept: list[str] = []
    total = 0
    for para in paragraphs:
        if kept and total + len(para) > max_chars:
            break
        kept.append(para)
        total += len(para) + 2
    return "\n\n".join(kept)


def main() -> int:
    # Windows consoles default to cp1252, which cannot print Indic scripts.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    today = datetime.date.today().isoformat()
    records = []
    for doc_id, (language, title) in MANIFEST.items():
        text = normalize_text(fetch_extract(language, title))
        text = truncate_at_paragraph(text, MAX_CHARS)
        url = f"https://{language}.wikipedia.org/wiki/{urllib.parse.quote(title)}"
        records.append(
            {
                "doc_id": doc_id,
                "language": language,
                "title": title,
                "text": text,
                "source_url": url,
                "license": "CC BY-SA 4.0",
                "retrieved": today,
                "source_type": "clean_text",
            }
        )
        print(f"fetched {doc_id} ({language}) {title!r}: {len(text)} chars")
    write_jsonl(OUT_PATH, records)
    print(f"wrote {len(records)} documents to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
