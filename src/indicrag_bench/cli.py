"""Command line entry points: validate and stats."""

from __future__ import annotations

import argparse
import json
import sys

from indicrag_bench.dataset import dataset_stats, validate_dataset

DEFAULT_DOCUMENTS = "data/raw/documents.jsonl"
DEFAULT_EXAMPLES = "data/benchmark/dev.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="indicrag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="validate documents and examples")
    p_validate.add_argument("--documents", default=DEFAULT_DOCUMENTS)
    p_validate.add_argument("--examples", default=DEFAULT_EXAMPLES)

    p_stats = sub.add_parser("stats", help="print dataset statistics")
    p_stats.add_argument("--documents", default=DEFAULT_DOCUMENTS)
    p_stats.add_argument("--examples", default=DEFAULT_EXAMPLES)

    args = parser.parse_args(argv)

    # Windows consoles default to cp1252; error messages can carry Indic text.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.command == "validate":
        report = validate_dataset(args.documents, args.examples)
        for w in report.warnings:
            print(f"WARNING: {w}")
        for e in report.errors:
            print(f"ERROR: {e}")
        print(
            f"checked {report.n_documents} documents, {report.n_examples} examples: "
            f"{len(report.errors)} errors, {len(report.warnings)} warnings"
        )
        return 0 if report.ok else 1

    if args.command == "stats":
        print(json.dumps(dataset_stats(args.documents, args.examples), indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
