"""Command line entry points: validate, stats, run."""

from __future__ import annotations

import argparse
import json
import sys

from indicrag_bench.dataset import dataset_stats, validate_dataset

DEFAULT_DOCUMENTS = "data/raw/documents.jsonl"
DEFAULT_EXAMPLES = "data/benchmark/dev.jsonl"

_METRIC_COLUMNS = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]


def _print_metrics_table(metrics: dict) -> None:
    header = f"{'':<10}" + "".join(f"{c:>11}" for c in _METRIC_COLUMNS) + f"{'n':>5}"
    print(header)

    def row(label: str, scores: dict, n: int) -> None:
        cells = "".join(f"{scores[c]:>11.4f}" for c in _METRIC_COLUMNS)
        print(f"{label:<10}{cells}{n:>5}")

    row("overall", metrics["overall"], metrics["n_queries"])
    for lang, scores in metrics["by_language"].items():
        row(lang, scores, scores["n_queries"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="indicrag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="validate documents and examples")
    p_validate.add_argument("--documents", default=DEFAULT_DOCUMENTS)
    p_validate.add_argument("--examples", default=DEFAULT_EXAMPLES)

    p_stats = sub.add_parser("stats", help="print dataset statistics")
    p_stats.add_argument("--documents", default=DEFAULT_DOCUMENTS)
    p_stats.add_argument("--examples", default=DEFAULT_EXAMPLES)

    p_run = sub.add_parser("run", help="run a retrieval experiment from a config")
    p_run.add_argument("--config", required=True, help="path to an experiment YAML")
    p_run.add_argument("--documents", default=DEFAULT_DOCUMENTS)
    p_run.add_argument("--examples", default=DEFAULT_EXAMPLES)
    p_run.add_argument("--artifacts", default="artifacts")
    p_run.add_argument("--force", action="store_true", help="rebuild cached artifacts")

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

    if args.command == "run":
        # Imported here so validate/stats stay fast and dependency-light.
        from indicrag_bench.config import load_config
        from indicrag_bench.pipeline import run_experiment

        cfg = load_config(args.config)
        try:
            result = run_experiment(
                cfg,
                documents_path=args.documents,
                examples_path=args.examples,
                artifacts_root=args.artifacts,
                force=args.force,
            )
        except NotImplementedError as e:
            print(f"error: {e}")
            return 1
        cache_note = "cached" if result["index_cached"] else "built"
        print(f"index: {cache_note}, {result['n_chunks']} chunks ({result['index_key']})")
        print(f"run dir: {result['run_dir']}")
        metrics = result["metrics"]
        print(
            f"queries: {metrics['n_traced']} traced, {metrics['n_queries']} scored, "
            f"{metrics['n_unanswerable_traced']} unanswerable traps excluded"
        )
        _print_metrics_table(metrics)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
