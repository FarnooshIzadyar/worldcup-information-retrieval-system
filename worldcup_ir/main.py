"""
Command-line interface for the World Cup IR system.

Wires the full pipeline together:
    CSV → load_matches → build_documents → build_index → query loop

Usage:
    python -m worldcup_ir.main
    python -m worldcup_ir.main --csv data/matches_1930_2022.csv --top 10
    python -m worldcup_ir.main --evaluate
"""

import argparse
import logging
import sys
import time

from .builder import build_documents
from .evaluation.evaluator import evaluate, print_report
from .index.indexer import build_index
from .loader import load_matches
from .query.query_processor import execute_query
from .ranking.ranker import rank

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _print_results(ranked, query_result, top_k: int) -> None:
    """Print ranked results in a readable format."""
    if not ranked:
        print("  No results found.")
        return

    print(f"\n  {'Rank':<5} {'Score':<10} {'Doc ID':<8} Title")
    print(f"  {'-' * 75}")
    for i, r in enumerate(ranked, 1):
        score_str = f"{r.score:.4f}" if r.score > 0 else "unranked"
        print(f"  {i:<5} {score_str:<10} {r.doc_id:<8} {r.title}")
        meta = r.metadata
        if meta.get("score"):
            print(f"  {'':5} {'':10} {'':8} Score: {meta['score']}"
                  f"  |  {meta.get('stage', '')}  |  {meta.get('venue', '')}")
        if meta.get("home_scorers") or meta.get("away_scorers"):
            scorers = meta.get("home_scorers", []) + meta.get("away_scorers", [])
            print(f"  {'':5} {'':10} {'':8} Scorers: {', '.join(s for s in scorers if s)}")


def _print_query_info(query_result) -> None:
    """Print query parsing metadata."""
    print(f"  Type    : {query_result.query_type}")
    print(f"  Terms   : {query_result.parsed_terms}")
    print(f"  Hits    : {len(query_result.doc_ids)} candidates")
    if query_result.warnings:
        for w in query_result.warnings:
            print(f"  ⚠ Warning: {w}")


# ---------------------------------------------------------------------------
# Pipeline bootstrap
# ---------------------------------------------------------------------------

def build_pipeline(csv_path: str):
    """Load data and build the index. Returns the InvertedIndex."""
    print(f"Loading data from {csv_path} ...")
    t0 = time.time()

    try:
        matches = load_matches(csv_path)
    except FileNotFoundError:
        logger.error("CSV file not found: %s", csv_path)
        sys.exit(1)

    documents = build_documents(matches)
    index = build_index(documents)

    elapsed = time.time() - t0
    print(f"Index built: {index.doc_count} documents, "
          f"{len(index.index)} unique terms ({elapsed:.2f}s)\n")
    return index


# ---------------------------------------------------------------------------
# Interactive query loop
# ---------------------------------------------------------------------------

def run_interactive(index, top_k: int) -> None:
    """
    Start an interactive query loop.

    Supported syntax:
        keyword query        — messi final
        boolean query        — mbappe AND goal
        field-scoped query   — referee:marciniak
        :eval                — run evaluation suite
        :quit / :exit / q    — exit
    """
    print("World Cup IR System — Interactive Search")
    print("Type a query, ':eval' to run evaluation, or ':quit' to exit.\n")

    while True:
        try:
            raw = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue

        if raw in (":quit", ":exit", "q"):
            print("Exiting.")
            break

        if raw == ":eval":
            report = evaluate(index)
            print_report(report)
            continue

        t0 = time.perf_counter()
        query_result = execute_query(raw, index)
        ranked = rank(
            query_result.doc_ids,
            query_result.parsed_terms,
            index,
            top_k=top_k,
        )
        elapsed = time.perf_counter() - t0

        print(f"\nQuery: {raw!r}  ({elapsed * 1000:.1f}ms)")
        _print_query_info(query_result)
        _print_results(ranked, query_result, top_k)
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="World Cup Information Retrieval System"
    )
    parser.add_argument(
        "--csv",
        default="data/matches_1930_2022.csv",
        help="Path to the matches CSV file",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of results to display per query (default: 10)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the evaluation suite and exit",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single query non-interactively and exit",
    )

    args = parser.parse_args()
    index = build_pipeline(args.csv)

    if args.evaluate:
        report = evaluate(index)
        print_report(report)
        sys.exit(0)

    if args.query:
        query_result = execute_query(args.query, index)
        ranked = rank(
            query_result.doc_ids,
            query_result.parsed_terms,
            index,
            top_k=args.top,
        )
        print(f"Query: {args.query!r}")
        _print_query_info(query_result)
        _print_results(ranked, query_result, args.top)
        sys.exit(0)

    run_interactive(index, args.top)


if __name__ == "__main__":
    main()
