"""
Flask API for the World Cup IR system.

Endpoints:
    GET  /api/search?q=<query>&top=<k>   — execute query and return ranked results
    GET  /api/evaluate                   — run evaluation suite and return metrics
    GET  /api/stats                      — return index statistics
    GET  /                               — serve the search UI (index.html)
"""

import logging
import os
import time

from flask import Flask, jsonify, request, send_from_directory

from worldcup_ir.builder import build_documents
from worldcup_ir.evaluation.evaluator import evaluate
from worldcup_ir.index.indexer import build_index, InvertedIndex
from worldcup_ir.loader import load_matches
from worldcup_ir.query.query_processor import execute_query
from worldcup_ir.ranking.ranker import rank

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static")

# ---------------------------------------------------------------------------
# Index — built once at startup, shared across all requests
# ---------------------------------------------------------------------------
_index: InvertedIndex | None = None


def _get_index() -> InvertedIndex:
    global _index
    if _index is None:
        csv_path = os.environ.get("WC_CSV", "data/matches_1930_2022.csv")
        logger.info("Building index from %s ...", csv_path)
        _index = build_index(build_documents(load_matches(csv_path)))
        logger.info("Index ready: %d documents, %d terms", _index.doc_count, len(_index.index))
    return _index


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _serialise_result(r) -> dict:
    """Convert a RankedResult to a JSON-serializable dict."""
    return {
        "doc_id": r.doc_id,
        "title": r.title,
        "score": round(r.score, 6),
        "metadata": r.metadata,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the search UI."""
    return send_from_directory("static", "index.html")


@app.route("/api/search")
def search():
    """
    Execute a query and return ranked results.

    Query params:
        q    — query string (required)
        top  — max results to return (default 10)
    """
    query = request.args.get("q", "").strip()
    top_k = min(int(request.args.get("top", 10)), 50)  # cap at 50

    if not query:
        return jsonify({"error": "Missing query parameter 'q'"}), 400

    idx = _get_index()
    t0 = time.time()

    query_result = execute_query(query, idx)
    ranked = rank(query_result.doc_ids, query_result.parsed_terms, idx, top_k=top_k)
    elapsed_ms = round((time.time() - t0) * 1000, 2)

    return jsonify({
        "query": query,
        "query_type": query_result.query_type,
        "parsed_terms": query_result.parsed_terms,
        "warnings": query_result.warnings,
        "total_hits": len(query_result.doc_ids),
        "elapsed_ms": elapsed_ms,
        "results": [_serialise_result(r) for r in ranked],
    })


@app.route("/api/evaluate")
def evaluate_route():
    """Run the evaluation suite and return metrics."""
    idx = _get_index()
    report = evaluate(idx)

    return jsonify({
        "map": round(report.map_score, 4),
        "queries": [
            {
                "query": qr.query,
                "ap": round(qr.ap, 4),
                "num_relevant": qr.num_relevant,
                "num_retrieved": qr.num_retrieved,
                "precision_at": {str(k): round(v, 4) for k, v in qr.precision_at.items()},
                "recall_at": {str(k): round(v, 4) for k, v in qr.recall_at.items()},
            }
            for qr in report.query_results
        ],
    })


@app.route("/api/stats")
def stats():
    """Return basic index statistics."""
    idx = _get_index()
    return jsonify({
        "doc_count": idx.doc_count,
        "term_count": len(idx.index),
        "years": "1930–2022",
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _get_index()  # build index eagerly so the first request is fast
    app.run(debug=False, port=5000)
