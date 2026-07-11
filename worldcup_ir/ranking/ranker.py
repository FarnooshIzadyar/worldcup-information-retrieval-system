"""
Scores and ranks candidate documents for a query.

Ranking model: TF-IDF with document-length normalization.

For each query term, the best TF-IDF score across all surface variants
is accumulated, then optionally normalized by the square root of document
length to prevent longer documents from dominating purely due to size.

The ranker operates on the candidate set and parsed terms returned by
the query processor — it does not perform its own retrieval or parsing.
"""

import logging
import math
from dataclasses import dataclass

from ..index.indexer import InvertedIndex
from ..preprocessing import generate_variants

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RankedResult:
    """A single document in the ranked result list."""
    doc_id: int
    title: str
    score: float
    metadata: dict


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_document(
        doc_id: int,
        query_variants: dict[str, list[str]],
        index: InvertedIndex,
        length_norm: bool,
) -> float:
    """
    Compute the TF-IDF score of one document for the given query terms.

    For each query term, takes the maximum TF-IDF across all surface
    variants rather than the first positive match, ensuring deterministic
    scores regardless of variant iteration order.

    Normalizes by sqrt(document length) when length_norm is True,
    which reduces the bias toward longer documents, which naturally
    contain more tokens.
    """
    score = 0.0

    for variants in query_variants.values():
        best = max(
            (
                index.tf_idf(variant, doc_id)
                for variant in variants
            ),
            default=0.0,
        )
        score += best

    if length_norm and index.doc_lengths.get(doc_id, 0) > 0:
        score /= math.sqrt(index.doc_lengths[doc_id])

    return score

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rank(
        doc_ids: set[int],
        parsed_terms: list[str],
        index: InvertedIndex,
        top_k: int = 10,
        length_norm: bool = True,
) -> list[RankedResult]:
    """
    Score and rank a candidate set of documents.

    Uses parsed_terms from QueryResult rather than the raw query string
    to avoid re-parsing and to ensure boolean operators are never passed
    to the scoring function.

    Args:
        doc_ids:      Candidate document IDs from execute_query().
        parsed_terms: Canonical query terms from QueryResult.parsed_terms.
        index:        Built InvertedIndex.
        top_k:        Maximum number of results to return.
        length_norm:  Normalize scores by sqrt(document length).

    Returns:
        List of RankedResult sorted by descending score, with doc_id as
        a deterministic tiebreaker. Documents scoring 0 are excluded.
        Scores retain full float precision — rounding is left to the
        display layer.
    """
    if not doc_ids or not parsed_terms:
        return []

    query_variants = {
        term: generate_variants(term)
        for term in parsed_terms
    }

    results: list[RankedResult] = []

    for doc_id in doc_ids:
        score = _score_document(
            doc_id,
            query_variants,
            index,
            length_norm,
        )
        if score == 0:
            continue

        doc = index.documents[doc_id]
        results.append(RankedResult(
            doc_id=doc_id,
            title=doc.title,
            score=score,
            metadata=doc.metadata,
        ))

    if not results:
        # All candidates scored 0 — likely a pure NOT query.
        # Ranking is not meaningful; return unranked results sorted by doc_id.
        logger.warning(
            "All candidate documents have zero TF-IDF score for query terms %s. "
            "Returning matching documents ordered by doc_id.",
            parsed_terms,
        )

        ordered_ids = sorted(doc_ids)[:top_k]

        return [
            RankedResult(
                doc_id=doc_id,
                title=index.documents[doc_id].title,
                score=0.0,
                metadata=index.documents[doc_id].metadata,
            )
            for doc_id in ordered_ids
        ]

    # Primary: descending score. Secondary: ascending doc_id for determinism.
    results.sort(key=lambda r: (-r.score, r.doc_id))

    return results[:top_k]


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import logging
    from ..loader import load_matches
    from ..builder import build_documents
    from ..index.indexer import build_index
    from ..query.query_processor import execute_query

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/matches_1930_2022.csv"
    index = build_index(build_documents(load_matches(csv_path)))

    queries = [
        "messi final",
        "mbappe AND goal",
        "penalty shootout",
        "referee:marciniak",
        "team:argentina round:final",
        "own goal",
        "red card",
        "NOT messi",
        "oleary",
        "o'leary",
        "koudou",
        "NOT ronaldo AND NOT messi"
    ]

    for q in queries:
        result = execute_query(q, index)
        ranked = rank(result.doc_ids, result.parsed_terms, index, top_k=5)

        print(f"\nQuery: {q!r}  ({len(result.doc_ids)} candidates, "
              f"parsed_terms={result.parsed_terms})")
        print(f"  {'Rank':<5} {'Score':<12} Title Doc_ID")
        print(f"  {'-' * 70}")
        for i, r in enumerate(ranked, 1):
            print(f"  {i:<5} {r.score:<12.6f} {r.title} {r.doc_id}")
