"""
Evaluation of the IR system using standard IR metrics.

Metrics implemented:
    Precision@K   — fraction of top-K results that are relevant.
    Recall@K      — fraction of all relevant docs found in top-K.
    AP            — Average Precision for one query.
    MAP           — Mean Average Precision across all queries.

Relevance judgements are defined manually as a dict mapping each query
string to the set of doc_ids considered relevant. These form the
evaluation set required by the project specification (minimum 10 queries).
"""

import logging
from dataclasses import dataclass, field

from ..index.indexer import InvertedIndex
from ..query.query_processor import execute_query
from ..ranking.ranker import rank, RankedResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Relevance judgements
# ---------------------------------------------------------------------------
# Each entry maps a query string to the set of doc_ids that a human assessor
# has judged as relevant. Doc IDs correspond to 0-based CSV row indices.
#
# Judgement methodology: for each query, all matching documents were manually
# inspected and marked relevant if the query topic is a primary focus of
# the match (e.g. the player scored, the event occurred, the team played).

RELEVANCE_JUDGEMENTS: dict[str, set[int]] = {
    # 1. Messi in the final
    "messi final": {0},

    # 2. Mbappe scored a goal
    "mbappe AND goal": {12, 78, 0, 70, 106, 42, 59, 64, 67, 25},

    # 3. Matches decided by penalty shootout
    "penalty shootout": {558, 448, 267, 333, 510, 506, 390, 502,
                         256, 260, 76, 607, 557, 200, 457, 199,
                         453, 130, 77, 324, 503, 393, 142, 387,
                         133, 262, 73, 141, 6, 559, 8, 69, 10,
                         0, 7},

    # 4. Matches refereed by Marciniak
    "referee:marciniak": {121, 101, 42, 15, 0},

    # 5. Argentina in a World Cup final
    "team:argentina round:final": {946, 656, 500, 128, 552, 0},

    # 6. Matches with an own goal
    "own goal": {15, 20, 22, 64, 71, 76, 83, 85, 86, 93, 112, 113,
                 120, 123, 125, 138, 145, 182, 183, 191, 236, 245,
                 257, 286, 296, 315, 362, 368, 410, 418, 438, 443,
                 446, 447, 486, 577, 598, 636, 658, 659, 681, 708,
                 719, 729, 737, 773, 782, 864, 867, 880, 884, 891,
                 913, 920, 958},

    # "goal:messi": {149, 91, 43, 3, 121, 78, 7, 297, 0, 15, 27,
    #                56, 163, 183, 136, 271, 107, 130},

    # 7. Matches with a red card
    "red card": {917, 868, 819, 798, 816, 296, 771, 780, 769,
                 513, 426, 500, 551, 692, 724, 767, 934, 451,
                 422, 928, 427, 459, 837, 512, 568, 588, 504,
                 303, 961, 830, 266, 697, 413, 728, 440, 836,
                 713, 559, 625, 326, 622, 663, 587, 338, 255,
                 201, 389, 540, 366, 481, 616, 295, 569, 517,
                 623, 334, 498, 151, 72, 153, 231, 524, 386,
                 373, 341, 483, 250, 330, 456, 485, 146, 612,
                 415, 404, 545, 347, 221, 297, 111, 429, 499,
                 721, 185, 582, 178, 158, 506, 439, 174, 260,
                 44, 199, 256, 393, 33, 281, 312, 271, 293},

    # 8. Extra time goal
    "extra time": {878, 936, 929, 922, 927, 928, 836, 940, 865,
                   923, 325, 884, 764, 917, 509, 738, 332, 926,
                   259, 508, 128, 739, 553, 139, 136, 137, 271,
                   396, 267, 567, 207, 505, 565, 514, 558, 448,
                   734, 66, 456, 329, 502, 130, 510, 506, 260,
                   200, 390, 557, 192, 333, 387, 324, 503, 457,
                   256, 76, 133, 262, 199, 142, 453, 77, 559,
                   141, 8, 6, 607, 10, 393, 73, 69, 0, 7},

    # 9. Matches in Lusail stadium
    "venue:lusail": {51, 18, 43, 35, 3, 9, 56, 26, 0, 7},

    # 10. Matches where Ronaldo was captain
    "captain:ronaldo": {126, 95, 108, 79, 50, 16, 35, 4, 9},

    # 11. France matches in group stage
    "team:france round:group": {446, 440, 886, 953, 959, 402, 443,
                                789, 427, 409, 846, 772, 785, 412,
                                880, 851, 383, 963, 602, 618, 435,
                                436, 647, 89, 414, 861, 407, 433,
                                441, 151, 274, 432, 425, 406, 418,
                                610, 445, 447, 623, 579, 590, 348,
                                430, 437, 221, 307, 416, 428, 106,
                                411, 238, 400, 403, 417, 421, 431,
                                442, 293, 401, 415, 424, 366, 255,
                                420, 25, 120, 434, 633, 408, 182,
                                438, 405, 419, 410, 413, 404, 42,
                                444, 439, 422, 423, 429, 167, 426,
                                59},

    # 12. Matches with a penalty miss
    "penalty miss": {267, 333, 448, 77, 506, 260, 457, 199, 558,
                     142, 390, 8, 393, 607, 10, 453, 73, 76, 502,
                     130, 387, 503, 69, 133, 262, 559, 6, 0, 7, 92,
                     5, 256, 95, 510, 200, 557, 324, 58, 121, 122,
                     141, 103, 167, 86, 55, 27, 41, 17}
}


# ---------------------------------------------------------------------------
# Metric dataclasses
# ---------------------------------------------------------------------------

@dataclass
class QueryEvalResult:
    """Evaluation metrics for a single query."""
    query: str
    precision_at: dict[int, float] = field(default_factory=dict)  # k -> P@k
    recall_at: dict[int, float] = field(default_factory=dict)  # k -> R@k
    ap: float = 0.0
    num_relevant: int = 0
    num_retrieved: int = 0


@dataclass
class EvaluationReport:
    """Aggregated evaluation report across all queries."""
    query_results: list[QueryEvalResult] = field(default_factory=list)
    map_score: float = 0.0
    k_values: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metric calculations
# ---------------------------------------------------------------------------

def _precision_at_k(ranked: list[RankedResult], relevant: set[int], k: int) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    if k == 0:
        return 0.0
    top_k = ranked[:k]
    hits = sum(1 for r in top_k if r.doc_id in relevant)
    return hits / k


def _recall_at_k(ranked: list[RankedResult], relevant: set[int], k: int) -> float:
    """Fraction of all relevant documents found in top-k results."""
    if not relevant:
        return 0.0
    top_k = ranked[:k]
    hits = sum(1 for r in top_k if r.doc_id in relevant)
    return hits / len(relevant)


def _average_precision(ranked: list[RankedResult], relevant: set[int]) -> float:
    """
    Average Precision (AP) — area under the precision-recall curve.

    Computed as the mean of precision values at each rank position
    where a relevant document is retrieved.
    """
    if not relevant:
        return 0.0

    hits = 0
    ap = 0.0
    for rank_pos, result in enumerate(ranked, start=1):
        if result.doc_id in relevant:
            hits += 1
            ap += hits / rank_pos

    return ap / len(relevant)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
        index: InvertedIndex,
        judgements: dict[str, set[int]] = None,
        k_values: list[int] = None,
) -> EvaluationReport:
    """
    Run evaluation across all queries in the judgement set.

    Args:
        index:       Built InvertedIndex.
        judgements:  Query -> relevant doc_ids mapping.
                     Defaults to RELEVANCE_JUDGEMENTS.
        k_values:    Cutoff values for P@K and R@K. Defaults to [1, 5, 10].

    Returns:
        EvaluationReport with per-query metrics and MAP.
    """
    if judgements is None:
        judgements = RELEVANCE_JUDGEMENTS
    if k_values is None:
        k_values = [1, 5, 10]

    report = EvaluationReport(k_values=k_values)
    ap_scores: list[float] = []

    for query, relevant in judgements.items():
        query_result = execute_query(query, index)
        ranked = rank(query_result.doc_ids, query_result.parsed_terms, index, top_k=len(query_result.doc_ids))

        qr = QueryEvalResult(
            query=query,
            num_relevant=len(relevant),
            num_retrieved=len(ranked),
        )

        for k in k_values:
            qr.precision_at[k] = _precision_at_k(ranked, relevant, k)
            qr.recall_at[k] = _recall_at_k(ranked, relevant, k)

        qr.ap = _average_precision(ranked, relevant)
        ap_scores.append(qr.ap)
        report.query_results.append(qr)

        logger.debug(
            "Query %r: AP=%.4f, P@10=%.4f, R@10=%.4f",
            query, qr.ap,
            qr.precision_at.get(10, 0),
            qr.recall_at.get(10, 0),
        )

    report.map_score = sum(ap_scores) / len(ap_scores) if ap_scores else 0.0
    return report


def print_report(report: EvaluationReport) -> None:
    """Print a formatted evaluation report to stdout."""
    ks = report.k_values
    header_parts = "".join(f"  P@{k:<4} R@{k:<4}" for k in ks)
    print(f"\n{'Query':<35} {'AP':<8} {'#Rel':<6} {'#Ret':<6}{header_parts}")
    print("-" * (35 + 8 + 6 + 6 + len(ks) * 16))

    for qr in report.query_results:
        metrics = "".join(
            f"  {qr.precision_at[k]:.4f} {qr.recall_at[k]:.4f}"
            for k in ks
        )
        print(f"{qr.query:<35} {qr.ap:<8.4f} {qr.num_relevant:<6} {qr.num_retrieved:<6}{metrics}")

    print(f"\nMAP: {report.map_score:.4f}")


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import logging
    from ..loader import load_matches
    from ..builder import build_documents
    from ..index.indexer import build_index

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/matches_1930_2022.csv"
    index = build_index(build_documents(load_matches(csv_path)))

    report = evaluate(index)
    print_report(report)

    # Script
    # for query in RELEVANCE_JUDGEMENTS:
    #     result = execute_query(query, index)
    #     ranked = rank(
    #         result.doc_ids,
    #         result.parsed_terms,
    #         index,
    #         top_k=len(result.doc_ids),
    #     )
    #
    #     print(f"\nQuery: {query}")
    #     print("{")
    #     for r in ranked:
    #         print(f"{r.doc_id:4},")
    #     print("}")