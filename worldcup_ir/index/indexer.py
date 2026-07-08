"""
indexer.py — Builds and stores the inverted index.

Index structure:
    term → { doc_id → PostingList }

where PostingList holds the token positions of the term in that document.
Positions are 0-based token offsets within the preprocessed document.

All surface variants of a token (e.g. n'koudou, nkoudou, koudou) are
indexed at the same position so TF and DF remain accurate — one physical
occurrence counts as one regardless of how many variants it generates.
"""

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

from ..loader.models import Document
from ..preprocessing import preprocess, generate_variants

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PostingList:
    """Occurrence record for one term in one document."""
    doc_id: int
    positions: list[int] = field(default_factory=list)

    @property
    def tf(self) -> int:
        """Raw term frequency — number of times the term appears."""
        return len(self.positions)


@dataclass
class InvertedIndex:
    """
    The inverted index and all derived data needed for ranking.

    Attributes:
        index:       term -> { doc_id -> PostingList },
        doc_lengths: doc_id -> number of tokens in document (for normalisation),
        doc_count:   total number of indexed documents,
        documents:   doc_id -> Document (for result display)
    """
    index: dict[str, dict[int, PostingList]] = field(default_factory=lambda: defaultdict(dict))
    doc_lengths: dict[int, int] = field(default_factory=dict)
    doc_count: int = 0
    documents: dict[int, Document] = field(default_factory=dict)

    def df(self, term: str) -> int:
        """Document frequency — number of documents containing the term."""
        return len(self.index.get(term, {}))

    def idf(self, term: str) -> float:
        """
        Smoothed IDF: log((N+1) / (df+1)) + 1.
        Prevents division by zero and keeps IDF positive for all terms.
        """
        return math.log((self.doc_count + 1) / (self.df(term) + 1)) + 1

    def tf_idf(self, term: str, doc_id: int) -> float:
        """Sublinear TF-IDF score for a term in a specific document."""
        postings = self.index.get(term, {})
        if doc_id not in postings:
            return 0.0
        tf = postings[doc_id].tf
        # Sublinear scaling: dampens effect of high-frequency repeated terms
        tf_scaled = 1 + math.log(tf) if tf > 0 else 0
        return tf_scaled * self.idf(term)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_index(documents: list[Document]) -> InvertedIndex:
    """
    Preprocess and index all documents.

    For each canonical token, all surface variants are indexed at the
    same position i — but position i is recorded only once per variant,
    keeping TF accurate.

    Args:
        documents: Output of document_builder.build_documents().

    Returns:
        A fully populated InvertedIndex ready for querying.
    """
    idx = InvertedIndex(doc_count=len(documents))

    for doc in documents:
        tokens = preprocess(doc.text)
        idx.doc_lengths[doc.doc_id] = len(tokens)
        idx.documents[doc.doc_id] = doc

        for position, canonical_token in enumerate(tokens):
            for variant in generate_variants(canonical_token):
                if doc.doc_id not in idx.index[variant]:
                    idx.index[variant][doc.doc_id] = PostingList(doc_id=doc.doc_id)
                # Guard prevents duplicate positions from multiple variants
                # of the same token landing at the same offset
                posting = idx.index[variant][doc.doc_id]
                if not posting.positions or posting.positions[-1] != position:
                    posting.positions.append(position)

    logger.info(
        "Index built: %d documents, %d unique terms",
        idx.doc_count, len(idx.index)
    )
    return idx


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import logging
    from ..loader import load_matches
    from ..builder import build_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/matches_1930_2022.csv"
    matches = load_matches(csv_path)
    documents = build_documents(matches)
    index = build_index(documents)

    print(f"\nTotal documents: {index.doc_count}")
    print(f"Unique terms: {len(index.index)}")

    # Verify variant consistency — all forms of N'Koudou should hit same docs
    print("\n--- Variant consistency check (N'Koudou) ---")
    for term in ["n'koudou", "nkoudou", "koudou"]:
        postings = index.index.get(term, {})
        docs = [(doc_id, p.tf) for doc_id, p in postings.items()]
        print(f"  {term!r:15} df={index.df(term)}  docs={docs}")

    # Spot-check key terms
    print("\n--- Key term stats ---")
    for term in ["messi", "mbappe", "final", "penalty", "marciniak"]:
        df = index.df(term)
        idf = index.idf(term)
        print(f"\n  term={term!r:15}  df={df:4}  idf={idf:.4f}")
        postings = sorted(
            index.index.get(term, {}).values(),
            key=lambda p: p.tf, reverse=True
        )[:3]
        for p in postings:
            doc = index.documents[p.doc_id]
            print(f"    doc_id={p.doc_id:4}  tf={p.tf}  [{doc.title}]")
