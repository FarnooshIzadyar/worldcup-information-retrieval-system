"""
Text normalisation and tokenization.

Single responsibility: convert a raw text string into a list of
normalised canonical tokens. Variant generation is intentionally
separated into generate_variants() so it can be applied at the
correct stage by both the indexer and query processor independently,
without inflating TF or DF counts.

Pipeline:
    raw text
        → lowercase
        → apostrophe normalisation
        → accent stripping
        → tokenization  (preserves intra-word apostrophes: N'Koudou, O'Neill)
        → stopword removal
        → single-char filtering
        → (optional) stemming
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Stopwords
# ---------------------------------------------------------------------------
# Domain-tailored: standard English stopwords minus terms that carry
# meaning in football queries (e.g. "for" is kept because substitution
# text reads "Player A for Player B").

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at",
    "to", "of", "is", "it", "its", "was", "are", "be", "been",
    "by", "as", "with", "from", "this", "that", "which", "who",
    "he", "she", "they", "we", "i", "you", "his", "her", "their",
    "our", "my", "than", "then", "so", "no", "not", "up", "out",
    "into", "after", "over", "also", "vs", "won", "following",
})

# ---------------------------------------------------------------------------
# Token pattern
# ---------------------------------------------------------------------------
# Preserves intra-word apostrophes so N'Koudou is captured as one
# canonical unit before generate_variants() splits it into variants.
_TOKEN_RE = re.compile(r"\d+-\d+|[a-z0-9]+(?:'[a-z0-9]+)*")

# ---------------------------------------------------------------------------
# Apostrophe normalisation
# ---------------------------------------------------------------------------
# Normalises Unicode apostrophe variants to ASCII before tokenization
_APOSTROPHE_VARIANTS = str.maketrans({
    "\u2019": "'",  # right single quotation mark
    "\u2018": "'",  # left single quotation mark
    "\u02BC": "'",  # modifier letter apostrophe
    "\u0060": "'",  # grave accent
})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(text: str, stem: bool = False) -> list[str]:
    """
    Normalise and tokenize a text string into canonical tokens.

    Args:
        text:  Raw document text or query string.
        stem:  Apply Porter stemming when True. Off by default since
               player/team names stem poorly and are the primary search
               targets.

    Returns:
        Ordered list of normalised canonical tokens with stopwords removed.
    """
    text = text.lower()
    text = text.translate(_APOSTROPHE_VARIANTS)

    # Strip combining diacritical marks via Unicode decomposition
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    raw_tokens = _TOKEN_RE.findall(text)
    tokens = [t for t in raw_tokens if t not in _STOPWORDS and len(t) > 1]

    if stem:
        tokens = _stem(tokens)

    return tokens


def preprocess_query(query: str, stem: bool = False) -> list[str]:
    """
    Normalise a user query string into canonical tokens.

    Kept separate from preprocess() so the query processor can add
    query-specific logic (e.g. field-scoped syntax like `referee:marciniak`)
    without touching the document preprocessing path.
    """
    return preprocess(query, stem=stem)


def generate_variants(token: str) -> list[str]:
    """
    Generate all searchable surface forms of a canonical token.

    Called at index time (per document token) and query time (per query
    token) so both sides expand identically. All variants are indexed
    at the same token position to prevent TF/DF inflation.

    Examples:
        "n'koudou" -> ["koudou", "n'koudou", "nkoudou"]
        "oleary"   -> ["oleary"]
        "mbappe"   -> ["mbappe"]
    """
    variants: set[str] = {token}

    if "'" in token:
        # Collapsed form: n'koudou -> nkoudou
        variants.add(token.replace("'", ""))
        # Individual parts: n'koudou -> koudou  (single chars filtered below)
        variants.update(part for part in token.split("'") if len(part) > 1)

    return sorted(variants)


# ---------------------------------------------------------------------------
# Stemming  (optional, off by default)
# ---------------------------------------------------------------------------

def _stem(tokens: list[str]) -> list[str]:
    """Apply Porter stemming. Imports nltk lazily to keep startup fast."""
    try:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        return [stemmer.stem(t) for t in tokens]
    except ImportError:
        raise ImportError(
            "nltk is required for stemming. Install it with: pip install nltk"
        )


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        ("Basic match info",   "team: Argentina France. round: Final. score: 3-3"),
        ("Accented name",      "goal: Angel Di Maria 36' Assist: Alexis Mac Allister"),
        ("Accented name",      "goal: Kylian Mbappe penalty 80"),
        ("Apostrophe name",    "substitution: Georges-Kevin N'Koudou for Bryan Mbeumo"),
        ("Curly apostrophe",   "substitution: David O\u2019Leary for Steve Staunton"),
        ("Stopwords",          "notes: Argentina won on penalty kicks following extra time"),
    ]

    print(f"{'Case':<22} {'Input':<55} Tokens")
    print("-" * 110)
    for label, s in samples:
        tokens = preprocess(s)
        print(f"{label:<22} {s:<55} {tokens}")

    print("\n--- generate_variants() check ---")
    for token in ["n'koudou", "o'leary", "mbappe", "semifinal"]:
        print(f"  {token!r:15} -> {generate_variants(token)}")

    print("\n--- Query consistency check ---")
    for query in ["n'koudou", "nkoudou", "koudou", "n koudou"]:
        tokens = preprocess_query(query)
        variants = [generate_variants(t) for t in tokens]
        print(f"  {query!r:15} -> tokens={tokens}  variants={variants}")