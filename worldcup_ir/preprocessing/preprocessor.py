"""
Text normalisation and tokenization.

Single responsibility: convert a raw text string into a list of
normalised tokens. Both the indexer and query processor call this
module so normalisation is guaranteed to be identical on both sides.

Pipeline:
    raw text
        → lowercase
        → accent stripping
        → tokenization  (preserves intra-word apostrophes: N'Koudou, O'Neill)
        → token/variant expansion  (N'Koudou → n'koudou, nkoudou, koudou)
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
# Preserves intra-word apostrophes so N'Koudou is captured as one unit
# before expansion rather than being split by the regex itself.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")


# ---------------------------------------------------------------------------
# Token expansion
# ---------------------------------------------------------------------------

def _expand_token(token: str) -> list[str]:
    """
    Generate equivalent searchable forms of a token.

    Ensures that any surface form a user might type maps to a hit:
        "n'koudou" → ["n'koudou", "nkoudou", "koudou"]
        "o'leary"  → ["o'leary", "oleary", "leary"]

    Single-char variants (e.g. "n" from "n'koudou") are excluded since
    they are too short to be meaningful and would bloat the index.
    """
    variants: set[str] = {token}

    if "'" in token:
        # Collapsed form: n'koudou → nkoudou
        variants.add(token.replace("'", ""))
        # Individual parts: n'koudou → n, koudou
        variants.update(part for part in token.split("'") if part)

    # Discard single-char variants — they are noise, not signal
    return sorted(v for v in variants if len(v) > 1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(text: str, stem: bool = False) -> list[str]:
    """
    Normalise and tokenise a text string.

    Args:
        text:  Raw document text or query string.
        stem:  Apply Porter stemming when True. Off by default since
               player/team names stem poorly and are the primary search
               targets. Enable only if recall on common nouns matters.

    Returns:
        Ordered list of normalised, expanded tokens with stopwords removed.
    """
    # Lowercase before NFD so accent categories are predictable
    text = text.lower()

    # Strip combining diacritical marks via Unicode decomposition
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    raw_tokens = _TOKEN_RE.findall(text)

    tokens: list[str] = []
    for token in raw_tokens:
        if token in _STOPWORDS:
            continue
        tokens.extend(_expand_token(token))

    if stem:
        tokens = _stem(tokens)

    return tokens


def preprocess_query(query: str, stem: bool = False) -> list[str]:
    """
    Normalise a user query string.

    Identical pipeline to preprocess() — kept as a separate entry point
    so the query processor can add query-specific logic later (e.g.
    handling field-scoped syntax like `referee:marciniak`) without
    touching the document preprocessing path.
    """
    return preprocess(query, stem=stem)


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
        ("Basic match info", "team: Argentina France. round: Final. score: 3-3"),
        ("Accented name", "goal: Ángel Di María 36' Assist: Alexis Mac Allister"),
        ("Accented name", "goal: Kylian Mbappé penalty 80"),
        ("Accented name", "yellow card: Enzo Fernández"),
        ("Apostrophe in name", "substitution: Georges-Kévin N'Koudou for Bryan Mbeumo"),
        ("Apostrophe in name", "substitution: David O'Leary for Steve Staunton"),
        ("Stopwords", "notes: Argentina won on penalty kicks following extra time"),
        ("Simple", "referee: Szymon Marciniak"),
    ]

    print(f"{'Case':<22} {'Input':<50}  Tokens")
    print("-" * 110)
    for label, s in samples:
        tokens = preprocess(s)
        print(f"{label:<22} {s:<50}  {tokens}")

    # Verify query-side consistency
    print("\n--- Query expansion check ---")
    for query in ["n'koudou", "nkoudou", "koudou", "n koudou", "o'leary", "oleary", "leary"]:
        tokens = preprocess_query(query)
        print(f"  Query {query!r:15} → {tokens}")
