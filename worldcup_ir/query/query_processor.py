"""
Query parsing and execution against the inverted index.

Supported query types:
    Keyword:      messi final
                  Implicit AND — returns docs containing all terms.

    Boolean:      mbappe AND goal
                  mbappe OR ronaldo
                  NOT messi
                  argentina NOT france
                  Operators must be uppercase. Evaluated left to right;
                  parentheses are not supported.

    Field-scoped: team:argentina
                  referee:marciniak
                  round:final
                  team:argentina-france  (hyphens in values supported)
                  goal:n'koudou          (apostrophes in values supported)
                  Can be mixed with keyword/boolean terms.
"""

import logging
import re
from dataclasses import dataclass

from ..index.indexer import InvertedIndex
from ..preprocessing import preprocess_query, generate_variants

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported field prefixes — must match labels used in document_builder.py
# ---------------------------------------------------------------------------
_VALID_FIELDS: frozenset[str] = frozenset({
    "team", "round", "venue", "date", "score", "host", "result",
    "player", "referee", "manager", "captain", "goal", "notes",
    "yellow card", "red card", "substitution", "penalty",
    "own goal", "shootout goal", "shootout miss", "penalty miss",
})

_BOOLEAN_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "NOT"})

# Captures field:value pairs (including hyphens and apostrophes in values),
# uppercase boolean operators, and any other non-whitespace token — in that
# priority order so field syntax is never split prematurely.
_QUERY_TOKEN_RE = re.compile(r'\S+:\S+|\b(?:AND|OR|NOT)\b|\S+')


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class QueryResult:
    """Outcome of a parsed and executed query."""
    doc_ids:      set[int]   # matching document IDs before ranking
    parsed_terms: list[str]  # canonical terms actually looked up in the index
    query_type:   str        # "keyword", "boolean", or "field"
    warnings:     list[str]  # unknown fields, malformed syntax, empty results


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_boolean_tokens(tokens: list[str]) -> list[str]:
    """
    Detect malformed boolean expressions and return warning messages.

    Checks for:
        - Consecutive operators (AND AND, OR NOT, etc.)
        - Trailing operator at end of query
    """
    warnings: list[str] = []
    prev_was_operator = False

    if tokens and tokens[0] in {"AND", "OR"}:
        warnings.append(
            f"Query cannot start with operator '{tokens[0]}'"
        )

    for i, token in enumerate(tokens):
        is_op = token in _BOOLEAN_OPERATORS
        if is_op and prev_was_operator:
            warnings.append(
                f"Consecutive operators at position {i}: "
                f"'{tokens[i-1]} {token}' — query may return unexpected results"
            )
        prev_was_operator = is_op

    if tokens and tokens[-1] in _BOOLEAN_OPERATORS:
        warnings.append(
            f"Trailing operator '{tokens[-1]}' at end of query — it will be ignored"
        )

    return warnings


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup(term: str, index: InvertedIndex) -> set[int]:
    """
    Return the set of doc IDs containing any variant of term.
    Mirrors the variant expansion done at index time.
    """
    doc_ids: set[int] = set()
    for variant in generate_variants(term):
        doc_ids |= set(index.index.get(variant, {}).keys())
    return doc_ids


def _parse_field_term(raw: str, index: InvertedIndex, warnings: list[str]) -> tuple[set[int], list[str]]:
    """
    Resolve a field:value token against the index.

    Returns (matching_doc_ids, canonical_terms_used).

    Field-scoped lookup intersects docs containing the field label token
    with docs containing the value tokens. This works because
    document_builder.py prefixes every value with its label in the text,
    so the field token co-occurs only with its own values.
    """
    field, _, value = raw.partition(":")
    field = field.lower().strip()
    parsed: list[str] = []

    if not value:
        warnings.append(f"Empty value for field {field!r} — ignoring term")
        return set(), parsed

    if field not in _VALID_FIELDS:
        warnings.append(f"Unknown field {field!r} — treating as keyword search")
        value_tokens = preprocess_query(value)
        parsed.extend(value_tokens)
        if not value_tokens:
            return set(), parsed
        result = _lookup(value_tokens[0], index)
        for t in value_tokens[1:]:
            result &= _lookup(t, index)
        return result, parsed

    value_tokens = preprocess_query(value)
    parsed.extend(value_tokens)

    if not value_tokens:
        warnings.append(f"Field value {value!r} produced no tokens after preprocessing")
        return set(), parsed

    # Intersect: document must contain both the field label and the value
    result = _lookup(field, index)
    for t in value_tokens:
        result &= _lookup(t, index)
    return result, parsed


def _resolve_term(
    raw: str,
    index: InvertedIndex,
    warnings: list[str],
) -> tuple[set[int], list[str]]:
    """
    Dispatch a single non-operator query token to the right resolver.
    Returns (matching_doc_ids, canonical_terms_used).
    """
    if ":" in raw:
        return _parse_field_term(raw, index, warnings)

    tokens = preprocess_query(raw)
    if not tokens:
        return set(), []

    result = _lookup(tokens[0], index)
    for t in tokens[1:]:
        result &= _lookup(t, index)
    return result, tokens


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def execute_query(raw_query: str, index: InvertedIndex) -> QueryResult:
    """
    Parse and execute a raw user query against the inverted index.

    Boolean operators (AND, OR, NOT) must be uppercase.
    NOT at the start of a query is valid: NOT messi returns all docs
    that do not mention Messi.
    Field-scoped terms use colon syntax: field:value.
    All other tokens are treated as keyword terms with implicit AND.

    Args:
        raw_query:  Raw string typed by the user.
        index:      Built InvertedIndex from indexer.build_index().

    Returns:
        QueryResult with matching doc IDs and parse metadata.
    """
    raw_query = raw_query.strip()
    if not raw_query:
        return QueryResult(set(), [], "keyword", ["Empty query"])

    warnings:     list[str] = []
    parsed_terms: list[str] = []

    tokens = _QUERY_TOKEN_RE.findall(raw_query)

    # Detect query type
    has_boolean = any(t in _BOOLEAN_OPERATORS for t in tokens)
    has_field   = any(":" in t for t in tokens)
    query_type  = "boolean" if has_boolean else ("field" if has_field else "keyword")

    # --- Boolean execution ----------------------------------------------
    if query_type == "boolean":
        warnings.extend(_validate_boolean_tokens(tokens))

        all_docs: set[int] = set(index.documents.keys())
        result:   set[int] | None = None
        pending_op = "AND"

        for token in tokens:
            if token in _BOOLEAN_OPERATORS:
                pending_op = token
                continue

            operand, terms = _resolve_term(token, index, warnings)
            parsed_terms.extend(terms)

            if result is None:
                # Handle leading NOT: NOT messi = all docs minus messi docs
                result = (all_docs - operand) if pending_op == "NOT" else operand
            elif pending_op == "AND":
                result &= operand
            elif pending_op == "OR":
                result |= operand
            elif pending_op == "NOT":
                result -= operand

            pending_op = "AND"

        return QueryResult(result or set(), parsed_terms, query_type, warnings)

    # --- Keyword / field execution (implicit AND) -----------------------
    result = set(index.documents.keys())
    for token in tokens:
        operand, terms = _resolve_term(token, index, warnings)
        parsed_terms.extend(terms)
        result &= operand

    return QueryResult(result, parsed_terms, query_type, warnings)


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

    queries = [
        # Core functionality
        ("Keyword",              "messi final"),
        ("Boolean AND",          "mbappe AND goal"),
        ("Boolean OR",           "penalty OR shootout"),
        ("Boolean NOT",          "argentina NOT france"),
        ("Leading NOT",          "NOT messi"),
        ("Field team",           "team:argentina"),
        ("Field referee",        "referee:marciniak"),
        ("Field round",          "round:final"),
        ("Mixed field+keyword",  "team:argentina round:final"),
        # Variant handling
        ("Apostrophe value",     "goal:n'koudou"),
        ("Bare apostrophe name", "n'koudou"),
        ("Collapsed name",       "nkoudou"),
        # Edge cases
        ("Unknown field",        "player:messi"),
        ("Empty field value",    "team:"),
        ("Consecutive operators","messi AND AND final"),
        ("Trailing operator",    "messi AND"),
        ("Empty query",          ""),
    ]

    print(f"\n{'Case':<25} {'Query':<30} {'Type':<10} {'Hits':>5}  Warnings / Top result")
    print("-" * 110)
    for label, q in queries:
        result = execute_query(q, index)
        top = index.documents[next(iter(sorted(result.doc_ids)))].title if result.doc_ids else "—"
        warn = f"  ⚠ {result.warnings[0]}" if result.warnings else ""
        print(f"{label:<25} {q:<30} {result.query_type:<10} {len(result.doc_ids):>5}  {top}{warn}")