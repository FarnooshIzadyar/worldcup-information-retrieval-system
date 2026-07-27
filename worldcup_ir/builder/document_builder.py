"""
Converts Match objects into searchable Document objects.

Responsibilities:
    - Assemble a flat, labelled text representation of each match.
    - Populate Document.metadata with structured fields for result display.

Explicitly out of scope:
    - Text normalisation and tokenization (preprocessor.py)
    - Indexing or ranking
"""

from ..loader.models import Document, Match


def build_document(match: Match) -> Document:
    """
    Produce one match-level Document from a Match.

    The text is label-prefixed so the query processor can later support
    field-scoped queries such as `referee:marciniak` or `team:argentina`.
    """

    parts: list[str] = [
        f"team: {match.home_team} {match.away_team}",
        f"round: {match.stage}",
        f"venue: {match.venue}",
        f"date: {match.date}",
        f"score: {match.score_display}",
        f"host: {match.host}",
    ]

    def add_field(field: str, value: str) -> None:
        """Append a labelled field if it has a non-empty value."""
        if value:
            parts.append(f"{field}: {value}")

    # --- Match-level information ---------------------------------------------------
    if match.home_score == match.away_score:
        add_field("result", "draw")

    if match.notes:
        add_field("notes", match.notes)

    # --- People ---------------------------------------------------
    if match.referee:
        add_field("referee", match.referee)

    if match.home_manager:
        add_field("manager", match.home_manager)

    if match.away_manager:
        add_field("manager", match.away_manager)

    if match.home_captain:
        add_field("captain", match.home_captain)
        add_field("player", match.home_captain)

    if match.away_captain:
        add_field("captain", match.away_captain)
        add_field("player", match.away_captain)

    # --- Goals ---------------------------------------------------
    for event in match.home_goals + match.away_goals:
        text = f"goal: {event.player}"
        if event.minute:
            text += f" {event.minute}"
        if event.extra:
            text += f" {event.extra}"
        parts.append(text)
        add_field("player", event.player)

    # In-match penalty goals
    for event in match.home_penalty_goals + match.away_penalty_goals:
        parts.append(f"goal: {event.player} penalty {event.minute}")
        add_field("player", event.player)

    # Own goals
    for event in match.home_own_goals + match.away_own_goals:
        if event.player:
            parts.append(f"own goal: {event.player} {event.minute}")
            add_field("player", event.player)

    # --- Penalty shootout ---------------------------------------------------
    if match.home_shootout_goals or match.away_shootout_goals:
        parts.append("penalty shootout")

        for event in match.home_shootout_goals + match.away_shootout_goals:
            add_field("shootout goal", event.player)
            add_field("player", event.player)

        for event in match.home_shootout_misses + match.away_shootout_misses:
            add_field("shootout miss", event.player)
            add_field("player", event.player)

    # --- Penalty misses ---------------------------------------------------
    for event in match.home_penalty_misses + match.away_penalty_misses:
        if event.player:
            add_field("penalty miss", event.player)
            add_field("player", event.player)

    # --- Cards ---------------------------------------------------
    for event in match.home_yellow_cards + match.away_yellow_cards:
        if event.player:
            add_field("yellow card", event.player)
            add_field("player", event.player)

    for name in match.home_red_cards + match.away_red_cards:
        if name:
            add_field("red card", name)
            add_field("player", name)

    # --- Substitutions ---------------------------------------------------
    for event in match.home_substitutions + match.away_substitutions:
        if event.player:
            parts.append(f"substitution: {event.player} {event.extra}")
            add_field("player", event.player)

    text = ". ".join(parts)

    title = (
        f"{match.home_team} vs {match.away_team}"
        f" — {match.stage} {match.year}"
    )

    metadata = {
        "year": match.year,
        "stage": match.stage,
        "venue": match.venue,
        "home_team": match.home_team,
        "away_team": match.away_team,
        "score": match.score_display,
        "referee": match.referee,
        "home_penalty": match.home_penalty,
        "away_penalty": match.away_penalty,
        "notes": match.notes,
        "home_scorers": [e.player for e in match.home_goals + match.home_penalty_goals],
        "away_scorers": [e.player for e in match.away_goals + match.away_penalty_goals],
    }

    return Document(doc_id=match.doc_id, title=title, text=text, metadata=metadata,)


def build_documents(matches: list[Match]) -> list[Document]:
    """Build one Document per Match."""
    return [build_document(m) for m in matches]


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import logging
    from ..loader import load_matches

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/matches_1930_2022.csv"
    matches = load_matches(csv_path)
    docs = build_documents(matches)

    print(f"Built {len(docs)} documents.\n")

    # Print the first document in full
    d = docs[0]
    print(f"{'=' * 60}")
    print(f"Title    : {d.title}")
    print(f"Doc ID   : {d.doc_id}")
    print(f"Metadata : {d.metadata}")
    print(f"\nText:\n{d.text}")
    print(f"{'=' * 60}")
