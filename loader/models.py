"""
models.py — Core domain dataclasses.
"""

from dataclasses import dataclass, field


@dataclass
class Event:
    """A single in-match occurrence (goal, card, substitution, etc.)."""
    minute: str
    player: str
    score:  str = ""
    extra:  str = ""


@dataclass
class Match:
    """Structured representation of one CSV row."""

    # Identity
    doc_id: int
    year:   int | None
    date:   str
    stage:  str
    venue:  str
    host:   str

    # Teams
    home_team:    str
    away_team:    str
    home_manager: str
    away_manager: str
    home_captain: str
    away_captain: str

    # Officials
    referee:  str
    officials: dict = field(default_factory=dict)  # { role: name }

    # Score
    home_score:    int | None = None
    away_score:    int | None = None
    score_display: str = ""
    home_penalty:  int | None = None
    away_penalty:  int | None = None
    notes:         str = ""

    # Stats
    home_xg:    float | None = None
    away_xg:    float | None = None
    attendance: int | None   = None

    # Events
    home_goals:           list[Event] = field(default_factory=list)
    away_goals:           list[Event] = field(default_factory=list)
    home_own_goals:       list[Event] = field(default_factory=list)
    away_own_goals:       list[Event] = field(default_factory=list)
    home_penalty_goals:   list[Event] = field(default_factory=list)
    away_penalty_goals:   list[Event] = field(default_factory=list)
    home_penalty_misses:  list[Event] = field(default_factory=list)
    away_penalty_misses:  list[Event] = field(default_factory=list)
    home_shootout_goals:  list[Event] = field(default_factory=list)
    away_shootout_goals:  list[Event] = field(default_factory=list)
    home_shootout_misses: list[Event] = field(default_factory=list)
    away_shootout_misses: list[Event] = field(default_factory=list)
    home_yellow_cards:    list[Event] = field(default_factory=list)
    away_yellow_cards:    list[Event] = field(default_factory=list)
    home_red_cards:       list[str]   = field(default_factory=list)
    away_red_cards:       list[str]   = field(default_factory=list)
    home_substitutions:   list[Event] = field(default_factory=list)
    away_substitutions:   list[Event] = field(default_factory=list)


@dataclass
class Document:
    """
    Unit of retrieval

    At match level, one Match produces one Document.
    At event level, one Match produces many Documents.
    """
    doc_id:   int
    title:    str        # e.g. "Argentina vs France — Final 2022"
    text:     str        # flat searchable text assembled by document_builder
    metadata: dict = field(default_factory=dict)  # preserves structured fields for display