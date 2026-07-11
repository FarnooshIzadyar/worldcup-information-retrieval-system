"""
Parsers for complex, semi-structured CSV columns.

Each parser is responsible for exactly one column family.
Failures are logged rather than silently ignored so data quality
issues surface during development.
"""

import logging
import re
import csv

import pandas as pd

from .cleaners import _clean_text, _safe_str
from .models import Event

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event-list columns  (home_goal_long, home_yellow_card_long, etc.)
# ---------------------------------------------------------------------------
# Raw format (string representation of a Python list):
#   "['36&rsquor;|2:0|Ángel Di María|Assist:|Alexis Mac Allister', '108&rsquor;|3:2|Lionel Messi']"
#
# Pipe-separated fields per item:  minute | score | player | extra...
#
# We extract items with a regex BEFORE cleaning HTML entities because
# &rsquor; → ' would collide with the list's string delimiters.

_EXPECTED_MIN_FIELDS = 1
_EXPECTED_MAX_FIELDS = 6


def _parse_event_list(raw, context: str = "") -> list[Event]:
    """Parse a pipe-delimited event-list column into Event objects."""
    if pd.isna(raw):
        return []

    raw_str = str(raw)

    items = next(csv.reader([raw_str.strip("[]")], quotechar="'", skipinitialspace=True), [])

    if not items:
        # Single-item cell without list wrapping
        items = [raw_str.strip("[] \"'")]

    events = []
    for item in items:
        item = _clean_text(item)
        parts = [p.strip() for p in item.split("|")]

        if len(parts) < _EXPECTED_MIN_FIELDS:
            logger.warning("Skipping malformed event item in %s: %r", context, item)
            continue

        if len(parts) > _EXPECTED_MAX_FIELDS:
            logger.warning("Unexpected field count (%d) in %s: %r", len(parts), context, item)

        events.append(Event(
            minute=parts[0] if len(parts) > 0 else "",
            score=parts[1] if len(parts) > 1 else "",
            player=parts[2] if len(parts) > 2 else "",
            extra=" ".join(parts[3:]) if len(parts) > 3 else "",
        ))

    return events


# ---------------------------------------------------------------------------
# Own-goal columns  (home_own_goal, away_own_goal)
# ---------------------------------------------------------------------------
# Format: "Player (OG) · minute|Player (OG) · minute"
# Same '·'-delimited structure as penalty goals but with (OG) marker.

_OWN_GOAL_PATTERN = re.compile(r"^(.+?)\s*\(OG\)\s*·\s*(\S+)")


def _parse_own_goal_field(raw, context: str = "") -> list[Event]:
    """Parse the own-goal columns which use a '·'-delimited format."""
    if pd.isna(raw):
        return []

    events = []
    for entry in _clean_text(str(raw)).split("|"):
        entry = entry.strip()
        if not entry:
            continue

        m = _OWN_GOAL_PATTERN.match(entry)
        if m:
            events.append(Event(player=m.group(1).strip(), minute=m.group(2).strip(), extra="(OG)"))
        else:
            logger.warning("Could not parse own goal entry in %s: %r", context, entry)
            events.append(Event(player=entry, minute="", extra="(OG)"))

    return events


# ---------------------------------------------------------------------------
# Penalty-goal columns  (home_penalty_goal, away_penalty_goal)
# ---------------------------------------------------------------------------
# Different format from the _long columns:
#   "Lionel Messi (P) · 23|Kylian Mbappé (P) · 80"
# Pipe-separated entries; each entry is "Player (P) · minute".

_PENALTY_GOAL_PATTERN = re.compile(r"^(.+?)\s*\(P\)\s*·\s*(\S+)")


def _parse_penalty_goal_field(raw, context: str = "") -> list[Event]:
    """Parse the penalty-goal columns which use a '·'-delimited format."""
    if pd.isna(raw):
        return []

    events = []
    for entry in _clean_text(str(raw)).split("|"):
        entry = entry.strip()
        if not entry:
            continue

        m = _PENALTY_GOAL_PATTERN.match(entry)
        if m:
            events.append(Event(player=m.group(1).strip(), minute=m.group(2).strip(), extra="(P)"))
        else:
            logger.warning("Could not parse penalty goal entry in %s: %r", context, entry)
            # Store raw entry rather than discard it
            events.append(Event(player=entry, minute="", extra="(P)"))

    return events


# ---------------------------------------------------------------------------
# Officials column
# ---------------------------------------------------------------------------
# Raw format (·-separated):
#   "Szymon Marciniak (Referee) · Paweł Sokolnicki (AR1) · ..."

_OFFICIAL_PATTERN = re.compile(r"^(.+?)\s*\((.+?)\)\s*$")


def _parse_officials(raw, context: str = "") -> dict[str, str]:
    """Parse the Officials column into a { role: name } mapping."""
    if pd.isna(raw):
        return {}

    officials: dict[str, str] = {}
    for entry in re.split(r"\s*·\s*", _clean_text(str(raw))):
        entry = entry.strip()
        if not entry:
            continue
        m = _OFFICIAL_PATTERN.match(entry)
        if m:
            officials[m.group(2).strip()] = m.group(1).strip()
        else:
            logger.warning("Could not parse official entry in %s: %r", context, entry)

    return officials


# ---------------------------------------------------------------------------
# Simple dot-separated player lists  (home_red_card, away_red_card)
# ---------------------------------------------------------------------------

def _parse_player_list(raw) -> list[str]:
    """Split a '·'-separated player name list into individual names."""
    if pd.isna(raw):
        return []
    return [_safe_str(p) for p in re.split(r"\s*·\s*", str(raw)) if p.strip()]
