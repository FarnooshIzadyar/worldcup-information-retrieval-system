"""
CSV ingestion layer.

Single public function: load_matches(csv_path) → list[Match]

Responsibilities:
    - Read the CSV with pandas.
    - Delegate cleaning to cleaners.py and parsing to parsers.py.
    - Assemble and return Match dataclass instances.

"""

import logging

import pandas as pd

from .cleaners import _safe_str, _safe_int, _safe_float
from .parsers import (
    _parse_event_list,
    _parse_own_goal_field,
    _parse_penalty_goal_field,
    _parse_officials,
    _parse_player_list,
)
from .models import Match

logger = logging.getLogger(__name__)


def load_matches(csv_path: str) -> list[Match]:
    """
    Read the World Cup CSV and return one Match per row.

    Args:
        csv_path: Path to matches_1930_2022.csv.

    Returns:
        List of Match objects ordered by CSV row index.
    """
    df = pd.read_csv(csv_path)
    logger.info("Read %d rows from %s", len(df), csv_path)

    matches: list[Match] = []

    for idx, row in df.iterrows():
        ctx = f"row {idx}"  # passed to parsers for meaningful warning messages

        home_score = _safe_int(row.get("home_score"))
        away_score = _safe_int(row.get("away_score"))
        score_display = (
            f"{home_score}-{away_score}"
            if home_score is not None and away_score is not None
            else ""
        )

        match = Match(
            # Identity
            doc_id=int(idx),
            year=_safe_int(row.get("Year")),
            date=_safe_str(row.get("Date")),
            stage=_safe_str(row.get("Round")),
            venue=_safe_str(row.get("Venue")),
            host=_safe_str(row.get("Host")),

            # Teams
            home_team=_safe_str(row.get("home_team")),
            away_team=_safe_str(row.get("away_team")),
            home_manager=_safe_str(row.get("home_manager")),
            away_manager=_safe_str(row.get("away_manager")),
            home_captain=_safe_str(row.get("home_captain")),
            away_captain=_safe_str(row.get("away_captain")),

            # Officials
            referee=_safe_str(row.get("Referee")),
            officials=_parse_officials(row.get("Officials"), ctx),

            # Score
            home_score=home_score,
            away_score=away_score,
            score_display=score_display,
            home_penalty=_safe_int(row.get("home_penalty")),
            away_penalty=_safe_int(row.get("away_penalty")),
            notes=_safe_str(row.get("Notes")),

            # Stats
            home_xg=_safe_float(row.get("home_xg")),
            away_xg=_safe_float(row.get("away_xg")),
            attendance=_safe_int(row.get("Attendance")),

            # Events
            home_goals=_parse_event_list(row.get("home_goal_long"), f"{ctx} home_goal_long"),
            away_goals=_parse_event_list(row.get("away_goal_long"), f"{ctx} away_goal_long"),
            home_own_goals=_parse_own_goal_field(row.get("home_own_goal"), f"{ctx} home_own_goal"),
            away_own_goals=_parse_own_goal_field(row.get("away_own_goal"), f"{ctx} away_own_goal"),
            home_penalty_goals=_parse_penalty_goal_field(row.get("home_penalty_goal"), f"{ctx} home_penalty_goal"),
            away_penalty_goals=_parse_penalty_goal_field(row.get("away_penalty_goal"), f"{ctx} away_penalty_goal"),
            home_penalty_misses=_parse_event_list(row.get("home_penalty_miss_long"), f"{ctx} home_penalty_miss_long"),
            away_penalty_misses=_parse_event_list(row.get("away_penalty_miss_long"), f"{ctx} away_penalty_miss_long"),
            home_shootout_goals=_parse_event_list(row.get("home_penalty_shootout_goal_long"),
                                                  f"{ctx} home_shootout_goal"),
            away_shootout_goals=_parse_event_list(row.get("away_penalty_shootout_goal_long"),
                                                  f"{ctx} away_shootout_goal"),
            home_shootout_misses=_parse_event_list(row.get("home_penalty_shootout_miss_long"),
                                                   f"{ctx} home_shootout_miss"),
            away_shootout_misses=_parse_event_list(row.get("away_penalty_shootout_miss_long"),
                                                   f"{ctx} away_shootout_miss"),
            home_yellow_cards=_parse_event_list(row.get("home_yellow_card_long"), f"{ctx} home_yellow_card"),
            away_yellow_cards=_parse_event_list(row.get("away_yellow_card_long"), f"{ctx} away_yellow_card"),
            home_red_cards=_parse_player_list(row.get("home_red_card")),
            away_red_cards=_parse_player_list(row.get("away_red_card")),
            home_substitutions=_parse_event_list(row.get("home_substitute_in_long"), f"{ctx} home_substitutions"),
            away_substitutions=_parse_event_list(row.get("away_substitute_in_long"), f"{ctx} away_substitutions"),
        )

        matches.append(match)

    logger.info("Successfully built %d Match objects", len(matches))
    return matches


# ---------------------------------------------------------------------------
# Sanity check — run directly to verify parsing output
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "../data/matches_1930_2022.csv"
    matches = load_matches(csv_path)

    m = matches[0]
    print(f"\n{'=' * 50}")
    print(f"  {m.home_team} vs {m.away_team}  ({m.year})")
    print(f"  Stage     : {m.stage}")
    print(f"  Venue     : {m.venue}")
    print(f"  Score     : {m.score_display}")
    print(f"  Referee   : {m.referee}")
    print(f"  Officials : {m.officials}")
    print(f"  Home goals: {[(e.minute, e.player) for e in m.home_goals]}")
    print(f"  Away goals: {[(e.minute, e.player) for e in m.away_goals]}")
    print(f"  Pen goals : {[(e.minute, e.player) for e in m.home_penalty_goals]}")
    print(f"  Shootout  : {[e.player for e in m.home_shootout_goals]}")
    print(f"  Yellow (h): {[e.player for e in m.home_yellow_cards]}")
    print(f"  Yellow (a): {[e.player for e in m.away_yellow_cards]}")
    print(f"  Subs (h)  : {[(e.player, e.extra) for e in m.home_substitutions]}")
    print(f"  Notes     : {m.notes}")
    print(f"{'=' * 50}\n")

    shootouts = [m for m in matches if m.home_shootout_goals or m.away_shootout_goals]
    oldest = min(matches, key=lambda x: x.year or 9999)
    print(f"Total matches       : {len(matches)}")
    print(f"With shootout data  : {len(shootouts)}")
    print(f"Oldest match        : {oldest.home_team} vs {oldest.away_team} ({oldest.year})")
