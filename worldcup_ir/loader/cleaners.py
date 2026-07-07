"""
cleaners.py — Low-level text normalisation utilities.

All functions are stateless and side-effect free.
"""

import re
import pandas as pd

_HTML_ENTITIES: dict[str, str] = {
    "&rsquor;": "'",
    "&lsquor;": "'",
    "&rsquo;": "'",
    "&lsquo;": "'",
    "&amp;": "&",
    "&nbsp;": " ",
    "\xa0": " ",  # non-breaking space common in the Officials column
}

_APOSTROPHE_VARIANTS = str.maketrans({
    "\u2019": "'",  # right single quotation mark
    "\u2018": "'",  # left single quotation mark
    "\u02BC": "'",  # modifier letter apostrophe
    "\u0060": "'",  # grave accent
})


def _clean_text(text: str) -> str:
    text = text.translate(_APOSTROPHE_VARIANTS)
    for entity, replacement in _HTML_ENTITIES.items():
        text = text.replace(entity, replacement)
    return re.sub(r"\s+", " ", text).strip()


def _safe_str(value) -> str:
    """Return empty string for NaN/None, otherwise a cleaned string."""
    if pd.isna(value):
        return ""
    return _clean_text(str(value))


def _safe_int(value) -> int | None:
    """Return None for unparseable or missing values instead of raising."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _safe_float(value) -> float | None:
    """Return None for unparseable or missing values instead of raising."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
