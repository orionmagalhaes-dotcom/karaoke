"""Text normalization utilities for deduplicating songs across Deezer, iTunes, LRCLIB, and YouTube."""

from __future__ import annotations

import re
import unicodedata

_SUFFIX_RE = re.compile(
    r"\s*(?:-|\u2013|\u2014)\s*(?:ao vivo|live|remaster(?:ed)?|ac[uú]stico|acoustic|radio edit|vers[aã]o .*|version).*$",
    re.IGNORECASE,
)
_FEAT_RE = re.compile(r"\s+(?:feat\.?|ft\.?|part\.?)\s+.*$", re.IGNORECASE)


def normalize_key(text: str) -> str:
    """Normalize a song title or artist name for fuzzy deduplication."""
    s = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = _SUFFIX_RE.sub("", s)
    s = _FEAT_RE.sub("", s)
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def make_song_norm_key(title: str, artist: str) -> str:
    """Build a canonical 'title|artist' deduplication key."""
    return f"{normalize_key(title)}|{normalize_key(artist)}"
