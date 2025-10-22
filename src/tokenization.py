from typing import List, Iterable

from nltk.tokenize import word_tokenize
from src.preprocessing import ensure_nltk_resources, tokenize_words_clean


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    import re
    return re.sub(r"\s+", " ", text).strip()


# Unify apostrophes so we can handle possessives consistently
def normalize_apostrophes(text: str) -> str:
    """
    Replace curly apostrophes (’ and similar) with straight ASCII apostrophe (').
    """
    # Map common curly quotes to ASCII apostrophe
    table = {
        "\u2019": "'",  # right single quotation mark
        "\u2018": "'",  # left single quotation mark
        "\u02BC": "'",  # modifier letter apostrophe
    }
    # Replace each occurrence using str.translate-like logic
    for src, dst in table.items():
        text = text.replace(src, dst)
    return text


# Remove English possessive suffix "'s" from the end of a token
def strip_possessive(token: str) -> str:
    """
    Remove trailing "'s" or "’s" from token; return unchanged if not present.
    """
    # Normalize curly quotes first to ensure consistent matching
    t = token.replace("’", "'")
    # If the token ends with "'s", remove it
    return t[:-2] if t.endswith("'s") else token


def word_tokens_raw(text: str, language: str = "english") -> List[str]:
    """Return raw tokens (includes punctuation) using NLTK."""
    ensure_nltk_resources()
    return word_tokenize(text, language=language)


# Small predicates for token categories
def is_alpha(s: str) -> bool:
    """True if s contains letters only."""
    return s.isalpha()


def is_number(s: str) -> bool:
    """True if s is purely numeric (e.g., '2025')."""
    return s.isnumeric()


def is_alphanum(s: str) -> bool:
    """True if s has at least one letter or digit."""
    return any(ch.isalnum() for ch in s)


# Apply configurable filtering on already-lowercased tokens (post-cleaning stage)
def filter_tokens(tokens: List[str],
                  keep_numbers: bool = True,
                  min_len: int = 2,
                  allow_alphanum: bool = True) -> List[str]:
    """
    Filter tokens with simple, configurable rules:
    - drop tokens shorter than min_len
    - drop numbers if keep_numbers=False
    - if allow_alphanum=False, keep only pure letters (drop alphanumerics like 'co2')
    """
    # Prepare the output list
    out: List[str] = []
    # Iterate token by token
    for t in tokens:
        # Skip too-short tokens
        if len(t) < min_len:
            continue
        # Drop numbers if requested
        if not keep_numbers and is_number(t):
            continue
        # If alphanumerics are not allowed, require pure letters
        if not allow_alphanum and not is_alpha(t):
            continue
        # Keep the token if it passed all filters
        out.append(t)
    # Return filtered result
    return out


def preview_list(items: List[str], limit: int = 25) -> str:
    """Return a compact preview string for lists."""
    first = ", ".join(items[:limit])
    return f"{len(items)} items total. First {min(limit, len(items))}: {first}"
