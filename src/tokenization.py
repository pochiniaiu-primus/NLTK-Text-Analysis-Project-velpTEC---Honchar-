from dataclasses import dataclass
from typing import List, Iterable, Set

from src.preprocessing import (
    ensure_nltk_resources,
    build_stopword_set,
    tokenize_words_clean,  # we still reuse its battle-tested cleaning
)

import re


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_apostrophes(text: str) -> str:
    """Replace curly apostrophes with ASCII '."""
    table = {"\u2019": "'", "\u2018": "'", "\u02BC": "'"}
    for src, dst in table.items():
        text = text.replace(src, dst)
    return text


def strip_possessive(token: str) -> str:
    """Remove trailing "'s"/"’s" if present."""
    t = token.replace("’", "'")
    return t[:-2] if t.endswith("'s") else token


def is_alpha(s: str) -> bool:
    """True if s contains only letters."""
    return s.isalpha()


def is_number(s: str) -> bool:
    """True if s is purely numeric."""
    return s.isnumeric()


def is_alphanum(s: str) -> bool:
    """True if s has at least one letter or digit."""
    return any(ch.isalnum() for ch in s)


def filter_tokens(tokens: List[str],
                  keep_numbers: bool = True,
                  min_len: int = 2,
                  allow_alphanum: bool = True) -> List[str]:
    """Apply simple configurable filters over tokens."""
    out: List[str] = []
    for t in tokens:
        if len(t) < min_len:
            continue
        if not keep_numbers and is_number(t):
            continue
        if not allow_alphanum and not is_alpha(t):
            continue
        out.append(t)
    return out


def preview_list(items: List[str], limit: int = 25) -> str:
    """Return a compact preview string for lists."""
    first = ", ".join(items[:limit])
    return f"{len(items)} items total. First {min(limit, len(items))}: {first}"


# Group all tokenization knobs in one place
@dataclass
class TokenizationConfig:
    """
    Configuration for the tokenization pipeline.
    - language: NLTK language code (e.g., 'english')
    - extra_stop: optional domain stopwords to merge
    - keep_hyphens: whether to keep hyphenated tokens that contain letters/digits
    - strip_poss: whether to strip English possessive "'s"
    - keep_numbers: whether to keep numeric tokens
    - min_len: minimum token length to keep
    - allow_alphanum: if False, drop tokens that are not pure letters
    """
    language: str = "english"
    extra_stop: Set[str] | None = None
    keep_hyphens: bool = True
    strip_poss: bool = True
    keep_numbers: bool = True
    min_len: int = 2
    allow_alphanum: bool = True


def tokenize_with_config(text: str, config: TokenizationConfig) -> List[str]:
    """
    Run the full tokenization pipeline:
    normalize whitespace/apostrophes → cleaned tokens → optional possessive strip → filters.
    """
    # Ensure NLTK data/models
    ensure_nltk_resources()

    # Step 1: normalize whitespace and apostrophes
    norm = normalize_apostrophes(normalize_whitespace(text))

    # Step 2: build stopwords (language + optional extras)
    stops = build_stopword_set(language=config.language, extra=config.extra_stop)

    # Step 3: get cleaned tokens (lowercase, remove stopwords + pure punctuation, keep hyphens if enabled)
    clean = tokenize_words_clean(
        text=norm,
        language=config.language,
        stopword_set=stops,
        keep_hyphens=config.keep_hyphens,
    )

    # Step 4: optionally strip possessive suffix
    if config.strip_poss:
        clean = [strip_possessive(t) for t in clean]

    # Step 5: apply configurable filters
    final_tokens = filter_tokens(
        tokens=clean,
        keep_numbers=config.keep_numbers,
        min_len=config.min_len,
        allow_alphanum=config.allow_alphanum,
    )

    # Return final token list
    return final_tokens


# Build a short diagnostics string with a few simple stats
def build_tokenization_report(tokens: List[str], preview_n: int = 30) -> str:
    """
    Return a compact multi-line text report:
    - total token count
    - first N tokens
    - share of alphabetic / numeric / alphanumeric tokens
    """
    total = len(tokens)
    # Count categories for a rough feel of the token mix
    alpha = sum(1 for t in tokens if is_alpha(t))
    numeric = sum(1 for t in tokens if is_number(t))
    alnum = sum(1 for t in tokens if (not is_alpha(t) and not is_number(t) and is_alphanum(t)))

    # Compose the multi-line string
    lines = [
        f"Total tokens: {total}",
        f"First {min(preview_n, total)}: {', '.join(tokens[:preview_n])}",
        f"Alpha: {alpha} | Numeric: {numeric} | Alphanum: {alnum}",
    ]
    return "\n".join(lines)
