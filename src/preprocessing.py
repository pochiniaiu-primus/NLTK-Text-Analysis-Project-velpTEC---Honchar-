from pathlib import Path
from typing import Iterable, List, Set

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
except Exception as exc:
    raise ImportError("NLTK is required. Install it with: pip install nltk") from exc


# Ensure all needed NLTK resources exist (punkt, punkt_tab, stopwords)
def ensure_nltk_resources() -> None:
    """
    Make sure 'punkt', 'punkt_tab', and 'stopwords' are available locally.
    """
    # Import inside function to keep it self-contained
    import nltk

    # List of (resource path, download id) pairs to check/download
    needed = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]

    # Try to find each resource, download quietly if missing
    for resource_path, download_id in needed:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_id, quiet=True)


# Read the whole text file into a Python string (UTF-8)
def read_text(path: Path, encoding: str = "utf-8") -> str:
    """
    Read file content as UTF-8 text and return it.
    """
    # Use Path.read_text for concise I/O
    return path.read_text(encoding=encoding)


# Split the raw text into sentences using the punkt model
def split_sentences(text: str, language: str = "english") -> List[str]:
    """
    Return sentences in original order.
    """
    # Ensure tokenizer resources exist before use
    ensure_nltk_resources()

    # Use NLTK sentence tokenizer
    return sent_tokenize(text, language=language)


# Build a stopword set for fast membership checks (O(1) average)
def build_stopword_set(language: str = "english",
                       extra: Iterable[str] | None = None) -> Set[str]:
    """
    Create a stopword set (optionally extended with domain-specific tokens).
    """
    # Make sure 'stopwords' is present
    ensure_nltk_resources()

    # Start with NLTK's stopword list for the language
    base = set(stopwords.words(language))

    # If user provides extra words, add them (lowercased)
    if extra:
        base |= {w.lower() for w in extra}

    # Return final stopword set
    return base


# Convert raw text into a list of clean, lowercased word tokens
def tokenize_words_clean(text: str,
                         language: str = "english",
                         stopword_set: Set[str] | None = None,
                         keep_hyphens: bool = True) -> List[str]:
    """
    Tokenize to words, lowercase, remove stopwords and pure punctuation.
    Optionally keep hyphenated tokens like 'climate-related'.
    """
    # Ensure tokenizer is available
    ensure_nltk_resources()

    # Tokenize into words + punctuation
    raw_tokens: List[str] = word_tokenize(text, language=language)

    # Use provided stopword set or build a default one
    stops = stopword_set if stopword_set is not None else build_stopword_set(language=language)

    # Prepare the output list of cleaned tokens
    clean_tokens: List[str] = []

    # Process each token sequentially
    for tok in raw_tokens:
        # Normalize to lowercase for consistent comparison
        t = tok.lower()

        # Skip if this token is a stopword
        if t in stops:
            continue

        # Skip tokens that are only punctuation (no letters/digits)
        if all(not ch.isalnum() for ch in t):
            # Optionally keep hyphenated tokens if they contain letters/digits
            if keep_hyphens and "-" in t and any(ch.isalnum() for ch in t.replace("-", "")):
                pass  # keep it
            else:
                continue  # drop it

        # Append the cleaned token to the result
        clean_tokens.append(t)

    # Return the cleaned, lowercased tokens
    return clean_tokens


# Build a small human-readable preview of tokenization results
def preview_tokens(tokens: List[str], limit: int = 25) -> str:
    """
    Return a compact message with total token count and first N tokens.
    """
    # Take the first 'limit' tokens and join them with commas
    sample = ", ".join(tokens[:limit])

    # Compose the final preview sentence
    return f"{len(tokens)} clean tokens total. First {min(limit, len(tokens))}: {sample}"
