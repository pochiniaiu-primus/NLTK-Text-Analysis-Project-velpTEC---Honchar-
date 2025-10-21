from pathlib import Path
from typing import Iterable, List, Set

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
except Exception as exc:
    raise ImportError("NLTK is required. Install it with: pip install nltk") from exc


# Ensure NLTK data is available (idempotent, safe to call multiple times)
def ensure_nltk_resources() -> None:
    """
    Ensure 'punkt', 'punkt_tab', and 'stopwords' exist locally; download quietly if missing.
    """
    # Import inside function to avoid polluting module import
    import nltk

    # Resources required for sentence and word tokenization + stopwords
    needed = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]

    # Check each resource and download if not found
    for resource_path, download_id in needed:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_id, quiet=True)


# Read a text file with UTF-8 encoding and return a single string
def read_text(path: Path, encoding: str = "utf-8") -> str:
    """
    Read a UTF-8 text file and return its full content as a string.
    """
    # Use Path.read_text for concise and reliable file I/O
    return path.read_text(encoding=encoding)


# Split text into sentences using NLTK's 'punkt' model
def split_sentences(text: str, language: str = "english") -> List[str]:
    """
    Split raw text into sentences and return them in original order.
    """
    # Make sure required models are available
    ensure_nltk_resources()

    # Apply NLTK's sentence tokenizer
    return sent_tokenize(text, language=language)


# Create a stopword set for the chosen language; optionally extend with extras
def build_stopword_set(language: str = "english",
                       extra: Iterable[str] | None = None) -> Set[str]:
    """
    Build a stopword set (fast membership checks). 'extra' can add domain tokens.
    """
    # Ensure stopwords are available
    ensure_nltk_resources()

    # Start from NLTK's list and convert to set for O(1) lookups
    base = set(stopwords.words(language))

    # Merge any extra tokens provided (lowercased)
    if extra:
        base |= {w.lower() for w in extra}

    # Return the final set
    return base


# Produce clean word tokens (lowercase, no stopwords, no pure punctuation)
def tokenize_words_clean(text: str,
                         language: str = "english",
                         stopword_set: Set[str] | None = None,
                         keep_hyphens: bool = True) -> List[str]:
    """
    Tokenize to words and clean:
    - lowercase all tokens
    - remove stopwords
    - remove tokens that are only punctuation
    - keep hyphenated tokens if keep_hyphens=True and they contain letters/digits
    """
    # Ensure tokenizers exist
    ensure_nltk_resources()

    # Tokenize to words (and punctuation tokens)
    raw_tokens: List[str] = word_tokenize(text, language=language)

    # Use a provided stopword set or build one on the fly
    stops = stopword_set if stopword_set is not None else build_stopword_set(language=language)

    # Prepare the result list
    clean_tokens: List[str] = []

    # Process each token step-by-step
    for tok in raw_tokens:
        # Normalize case
        t = tok.lower()

        # Skip common stopwords
        if t in stops:
            continue

        # Filter out tokens that are pure punctuation (no letters/digits)
        if all(not ch.isalnum() for ch in t):
            # Optionally keep hyphenated tokens like 'climate-related'
            if keep_hyphens and "-" in t and any(ch.isalnum() for ch in t.replace("-", "")):
                pass  # keep this token
            else:
                continue  # drop pure punctuation tokens

        # Keep the cleaned token
        clean_tokens.append(t)

    # Return all cleaned tokens
    return clean_tokens


# Build a short, human-friendly summary of tokens
def preview_tokens(tokens: List[str], limit: int = 25) -> str:
    """
    Return a compact summary string: total token count + first N tokens.
    """
    # Join a slice of the tokens with commas for readability
    sample = ", ".join(tokens[:limit])

    # Compose final message
    return f"{len(tokens)} clean tokens total. First {min(limit, len(tokens))}: {sample}"
