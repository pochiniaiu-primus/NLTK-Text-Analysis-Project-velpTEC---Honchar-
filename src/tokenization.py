from typing import List

try:
    from nltk.tokenize import word_tokenize
except Exception as exc:
    raise ImportError("NLTK is required. Install it with: pip install nltk") from exc

# Import ensure_nltk_resources and the cleaned tokenizer from our previous module
from src.preprocessing import ensure_nltk_resources, tokenize_words_clean


# Provide a small normalizer for whitespace-only cleanup
def normalize_whitespace(text: str) -> str:
    """
    Return text with repeated whitespace collapsed to single spaces.
    This keeps content identical while removing formatting noise.
    """
    # Replace any whitespace sequence with a single space
    import re  # import locally to keep module imports light
    # Use regex \s+ to match any run of whitespace characters
    return re.sub(r"\s+", " ", text).strip()


# Produce raw tokens (words + punctuation) using NLTK
def word_tokens_raw(text: str, language: str = "english") -> List[str]:
    """
    Return raw tokens as produced by NLTK word_tokenize (includes punctuation).
    """
    # Ensure NLTK data/models are present
    ensure_nltk_resources()
    # Tokenize keeping punctuation as separate tokens
    return word_tokenize(text, language=language)


# Small helper to build a user-friendly preview string for lists
def preview_list(items: List[str], limit: int = 25) -> str:
    """
    Return a compact preview: total count + first N items.
    """
    first = ", ".join(items[:limit])
    return f"{len(items)} items total. First {min(limit, len(items))}: {first}"
