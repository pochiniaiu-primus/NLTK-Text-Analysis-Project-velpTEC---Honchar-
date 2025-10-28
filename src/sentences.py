from __future__ import annotations
from typing import List

# NLTK word tokenizer for counting tokens inside a sentence
try:
    from nltk.tokenize import word_tokenize
except Exception as exc:
    raise ImportError("NLTK is required. Install it with: pip install nltk") from exc

# Reuse helpers from preprocessing
from src.preprocessing import ensure_nltk_resources, split_sentences


def _is_alphanum(token: str) -> bool:
    """Return True if token has at least one alphanumeric character (not pure punctuation)."""
    return any(ch.isalnum() for ch in token)


def sentence_lengths(text: str, language: str = "english") -> List[int]:
    """
    Split text into sentences and return per-sentence lengths in tokens.
    Punctuation-only tokens are excluded; stopwords are kept (we measure natural length).
    """
    ensure_nltk_resources()
    sentences = split_sentences(text, language=language)
    out: List[int] = []
    for s in sentences:
        toks = word_tokenize(s, language=language)
        length = sum(1 for t in toks if _is_alphanum(t))
        out.append(length)
    return out
