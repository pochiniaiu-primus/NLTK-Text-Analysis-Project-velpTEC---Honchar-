from __future__ import annotations
from typing import List, Tuple, Literal
from pathlib import Path
import csv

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


def normalize_lengths(lengths: List[int], mode: Literal["max", "total"] = "max") -> List[float]:
    if not lengths:
        return []
    if mode == "total":
        s = sum(lengths) or 1
        return [L / s for L in lengths]
    m = max(lengths) or 1
    return [L / m for L in lengths]


def to_rows(lengths: List[int], rel: List[float]) -> List[Tuple[int, int, float]]:
    rows: List[Tuple[int, int, float]] = []
    for i, (L, r) in enumerate(zip(lengths, rel), start=1):
        rows.append((i, L, r))
    return rows


def save_csv(rows: List[Tuple[int, int, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence_id", "length", "relative"])
        for sid, L, r in rows:
            w.writerow([sid, L, f"{r:.6f}"])
