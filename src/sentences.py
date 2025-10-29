from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Literal
from pathlib import Path
import csv
import statistics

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
        out.append(sum(1 for t in toks if _is_alphanum(t)))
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


@dataclass
class SentenceCountConfig:
    """
    Configuration for sentence length counting.
    - language: NLTK language code ('english')
    - norm_mode: 'max' → length/max_len; 'total' → length/sum_len
    - export_csv: optional CSV path
    - top_n: how many longest sentences to show in report
    """
    language: str = "english"
    norm_mode: Literal["max", "total"] = "max"
    export_csv: Optional[Path] = None
    top_n: int = 5


def count_sentence_lengths_with_config(text: str, cfg: SentenceCountConfig) -> List[Tuple[int, int, float]]:
    """
    Pipeline: text → sentence lengths → normalization → rows → optional CSV
    Returns: [(sentence_id, length, relative), ...]
    """
    lengths = sentence_lengths(text, language=cfg.language)
    rel = normalize_lengths(lengths, mode=cfg.norm_mode)
    rows = to_rows(lengths, rel)
    if cfg.export_csv is not None:
        save_csv(rows, cfg.export_csv)
    return rows


def build_sentence_report(rows: List[Tuple[int, int, float]], top_n: int = 5) -> str:
    """
    Compact console report:
      - total sentences
      - average length (tokens)
      - max length
      - top-N longest sentences (id | length | relative)
      - one-line legend for normalization
    """
    if not rows:
        return "No sentences found."

    lengths = [L for _, L, _ in rows]
    total = len(rows)
    avg = statistics.mean(lengths)
    mx = max(lengths)

    # Sort by length desc, then sentence_id asc
    top = sorted(rows, key=lambda r: (-r[1], r[0]))[:top_n]

    idw = max(10, len("sentence_id"))
    lw = max(6, len("length"))
    rw = max(8, len("relative"))

    lines = [
        f"Total sentences: {total}",
        f"Average length (tokens): {avg:.2f}",
        f"Max length (tokens): {mx}",
        "",
        f"{'sentence_id'.ljust(idw)} | {'length'.rjust(lw)} | {'relative'.rjust(rw)}",
        "-" * (idw + lw + rw + 6),
    ]
    for sid, L, r in top:
        lines.append(f"{str(sid).ljust(idw)} | {str(L).rjust(lw)} | {r:>8.6f}")

    lines += [
        "",
        "# Max-normalization: relative = length / max_length (top = 1.0; sum > 1)",
        "# Total-normalization: relative = length / sum_lengths (sum ≈ 1.0)",
    ]
    return "\n".join(lines)
