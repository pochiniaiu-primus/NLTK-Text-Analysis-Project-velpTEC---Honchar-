from dataclasses import dataclass
from typing import List, Tuple, Optional, Literal, Dict
from pathlib import Path
from collections import Counter
import csv


# Build a Counter (token -> frequency) from a list of tokens
def count_frequencies(tokens: List[str]) -> Counter:
    """Count raw frequencies of tokens."""
    return Counter(tokens)


# Return top-N pairs sorted by frequency desc and token asc as tie-breaker
def top_n(counter: Counter, n: int = 20) -> List[Tuple[str, int]]:
    """Top-N sorted by count desc, token asc."""
    items = list(counter.items())
    # Sort by (-count, token) to get desired order
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    # Slice the first N rows
    return items[:n]


def format_top(rows: List[Tuple[str, int]]) -> str:
    """Fixed-width console table for (token, count)."""
    max_tok = max((len(tok) for tok, _ in rows), default=5)
    # Create header
    lines = [f"{'token'.ljust(max_tok)} | count", "-" * (max_tok + 9)]
    # Add each row
    for tok, cnt in rows:
        lines.append(f"{tok.ljust(max_tok)} | {cnt}")
    # Join into a single string
    return "\n".join(lines)


def relative_frequencies(counter: Counter) -> Dict[str, float]:
    """Proportions by total count (sum to 1.0)."""
    total = sum(counter.values()) or 1
    return {tok: cnt / total for tok, cnt in counter.items()}


def to_rows(counter: Counter, rel_map: Dict[str, float]) -> List[Tuple[str, int, float]]:
    """Combine absolute and relative values, sorted consistently."""
    rows = [(tok, counter[tok], rel_map.get(tok, 0.0)) for tok in counter]
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows


# Save rows to CSV with header
def save_csv(rows: List[Tuple[str, int, float]], path: Path) -> None:
    """Save (token, count, relative) to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["token", "count", "relative"])
        for tok, cnt, rel in rows:
            writer.writerow([tok, cnt, f"{rel:.6f}"])


# Pretty table with percentages
def format_top_with_rel(rows: List[Tuple[str, int, float]], n: int = 20) -> str:
    """Top-N with count and percentage string."""
    top = rows[:n]
    max_tok = max((len(tok) for tok, _, _ in top), default=5)
    lines = [f"{'token'.ljust(max_tok)} | count | share", "-" * (max_tok + 18)]
    for tok, cnt, rel in top:
        percent = f"{rel * 100:5.2f}%"
        lines.append(f"{tok.ljust(max_tok)} | {str(cnt).rjust(5)} | {percent}")
    return "\n".join(lines)


def safe_lemmatize(tokens: List[str], language: str = "english") -> List[str]:
    """Best-effort lemmatization (WordNet); if unavailable, return tokens unchanged."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        lemm = WordNetLemmatizer()
    except Exception:
        return tokens

    out: List[str] = []
    for t in tokens:
        out.append(lemm.lemmatize(t))  # noun-default; simple and robust
    return out


def normalized_frequencies(counter: Counter, mode: Literal["total", "max"] = "total") -> Dict[str, float]:
    """Return relative map: by total (sum to 1.0) or by max (max==1.0)."""
    if not counter:
        return {}
    if mode == "max":
        maxc = max(counter.values())  # safe: counter non-empty here
        return {tok: cnt / maxc for tok, cnt in counter.items()}
    # default: total
    total = sum(counter.values())
    return {tok: cnt / total for tok, cnt in counter.items()}


@dataclass
class CountConfig:
    """
    Word counting configuration:
    - use_lemmatization: best-effort WordNet lemmatization (English)
    - top_n: number of rows to show in console
    - export_csv: optional CSV path
    - norm_mode: 'total' (sum to 1.0) or 'max' (max==1.0)
    """
    use_lemmatization: bool = False
    top_n: int = 20
    export_csv: Optional[Path] = None
    norm_mode: Literal["total", "max"] = "total"  # precise typing


def count_with_config(tokens: List[str], cfg: CountConfig) -> List[Tuple[str, int, float]]:
    """
    Pipeline: optional lemmatize → count → normalize (total/max) → rows → optional CSV.
    """
    proc = safe_lemmatize(tokens) if cfg.use_lemmatization else tokens
    counter = count_frequencies(proc)
    rel_map = normalized_frequencies(counter, cfg.norm_mode)
    rows = to_rows(counter, rel_map)
    if cfg.export_csv is not None:
        save_csv(rows, cfg.export_csv)
    return rows


def build_counts_report(rows: List[Tuple[str, int, float]], top_n: int = 20) -> str:
    """Compact multi-line report with Top-N and vocabulary size."""
    vocab_size = len(rows)
    header = format_top_with_rel(rows, n=top_n)
    return header + f"\n\nVocab size: {vocab_size}"
