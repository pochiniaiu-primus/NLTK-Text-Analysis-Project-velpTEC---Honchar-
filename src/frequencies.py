from typing import List, Tuple
from pathlib import Path
import csv

from collections import Counter


# Build a Counter (token -> frequency) from a list of tokens
def count_frequencies(tokens: List[str]) -> Counter:
    """
    Count raw frequencies of tokens.
    """
    # Create a Counter that maps each token to its occurrence count
    return Counter(tokens)


# Return top-N pairs sorted by frequency desc and token asc as tie-breaker
def top_n(counter: Counter, n: int = 20) -> List[Tuple[str, int]]:
    """
    Get the top-N (token, count) rows sorted by:
    - primary: count descending
    - secondary: token ascending (stable tie-break)
    """
    # Convert counter to list of (token, count) tuples
    items = list(counter.items())
    # Sort by (-count, token) to get desired order
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    # Slice the first N rows
    return items[:n]


# Build a simple, aligned string table for console output
def format_top(rows: List[Tuple[str, int]]) -> str:
    """
    Format a list of (token, count) into a fixed-width console table.
    """
    # Decide column widths based on content
    max_tok = max((len(tok) for tok, _ in rows), default=5)
    # Create header
    lines = [f"{'token'.ljust(max_tok)} | count", "-" * (max_tok + 9)]
    # Add each row
    for tok, cnt in rows:
        lines.append(f"{tok.ljust(max_tok)} | {cnt}")
    # Join into a single string
    return "\n".join(lines)


# Compute relative frequency per token (count / total)
def relative_frequencies(counter: Counter) -> dict[str, float]:
    """
    Return a mapping token -> relative proportion (0..1).
    """
    total = sum(counter.values()) or 1
    return {tok: cnt / total for tok, cnt in counter.items()}


# Convert to unified rows with absolute and relative
def to_rows(counter: Counter, rel_map: dict[str, float]) -> List[Tuple[str, int, float]]:
    """
    Combine absolute and relative counts into tuples for export/printing.
    Sorted by count desc, token asc.
    """
    rows = [(tok, counter[tok], rel_map.get(tok, 0.0)) for tok in counter]
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows


# Save rows to CSV with header
def save_csv(rows: List[Tuple[str, int, float]], path: Path) -> None:
    """
    Save (token, count, rel) to CSV at the given path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["token", "count", "relative"])
        for tok, cnt, rel in rows:
            writer.writerow([tok, cnt, f"{rel:.6f}"])


# Pretty table with percentages
def format_top_with_rel(rows: List[Tuple[str, int, float]], n: int = 20) -> str:
    """
    Format top-N with count and percentage (e.g., 3.45%).
    """
    top = rows[:n]
    max_tok = max((len(tok) for tok, _, _ in top), default=5)
    lines = [f"{'token'.ljust(max_tok)} | count | share", "-" * (max_tok + 18)]
    for tok, cnt, rel in top:
        percent = f"{rel * 100:5.2f}%"
        lines.append(f"{tok.ljust(max_tok)} | {str(cnt).rjust(5)} | {percent}")
    return "\n".join(lines)
