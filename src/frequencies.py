from typing import List, Tuple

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
