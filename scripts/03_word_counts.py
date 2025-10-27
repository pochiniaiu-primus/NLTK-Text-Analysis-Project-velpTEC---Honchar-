from pathlib import Path

from src.tokenization import TokenizationConfig, tokenize_with_config
from src.preprocessing import read_text
from src.frequencies import (
    count_frequencies,
    relative_frequencies,
    to_rows,
    save_csv,
    format_top_with_rel,
)


def main() -> None:
    # Resolve data path and output path
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"
    out_csv = Path(__file__).resolve().parents[1] / "outputs" / "word_counts.csv"

    # Read text
    text = read_text(data_path)

    # Tokenization settings (same as v1)
    cfg = TokenizationConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=True,
        strip_poss=True,
        keep_numbers=False,
        min_len=3,
        allow_alphanum=True,
    )

    # Tokenize and count
    tokens = tokenize_with_config(text, cfg)
    counter = count_frequencies(tokens)

    # Compute relative shares
    rel_map = relative_frequencies(counter)

    # Build combined rows (token, count, relative)
    rows = to_rows(counter, rel_map)

    # Save to CSV
    save_csv(rows, out_csv)

    # Print top-N with percentages
    print(format_top_with_rel(rows, n=20))
    print(f"\nSaved full table to: {out_csv}")


if __name__ == "__main__":
    main()
