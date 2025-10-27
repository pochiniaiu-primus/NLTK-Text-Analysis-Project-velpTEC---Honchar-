from pathlib import Path

# Import our tokenization pipeline
from src.tokenization import TokenizationConfig, tokenize_with_config

# Import frequency helpers
from src.frequencies import count_frequencies, top_n, format_top

# Import text reader
from src.preprocessing import read_text


def main() -> None:
    # Resolve path to the data file
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read the full text
    text = read_text(data_path)

    # Define a tokenization configuration suitable for scientific prose
    cfg = TokenizationConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=True,  # keep 'climate-related'
        strip_poss=True,  # strip "'s"
        keep_numbers=False,  # drop pure numbers for cleaner vocab
        min_len=3,  # ignore tiny fragments
        allow_alphanum=True,  # allow tokens like 'co2'
    )

    # Tokenize according to config
    tokens = tokenize_with_config(text, cfg)

    # Count raw frequencies
    counter = count_frequencies(tokens)

    # Pick Top-N rows
    rows = top_n(counter, n=20)

    # Print a compact, aligned table
    print(format_top(rows))


if __name__ == "__main__":
    main()
