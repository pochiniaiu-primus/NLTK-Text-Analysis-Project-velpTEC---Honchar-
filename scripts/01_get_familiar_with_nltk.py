from pathlib import Path

from src.preprocessing import (
    read_text,  # Read data/climate_science.txt as a single string
    build_stopword_set,  # Build an english stopword set (+ optional extras)
    tokenize_words_clean,  # Tokenize words and clean punctuation/stopwords
    split_sentences,  # Split raw text into sentences
    preview_tokens,  # Build a short preview string for tokens
)


def main() -> None:
    # Resolve path to the input text
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read raw text from disk
    raw_text = read_text(data_path)

    # Define a few extra stopwords (domain fillers / abbreviations), optional
    extra_stops = {"e.g.", "etc.", "figure", "also"}

    # Build the stopword set for english (merged with extras)
    stops = build_stopword_set(language="english", extra=extra_stops)

    # Produce clean, lowercased tokens; keep hyphenated words like 'climate-related'
    tokens = tokenize_words_clean(
        text=raw_text,
        language="english",
        stopword_set=stops,
        keep_hyphens=True,
    )

    # Split the original (raw) text into sentences
    sentences = split_sentences(raw_text, language="english")

    # Print a small tokens preview + total sentence count
    print(preview_tokens(tokens, limit=30))
    print(f"Detected {len(sentences)} sentences.")


if __name__ == "__main__":
    main()
