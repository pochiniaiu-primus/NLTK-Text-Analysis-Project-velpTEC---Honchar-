from pathlib import Path

from src.preprocessing import (
    read_text,
    build_stopword_set,
    tokenize_words_clean,
    split_sentences,
    preview_tokens,
)


def main() -> None:
    # Resolve path to the data file relative to this script
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read the raw input text
    raw_text = read_text(data_path)

    # Define a small set of extra stopwords; adjust freely for your domain
    extra_stop = {"e.g.", "etc.", "figure", "also"}

    # Build the stopword set (english + extras)
    stops = build_stopword_set(language="english", extra=extra_stop)

    # Tokenize and clean the text
    tokens = tokenize_words_clean(
        text=raw_text,
        language="english",
        stopword_set=stops,
        keep_hyphens=True,
    )

    # Split the raw text into sentences (needed later for scoring)
    sentences = split_sentences(raw_text, language="english")

    # Print token preview and sentence diagnostics
    print(preview_tokens(tokens, limit=30))
    print(f"Detected {len(sentences)} sentences.")

    # Print a couple of sample sentences for sanity-check
    if sentences:
        print(f"First sentence: {sentences[0]}")
        print(f"Last sentence:  {sentences[-1]}")


if __name__ == "__main__":
    main()
